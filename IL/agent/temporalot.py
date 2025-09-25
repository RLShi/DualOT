import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

from utils import (weight_init, to_torch, soft_update_params, schedule,
                   TruncatedNormal, RandomShiftsAug)

from rewarder import mask_optimal_transport_plan, cosine_distance


###############
# CNN Encoder #
###############
class Encoder(nn.Module):
    def __init__(self, obs_shape):
        super().__init__()
        assert len(obs_shape) == 3
        self.repr_dim = 32 * 35 * 35
        self.convnet = nn.Sequential(nn.Conv2d(obs_shape[0], 32, 3, stride=2),
                                     nn.ReLU(),
                                     nn.Conv2d(32, 32, 3, stride=1),
                                     nn.ReLU(),
                                     nn.Conv2d(32, 32, 3, stride=1),
                                     nn.ReLU(),
                                     nn.Conv2d(32, 32, 3, stride=1),
                                     nn.ReLU())
        self.apply(weight_init)

    def forward(self, obs):
        obs = obs / 255.0 - 0.5
        h = self.convnet(obs)
        h = h.view(h.shape[0], -1)
        return h


################
# Actor-Critic #
################
class Actor(nn.Module):
    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(repr_dim, feature_dim),
                                   nn.LayerNorm(feature_dim),
                                   nn.Tanh())
        self.policy = nn.Sequential(nn.Linear(feature_dim, hidden_dim),
                                    nn.ReLU(inplace=True),
                                    nn.Linear(hidden_dim, hidden_dim),
                                    nn.ReLU(inplace=True),
                                    nn.Linear(hidden_dim, action_shape[0]))
        self.apply(weight_init)

    def forward(self, obs, std):
        h = self.trunk(obs)
        mu = self.policy(h)
        mu = torch.tanh(mu)
        std = torch.ones_like(mu) * std
        dist = TruncatedNormal(mu, std)
        return dist


class Critic(nn.Module):
    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(repr_dim, feature_dim),
                                   nn.LayerNorm(feature_dim),
                                   nn.Tanh())
        self.Q1 = nn.Sequential(
            nn.Linear(feature_dim + action_shape[0], hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1))
        self.Q2 = nn.Sequential(
            nn.Linear(feature_dim + action_shape[0], hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1))
        self.apply(weight_init)

    def forward(self, obs, action):
        h = self.trunk(obs)
        h_action = torch.cat([h, action], dim=-1)
        q1 = self.Q1(h_action)
        q2 = self.Q2(h_action)
        return q1, q2


####################
# TemporalOT Agent #
####################
class TemporalOTAgent:
    def __init__(self,
                 obs_shape,
                 action_shape,
                 device,
                 lr,
                 num_expl_steps,
                 feature_dim,
                 hidden_dim,
                 critic_target_tau,
                 stddev,
                 stddev_clip,
                 expl_noise,
                 sinkhorn_rew_scale=1,
                 auto_rew_scale=True,
                 auto_rew_scale_factor=10,
                 env_horizon: int = 88,
                 context_num: int = 3,
                 niter: int = 100,
                 mask_k: int = 2,
                 epsilon: float = 0.01,
                 name: str = 'temporalot',
                 use_tb: bool = True,
                 update_target_every:int = 10000, use_self_rewarder: bool = False,
                 obs_type: str = None):

        self.context_num = context_num

        # mask
        self.epsilon = epsilon
        self.niter = niter 
        self.mask = np.triu(np.tril(np.ones((env_horizon, env_horizon)),
                            k=mask_k), k=-mask_k)

        self.device = device
        self.lr = lr
        self.num_expl_steps = num_expl_steps
        self.critic_target_tau = critic_target_tau
        self.stddev = stddev
        self.stddev_clip = stddev_clip
        self.expl_noise = expl_noise
        self.update_cnt = 0
        self.use_encoder = True if obs_type=='pixels' else False
        self.auto_rew_scale = auto_rew_scale
        self.sinkhorn_rew_scale = sinkhorn_rew_scale
        self.auto_rew_scale_factor = auto_rew_scale_factor
        self.use_tb = use_tb
        self.update_target_every = update_target_every
        self.use_self_rewarder = use_self_rewarder

        # models 
        if self.use_encoder:
            self.encoder = Encoder(obs_shape).to(device)
            self.encoder_target = Encoder(obs_shape).to(device)
            repr_dim = self.encoder.repr_dim
        else:
            repr_dim = obs_shape[0]

        if self.use_self_rewarder:
            self.trunk_target = nn.Sequential(
                nn.Linear(repr_dim, feature_dim),
                nn.LayerNorm(feature_dim), nn.Tanh()).to(device)

        self.actor = Actor(repr_dim,
                           action_shape,
                           feature_dim,
                           hidden_dim).to(device)
        self.critic = Critic(repr_dim,
                             action_shape,
                             feature_dim,
                             hidden_dim).to(device)
        self.critic_target = Critic(repr_dim,
                                    action_shape,
                                    feature_dim,
                                    hidden_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # optimizers
        if self.use_encoder:
            self.encoder_opt = optim.Adam(self.encoder.parameters(), lr=lr)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=lr)

        # data augmentation
        self.aug = RandomShiftsAug(pad=4)

        self.train()
        self.critic_target.train()

    def __repr__(self):
        return "ot"

    def train(self, training=True):
        self.training = training 
        if self.use_encoder:
            self.encoder.train(training)
        self.actor.train(training)
        self.critic.train(training)

    def act(self, obs, step, eval_mode=False):
        obs = torch.as_tensor(obs, device=self.device)
        if self.use_encoder:
            obs = self.encoder(obs.unsqueeze(0))
        else:
            obs = obs.unsqueeze(0)
        stddev = schedule(self.expl_noise, step)
        dist = self.actor(obs, stddev)
        if eval_mode:
            action = dist.mean
        else:
            action = dist.sample(clip=None)
            if step < self.num_expl_steps:
                action.uniform_(-1.0, 1.0)
        return action.detach().cpu().numpy()[0]

    def update_critic(self,
                      obs,
                      action,
                      reward,
                      discount,
                      next_obs, step):
        metrics = dict()

        with torch.no_grad():
            stddev = schedule(self.stddev, step)
            dist = self.actor(next_obs, stddev)
            next_action = dist.sample(clip=self.stddev_clip)
            target_Q1, target_Q2 = self.critic_target(next_obs, next_action)
            target_V = torch.min(target_Q1, target_Q2)
            target_Q = reward + (discount * target_V)

        Q1, Q2 = self.critic(obs, action)
        critic_loss = F.mse_loss(Q1, target_Q) + F.mse_loss(Q2, target_Q)

        # optimize encoder and critic
        if self.use_encoder:
            self.encoder_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step() 
        if self.use_encoder:
            self.encoder_opt.step() 

        if self.use_tb:
            metrics['critic_target_q'] = target_Q.mean().item()
            metrics['critic_q1'] = Q1.mean().item()
            metrics['critic_q2'] = Q2.mean().item()
            metrics['critic_loss'] = critic_loss.item()
		
        return metrics

    def update_actor(self, obs, step):
        metrics = dict()

        stddev = schedule(self.stddev, step)
        dist = self.actor(obs, stddev)
        action = dist.sample(clip=self.stddev_clip)
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)

        Q1, Q2 = self.critic(obs, action)
        Q = torch.min(Q1, Q2)
        actor_loss = -Q.mean()

        # optimize actor
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        if self.use_tb:
            metrics['actor_loss'] = actor_loss.item()
            metrics['actor_logprob'] = log_prob.mean().item()
            metrics['actor_ent'] = dist.entropy().sum(dim=-1).mean().item()
            metrics['actor_q'] = Q.mean().item()
            metrics['rl_loss'] = -Q.mean().item()
        return metrics

    def update(self, replay_iter, expert_replay_iter, step):
        metrics = dict()

        self.update_cnt += 1
        if self.update_cnt & 1: return metrics

        batch = next(replay_iter)
        obs, action, reward, discount, next_obs = to_torch(batch, self.device)

        # augment 
        if self.use_encoder:
            obs = self.aug(obs.float())
            next_obs = self.aug(next_obs.float())
 
        # encode
        if self.use_encoder:
            obs = self.encoder(obs)
            with torch.no_grad():
                next_obs = self.encoder(next_obs)

        # update critic
        metrics.update(self.update_critic(obs, action, reward, discount, next_obs, step))

        # update actor
        metrics.update(self.update_actor(obs.detach(), step))

        # update critic target
        soft_update_params(self.critic,
                           self.critic_target,
                           self.critic_target_tau)

        # update encoder target
        if self.use_self_rewarder and step % self.update_target_every == 0:
            if self.use_encoder:
                self.encoder_target.load_state_dict(self.encoder.state_dict())
            self.trunk_target.load_state_dict(self.actor.trunk.state_dict())

        return metrics

    def init_demos(self, demos, cost_encoder, raw_demos=None):
        self.cost_encoder = cost_encoder
        self.demos = [torch.Tensor(demo).float().to(self.device) for demo in demos]
        self.raw_demos = raw_demos

    def ot_rewarder(self, observations):
        scores_list = list()
        ot_rewards_list = list()
        obs = torch.FloatTensor(observations).to(self.device)
        with torch.no_grad():
            if self.use_self_rewarder:
                obs = self.trunk_target(self.encoder_target(obs)) if self.use_encoder else self.trunk_target(obs)
            else:
                obs = self.cost_encoder(obs)

        for idx, exp in enumerate(self.demos):
            if self.use_self_rewarder:
                with torch.no_grad():
                    exp = torch.Tensor(self.raw_demos[idx]).to(self.device).float()
                    exp = self.trunk_target(self.encoder_target(exp)) if self.use_encoder else self.trunk_target(exp)
            # context cost matrix
            cost_matrix = cosine_distance(obs, exp)
            cost_matrix = self.compute_context_matrix(cost_matrix)

            # optimal weights 
            transport_plan = mask_optimal_transport_plan(obs,
                                                         exp,
                                                         cost_matrix,
                                                         self.mask,
                                                         niter=self.niter,
                                                         epsilon=self.epsilon)
            ot_rewards = -self.sinkhorn_rew_scale * torch.diag(
                torch.mm(transport_plan, cost_matrix.T)).detach().cpu().numpy()
            scores_list.append(np.sum(ot_rewards))
            ot_rewards_list.append(ot_rewards)
        closest_demo_index = np.argmax(scores_list)
        return ot_rewards_list[closest_demo_index]

    def compute_context_matrix(self, cost_matrix):
        res_cost_matrix = torch.zeros_like(cost_matrix)
        for i in range(self.context_num):
            idx = (torch.arange(cost_matrix.shape[1]) + i).clip(max=cost_matrix.shape[1] - 1)
            res_cost_matrix += cost_matrix[idx][:, idx]
        return res_cost_matrix / self.context_num

    def save_snapshot(self):
        keys_to_save = ["actor",
                        "critic",
                        "actor_opt",
                        "critic_opt"]
        if self.use_encoder:
            keys_to_save.extend(['encoder', 'encoder_opt'])
        payload = {k: self.__dict__[k] for k in keys_to_save}
        return payload

    def load_snapshot(self, payload):
        for k, v in payload.items():
            self.__dict__[k] = v
        self.critic_target.load_state_dict(
            self.critic.state_dict())
        if self.use_encoder:
            self.encoder_target.load_state_dict(
                self.encoder.state_dict())
            self.encoder_opt = optim.Adam(
                self.encoder.parameters(), lr=self.lr)
            self.encoder_opt.load_state_dict(
                payload["encoder_opt"].state_dict())
        self.actor_opt = optim.Adam(
            self.actor.parameters(), lr=self.lr)
        self.actor_opt.load_state_dict(
            payload["actor_opt"].state_dict())
        self.critic_opt = optim.Adam(
            self.critic.parameters(), lr=self.lr)
        self.critic_opt.load_state_dict(
            payload["critic_opt"].state_dict())
