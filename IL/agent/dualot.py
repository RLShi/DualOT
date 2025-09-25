import numpy as np
from itertools import chain

import torch
import torch.nn as nn
import torch.nn.functional as F


import utils
from agent.encoder import Encoder
from rewarder import optimal_transport_plan, mask_optimal_transport_plan, cosine_distance


class Actor(nn.Module):
    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim):
        super().__init__()
        self.trunk = nn.Sequential(
             nn.Linear(repr_dim, feature_dim),
             nn.LayerNorm(feature_dim),
             nn.Tanh()
        )

        self.policy = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_shape[0])
        )

        self.sub_trunk = nn.Sequential(
             nn.Linear(repr_dim, feature_dim),
             nn.LayerNorm(feature_dim),
             nn.Tanh()
        )

        self.sub_policy = nn.Sequential(
            nn.Linear(feature_dim + action_shape[0], hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_shape[0])
        )

        self.apply(utils.weight_init)

    def get_prime_actor_params(self):
        return chain(self.trunk.parameters(), self.policy.parameters())

    def get_sub_actor_parmas(self):
        return chain(self.sub_trunk.parameters(), self.sub_policy.parameters())

    def forward(self, obs, sub_obs, std, eval_mode=False, clip=None):
        h = self.trunk(obs)
        mu = self.policy(h)
        mu = torch.tanh(mu)
        if eval_mode:
            raw_action = mu
        else:
            std = torch.ones_like(mu) * std
            dist = utils.TruncatedNormal(mu, std)
            raw_action = dist.sample(clip=clip)
            
        sub_h = self.sub_trunk(sub_obs)
        sub_mu = self.sub_policy(torch.cat([sub_h, raw_action.detach()], dim=-1))
        sub_mu = torch.tanh(sub_mu)
        if eval_mode:
            sub_action = sub_mu
        else:
            sub_std = torch.ones_like(sub_mu) * std
            sub_dist = utils.TruncatedNormal(sub_mu, sub_std)
            sub_action = sub_dist.sample(clip=clip)

        return raw_action, sub_action


class Critic(nn.Module):
    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim):
        super().__init__()

        self.trunk = nn.Sequential(
            nn.Linear(repr_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.Tanh()
        )

        self.Q1 = nn.Sequential(
            nn.Linear(feature_dim + action_shape[0], hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1)
        )

        self.Q2 = nn.Sequential(
            nn.Linear(feature_dim + action_shape[0], hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1)
        )

        self.sub_trunk = nn.Sequential(
            nn.Linear(repr_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.Tanh()
        )

        self.sub_Q1 = nn.Sequential(
            nn.Linear(feature_dim + action_shape[0], hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1)
        )

        self.sub_Q2 = nn.Sequential(
            nn.Linear(feature_dim + action_shape[0], hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1)
        )

        self.apply(utils.weight_init)

    def forward(self, obs, action, sub_obs=None, sub_action=None, mode='critic'):
        h = self.trunk(obs)
        if mode == 'critic':
            assert sub_obs is not None
            h_action = torch.cat([h, action], dim=-1)
            q1 = self.Q1(h_action)
            q2 = self.Q2(h_action)
            sub_h = self.sub_trunk(sub_obs)
            sub_h_action = torch.cat([sub_h, action], dim=-1)
            sub_q1 = self.sub_Q1(sub_h_action)
            sub_q2 = self.sub_Q2(sub_h_action)
            return q1, q2, sub_q1, sub_q2
        elif mode == 'actor':
            assert sub_action is not None and sub_obs is not None
            h_action = torch.cat([h, action + sub_action.detach()], dim=-1)
            q1 = self.Q1(h_action)
            q2 = self.Q2(h_action)

            sub_h = self.sub_trunk(sub_obs)
            sub_h_action = torch.cat([sub_h, action.detach() + sub_action], dim=-1)
            sub_q1 = self.sub_Q1(sub_h_action)
            sub_q2 = self.sub_Q2(sub_h_action)
            sub_h_action = torch.cat([h, action.detach() + sub_action], dim=-1)
            sub_delta_q1 = self.Q1(sub_h_action)
            sub_delta_q2 = self.Q2(sub_h_action)

            with torch.no_grad():
                h_raw_action = torch.cat([h, action], dim=-1).detach()
                raw_q1 = self.Q1(h_raw_action).detach()
                raw_q2 = self.Q2(h_raw_action).detach()
            
            return torch.min(q1, q2), torch.min(sub_q1, sub_q2), torch.min(raw_q1, raw_q2), torch.min(sub_delta_q1, sub_delta_q2)
        else:
            raise NotImplementedError()


class DualOT:
    def __init__(self,
        obs_type, obs_shape, action_shape, feature_dim, hidden_dim, device, lr,
        critic_target_tau, update_every_steps, update_policy_freq,
        num_expl_steps, expl_noise, train_stddev, train_stddev_clip,
        sinkhorn_rew_scale, auto_rew_scale, auto_rew_scale_factor,
        sub_sinkhorn_rew_scale, sub_auto_rew_scale, sub_auto_rew_scale_factor,
        use_tb, augment, name, update_target_every, use_self_rewarder,
        reward_niter, context_num, epislon, env_horizon, mask_k,
        prime_critic_weight, sub_critic_weight, sub_actor_weight, action_dis_weight, sub_discount,
    ):
        self.lr = lr
        self.device = device
        self.critic_target_tau = critic_target_tau
        self.update_every_steps = update_every_steps
        self.update_policy_freq = update_policy_freq
        self.num_expl_steps = num_expl_steps
        self.expl_noise = expl_noise
        self.train_stddev = train_stddev
        self.train_stddev_clip = train_stddev_clip
        self.sinkhorn_rew_scale = sinkhorn_rew_scale
        self.auto_rew_scale = auto_rew_scale
        self.auto_rew_scale_factor = auto_rew_scale_factor
        self.use_encoder = True if obs_type == 'pixels' else False
        self.use_tb = use_tb
        self.augment = augment
        self.update_target_every = update_target_every
        self.use_self_rewarder = use_self_rewarder

        self.sub_sinkhorn_rew_scale = sub_sinkhorn_rew_scale
        self.sub_auto_rew_scale = sub_auto_rew_scale
        self.sub_auto_rew_scale_factor = sub_auto_rew_scale_factor

        self.prime_critic_weight = prime_critic_weight
        self.sub_critic_weight = sub_critic_weight
        self.sub_actor_weight = sub_actor_weight
        self.action_dis_weight = action_dis_weight
        
        self.mask = np.triu(np.tril(np.ones((env_horizon, env_horizon)), k=mask_k), k=-mask_k)
        self.epsilon = epislon
        self.reward_niter = reward_niter
        self.context_num = context_num

        # models
        if self.use_encoder:
            self.encoder = Encoder(obs_shape).to(device)
            self.encoder_target = Encoder(obs_shape).to(device)
            repr_dim = self.encoder.repr_dim

            self.sub_encoder = Encoder(obs_shape).to(device)
        else:
            repr_dim = obs_shape[0]

        if self.use_self_rewarder:
            self.trunk_target = nn.Sequential(
                nn.Linear(repr_dim, feature_dim),
                nn.LayerNorm(feature_dim), nn.Tanh()).to(device)

        self.actor = Actor(repr_dim, action_shape, feature_dim, hidden_dim).to(device)
        self.critic = Critic(repr_dim, action_shape, feature_dim, hidden_dim).to(device)
        self.critic_target = Critic(repr_dim, action_shape, feature_dim, hidden_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # optimizers
        if self.use_encoder:
            self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=lr)
            self.sub_encoder_opt = torch.optim.Adam(self.sub_encoder.parameters(), lr=lr)
        self.prime_actor_opt = torch.optim.Adam(self.actor.get_prime_actor_params(), lr=lr)
        self.sub_actor_opt = torch.optim.Adam(self.actor.get_sub_actor_parmas(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

        # data augmentation
        self.aug = utils.RandomShiftsAug(pad=4)

        self.train()
        self.critic_target.train()

    def __repr__(self):
        return "ot"

    def train(self, training=True):
        self.training = training
        if self.use_encoder:
            self.encoder.train(training)
            self.sub_encoder.train(training)
        self.actor.train(training)
        self.critic.train(training)

    def act(self, raw_obs, step, eval_mode):
        raw_obs = torch.as_tensor(raw_obs, device=self.device)
        obs = self.encoder(raw_obs.unsqueeze(0)) if self.use_encoder else raw_obs.unsqueeze(0)
        sub_obs = self.sub_encoder(raw_obs.unsqueeze(0)) if self.use_encoder else raw_obs.unsqueeze(0)

        stddev = utils.schedule(self.expl_noise, step)
        raw_action, sub_action = self.actor(obs, sub_obs, stddev, eval_mode, clip=None)

        return (raw_action + sub_action).cpu().numpy()[0]

    def update_critic(self, obs, action, reward, discount, sub_reward, sub_discount, next_obs, sub_obs, next_sub_obs, step):
        metrics = dict()

        with torch.no_grad():
            stddev = utils.schedule(self.train_stddev, step)
            next_raw_action, next_sub_action = self.actor(next_obs, next_sub_obs, stddev, clip=self.train_stddev_clip)
            next_action = next_raw_action + next_sub_action

            target_Q1, target_Q2, sub_target_Q1, sub_target_Q2 = self.critic_target(next_obs, next_action, next_sub_obs)
            
            target_V = torch.min(target_Q1, target_Q2)
            sub_target_V = torch.min(sub_target_Q1, sub_target_Q2)
            
            target_Q = reward + (discount * target_V)
            sub_target_Q = sub_reward + (sub_discount * sub_target_V)

        Q1, Q2, sub_Q1, sub_Q2 = self.critic(obs, action, sub_obs)

        prime_critic_loss = F.mse_loss(Q1, target_Q) + F.mse_loss(Q2, target_Q)
        sub_critic_loss = F.mse_loss(sub_Q1, sub_target_Q) + F.mse_loss(sub_Q2, sub_target_Q)

        critic_loss = self.prime_critic_weight * prime_critic_loss + self.sub_critic_weight * sub_critic_loss

        # optimize encoder and critic
        if self.use_encoder:
            self.encoder_opt.zero_grad(set_to_none=True)
            self.sub_encoder_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        if self.use_encoder:
            self.encoder_opt.step()
            self.sub_encoder_opt.step()

        if self.use_tb:
            metrics['critic_target_q'] = target_Q.mean().item()
            metrics['critic_q1'] = Q1.mean().item()
            metrics['critic_q2'] = Q2.mean().item()
            metrics['critic_loss'] = prime_critic_loss.mean()
            metrics['sub_critic_target_q'] = sub_target_Q.mean().item()
            metrics['sub_critic_q1'] = sub_Q1.mean().item()
            metrics['sub_critic_q2'] = sub_Q2.mean().item()
            metrics['sub_critic_loss'] = sub_critic_loss.mean()
            metrics['total_critic_loss'] = critic_loss.item()

        return metrics

    def update_actor(self, obs, sub_obs, step):
        metrics = dict()

        stddev = utils.schedule(self.train_stddev, step)

        raw_action, sub_action = self.actor(obs, sub_obs, stddev, clip=self.train_stddev_clip)
        Q, sub_Q, raw_Q, sub_delta_Q = self.critic(obs, raw_action, sub_obs, sub_action, mode='actor')
        prime_actor_loss = - Q.mean()
        self.prime_actor_opt.zero_grad()
        prime_actor_loss.backward(retain_graph=True)
        self.prime_actor_opt.step()

        sub_actor_loss = - self.sub_actor_weight * sub_Q.mean() + self.action_dis_weight * torch.clamp(raw_Q - sub_delta_Q, min=0).mean()
        self.sub_actor_opt.zero_grad(set_to_none=True)
        sub_actor_loss.backward()
        self.sub_actor_opt.step()

        if self.use_tb:
            metrics['prime_actor_loss'] = prime_actor_loss.item()
            metrics['sub_actor_loss'] = sub_actor_loss.item()
            metrics['actor_q'] = Q.mean().item()
            metrics['raw_q'] = raw_Q.mean()
            metrics['sub_q'] = sub_Q.mean().item()

        return metrics

    def update(self, replay_iter, expert_replay_iter, step):
        metrics = dict()

        if step % self.update_every_steps != 0:
            return metrics

        batch = next(replay_iter)
        raw_obs, action, reward, discount, sub_reward, sub_discount, next_raw_obs = utils.to_torch(batch, self.device)

        # augment
        if self.use_encoder and self.augment:
            raw_obs = self.aug(raw_obs.float())
            next_raw_obs = self.aug(next_raw_obs.float())
        else:
            raw_obs = raw_obs.float()
            next_raw_obs = next_raw_obs.float()

        if self.use_encoder:
            # encode
            obs = self.encoder(raw_obs)
            sub_obs = self.sub_encoder(raw_obs)
            with torch.no_grad():
                next_obs = self.encoder(next_raw_obs)
                next_sub_obs = self.sub_encoder(next_raw_obs)

        if self.use_tb:
            metrics['batch_reward'] = reward.mean().item()
            metrics['sub_batch_reward'] = sub_reward.mean().item()

        # update critic
        metrics.update(self.update_critic(obs, action, reward, discount, sub_reward, sub_discount, next_obs, sub_obs, next_sub_obs, step))

        # update actor
        if step % (self.update_every_steps * self.update_policy_freq) == 0:
            metrics.update(self.update_actor(obs.detach(), sub_obs.detach(), step))

        # update critic target
        utils.soft_update_params(self.critic, self.critic_target, self.critic_target_tau)

        # update encoder target
        if self.use_self_rewarder and step % self.update_target_every == 0:
            if self.use_encoder:
                self.encoder_target.load_state_dict(self.encoder.state_dict())
            self.trunk_target.load_state_dict(self.actor.trunk.state_dict())

        return metrics

    def init_demos(self, demos, cost_encoder, raw_demos=None):
        self.demos = [torch.Tensor(demo).float().to(self.device) for demo in demos]
        self.cost_encoder = cost_encoder
        self.raw_demos = raw_demos

    def compute_ot_reward_0(self, obs, exp, cost_matrix):
        transport_plan = optimal_transport_plan(
            obs, exp, cost_matrix, method='sinkhorn', niter=self.reward_niter,
        ).float()
        ot_rewards = -self.sinkhorn_rew_scale * torch.diag(
            torch.mm(transport_plan, cost_matrix.T)
        ).detach().cpu().numpy()
        return ot_rewards

    def compute_ot_reward_1(self, obs, exp, cost_matrix):
        transport_plan = mask_optimal_transport_plan(
            obs, exp, cost_matrix, self.mask, niter=self.reward_niter, epsilon=self.epsilon
        )
        ot_rewards = -self.sub_sinkhorn_rew_scale * torch.diag(
            torch.mm(transport_plan, cost_matrix.T)
        ).detach().cpu().numpy()
        return ot_rewards

    def compute_context_matrix(self, cost_matrix):
        res_cost_matrix = torch.zeros_like(cost_matrix)
        for i in range(self.context_num):
            idx = (torch.arange(cost_matrix.shape[1]) + i).clip(max=cost_matrix.shape[1] - 1)
            res_cost_matrix += cost_matrix[idx][:, idx]
        return res_cost_matrix / self.context_num

    def ot_rewarder(self, observations):
        prime_max_scores = - np.inf
        prime_final_ot_rewards = None

        sub_max_scores = - np.inf
        sub_final_ot_rewards = None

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
            cost_matrix = cosine_distance(obs, exp)
            cost_matrix = self.compute_context_matrix(cost_matrix)

            prime_ot_rewards = self.compute_ot_reward_0(obs, exp, cost_matrix)
            prime_ot_rewards_sum = np.sum(prime_ot_rewards)
            if prime_ot_rewards_sum > prime_max_scores:
                prime_max_scores = prime_ot_rewards_sum
                prime_final_ot_rewards = prime_ot_rewards

            sub_ot_rewards = self.compute_ot_reward_1(obs, exp, cost_matrix)
            sub_ot_rewards_sum = np.sum(sub_ot_rewards)
            if sub_ot_rewards_sum > sub_max_scores:
                sub_max_scores = sub_ot_rewards_sum
                sub_final_ot_rewards = sub_ot_rewards
        return prime_final_ot_rewards, sub_final_ot_rewards

    def save_snapshot(self):
        keys_to_save = ['actor', 'critic', 'prime_actor_opt', 'sub_actor_opt', 'critic_opt', 'sinkhorn_rew_scale']
        if self.use_encoder:
            keys_to_save += ['encoder', 'encoder_opt', 'sub_encoder', 'sub_encoder_opt']
        payload = {k: self.__dict__[k] for k in keys_to_save}
        return payload

    def load_snapshot(self, payload):
        for k, v in payload.items():
            self.__dict__[k] = v
        self.critic_target.load_state_dict(self.critic.state_dict())
        if self.use_encoder:
            self.encoder_target.load_state_dict(self.encoder.state_dict())

        # Update optimizers
        if self.use_encoder:
            self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=self.lr)
            self.encoder_opt.load_state_dict(payload['encoder_opt'].state_dict())
        self.prime_actor_opt = torch.optim.Adam(self.actor.get_prime_actor_params(), lr=self.lr)
        self.prime_actor_opt.load_state_dict(payload['prime_actor_opt'].state_dict())
        self.sub_actor_opt = torch.optim.Adam(self.actor.get_sub_actor_parmas(), lr=self.lr)
        self.sub_actor_opt.load_state_dict(payload['sub_actor_opt'].state_dict())
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.lr)
        self.critic_opt.load_state_dict(payload['critic_opt'].state_dict())