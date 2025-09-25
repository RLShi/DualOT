import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.transforms import Normalize, Resize
from pathlib import Path

def get_cost_encoder(name, device):
    if name == 'resnet':
        encoder = ResNet().to(device)
        encoder.eval()
    else:
        raise NotImplementedError
    return encoder

class ResNet(nn.Module):
    def __init__(self):
        super(ResNet, self).__init__()
        file_path = list(Path(__file__).parent.glob("*resnet50*.pth"))
        if file_path:
            self.encoder = models.resnet50()
            self.encoder.load_state_dict(torch.load(file_path[0], weights_only=True))
        else:
            self.encoder =models.resnet50(weights="ResNet50_Weights.IMAGENET1K_V1")
        self.img_norm = Normalize(mean=torch.tensor([0.485, 0.456, 0.406]),
                                    std=torch.tensor([0.229, 0.224, 0.225]))
        self.img_resize = Resize(size=(224, 224))

    def forward(self, obs):
        if obs.shape[-1] == 84:
            obs = self.img_resize(obs)
        obs = obs[:,-3:] / 255.0
        h = self.img_norm(obs)
        i = 0
        for m in list(self.encoder.children()):
            i += 1
            if i <= 8:
                h = m(h)
        h = h.view(obs.shape[0], -1)
        return h