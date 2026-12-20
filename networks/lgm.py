"""Four-view LGM reconstruction adapted from 3DTopia/LGM."""
import math

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file
from torchvision.transforms.functional import normalize

from .unet import UNet

TAN_FOV = math.tan(math.radians(49.1) / 2)


def ray_features(poses, size):
    # Pixel centers in the renderer's right-down-forward camera convention.
    axis = (torch.arange(size, device=poses.device) + 0.5 - size / 2) * (2 * TAN_FOV / size)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    rays = torch.stack((x, y, torch.ones_like(x)), dim=-1)
    directions = F.normalize(torch.einsum("vij,hwj->vhwi", poses[:, :3, :3], rays), dim=-1)
    centers = poses[:, None, None, :3, 3].expand_as(directions)
    moments = torch.cross(centers, directions, dim=-1)
    return torch.cat((moments, directions), dim=-1).permute(0, 3, 1, 2)


class LGM(nn.Module):
    def __init__(self):
        super().__init__()
        self.unet = UNet(
            9, 14,
            down_channels=(64, 128, 256, 512, 1024, 1024),
            down_attention=(False, False, False, True, True, True),
            up_channels=(1024, 1024, 512, 256, 128),
            up_attention=(True, True, True, False, False),
        )
        self.conv = nn.Conv2d(14, 14, 1)

    def forward(self, rgb, poses):
        if rgb.shape != (4, 3, 256, 256) or poses.shape != (4, 4, 4):
            raise ValueError("Expected four 256x256 RGB views and four camera poses")
        images = normalize(rgb, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        features = torch.cat((images, ray_features(poses, 256)), dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
            raw = self.conv(self.unet(features)).permute(0, 2, 3, 1).reshape(-1, 14)
        xyz, opacity, scale, rotation, color = raw.float().split((3, 1, 3, 4, 3), dim=-1)
        return (xyz.clamp(-1, 1), opacity.sigmoid(), 0.1 * F.softplus(scale),
                F.normalize(rotation, dim=-1), 0.5 * color.tanh() + 0.5)


def load_model(checkpoint):
    model = LGM()
    model.load_state_dict(load_file(str(checkpoint)))
    return model.cuda()
