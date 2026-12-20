"""Train on subjects 0000-0499 with four views per subject.

python train.py /path/to/renders /path/to/model.safetensors
"""
import argparse
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from dataloaders.thuman import TRAIN_IDS, load_views
from networks.lgm import load_model
from networks.renderer import render


def rotate_orbit(poses, degrees):
    # The first two cameras determine the signed orbit axis.
    delta = poses[1, :3, :3] @ poses[0, :3, :3].T
    skew = (delta - delta.T) / 2  # sin(90 degrees) = 1
    angle = math.radians(degrees)
    rotation = torch.eye(3, device=poses.device) + math.sin(angle) * skew
    rotation += (1 - math.cos(angle)) * (skew @ skew)
    center = poses[:, :3, 3].mean(0)
    shifted = poses.clone()
    shifted[:, :3, :3] = rotation @ poses[:, :3, :3]
    shifted[:, :3, 3] = center + (poses[:, :3, 3] - center) @ rotation.T
    return shifted


def cycle_loss(model, perceptual, rgb, alpha, poses, degrees):
    with torch.no_grad():
        shifted = rotate_orbit(poses, degrees)
        synthetic, _ = render(model(rgb, poses), shifted)
    pred, mask = render(model(synthetic, shifted), poses)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
        lpips = perceptual(pred * 2 - 1, rgb * 2 - 1).mean()
    return F.mse_loss(pred, rgb) + F.mse_loss(mask, alpha) + lpips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renders", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("cycle4.safetensors"))
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    if args.output.resolve() == args.checkpoint.resolve():
        parser.error("Choose an output path different from the initialization checkpoint")

    from kiui.lpips import LPIPS

    random.seed(42)
    torch.manual_seed(42)
    model = load_model(args.checkpoint).train()
    perceptual = LPIPS(net="vgg").cuda().eval().requires_grad_(False)
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=4e-6, weight_decay=0.05, betas=(0.9, 0.95))
    for epoch in range(args.epochs):
        subjects = list(TRAIN_IDS)
        random.shuffle(subjects)
        cap = min(18, 1 + epoch // 3)
        total = 0.0
        for subject in subjects:
            degrees = random.choice((-1, 1)) * 5 * random.randint(1, cap)
            optimizer.zero_grad(set_to_none=True)
            rgb, alpha, poses = load_views(args.renders, subject)
            loss = cycle_loss(model, perceptual, rgb.cuda(), alpha.cuda(), poses.cuda(), degrees)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch + 1}  cycle loss {total / len(subjects):.6f}", flush=True)
        save_file(model.state_dict(), str(args.output))


if __name__ == "__main__":
    main()
