"""Evaluate subjects 0500-0525 and save target and prediction rows.

python test.py /path/to/renders cycle4.safetensors [--all-views]
"""
import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from dataloaders.thuman import INPUT_VIEWS, TEST_IDS, load_views
from networks.lgm import load_model
from networks.renderer import render


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renders", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--all-views", action="store_true", help="Score all 12 views and the 8 unseen views")
    args = parser.parse_args()

    model = load_model(args.checkpoint).eval()
    args.output.mkdir(parents=True, exist_ok=True)
    views = tuple(range(12)) if args.all_views else INPUT_VIEWS
    source = [views.index(v) for v in INPUT_VIEWS]
    groups = {"input": source}
    if args.all_views:
        groups["all"] = list(range(12))
        groups["unseen"] = [i for i in range(12) if i not in source]

    errors = []
    for subject in TEST_IDS:
        rgb, _, poses = load_views(args.renders, subject, views)
        rgb, poses = rgb.cuda(), poses.cuda()
        gaussians = model(rgb[source], poses[source])
        pred, _ = render(gaussians, poses)
        errors.append((pred - rgb).square().mean((1, 2, 3)))
        save_image(torch.cat((rgb, pred)), args.output / f"{subject:04d}.png", nrow=len(views), padding=0)

    mse = torch.stack(errors)
    for name, indices in groups.items():
        psnr = -10 * mse[:, indices].mean(dim=1).log10()
        print(f"{name} PSNR {psnr.mean().item():.3f} dB")


if __name__ == "__main__":
    main()
