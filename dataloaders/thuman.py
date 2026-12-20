"""Load calibrated THuman2.0 views from img/0000/00.jpg, mask/0000/00.png
and parm/0000/00_extrinsic.npy (OpenCV world-to-camera)."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

INPUT_VIEWS = (0, 3, 6, 9)
TRAIN_IDS = range(500)
TEST_IDS = range(500, 526)


def load_views(root, subject, views=INPUT_VIEWS):
    images, masks, poses = [], [], []
    for view in views:
        stem = f"{subject:04d}/{view:02d}"
        with Image.open(root / "img" / f"{stem}.jpg") as image:
            rgb = pil_to_tensor(image.convert("RGB")).float() / 255
        with Image.open(root / "mask" / f"{stem}.png") as image:
            mask = (pil_to_tensor(image.convert("L")) > 0).float()
        images.append(rgb * mask + (1 - mask))
        masks.append(mask)
        extrinsic = torch.eye(4)
        extrinsic[:3] = torch.from_numpy(np.load(root / "parm" / f"{stem}_extrinsic.npy")[:3])
        poses.append(torch.linalg.inv(extrinsic))

    # Canonicalize the first camera in OpenGL coordinates, then return renderer poses.
    poses = torch.stack(poses)
    poses[:, :3, 1:3] *= -1
    front = torch.eye(4)
    front[2, 3] = 1.5
    poses = (front @ torch.linalg.inv(poses[0])) @ poses
    poses[:, :3, 1:3] *= -1
    rgb = F.interpolate(torch.stack(images), 256, mode="bilinear", align_corners=False)
    alpha = F.interpolate(torch.stack(masks), 256, mode="bilinear", align_corners=False)
    return rgb, alpha, poses
