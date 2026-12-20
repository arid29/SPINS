"""Differentiable rendering with the LGM camera convention."""
import torch

from .lgm import TAN_FOV


def render(gaussians, poses):
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    xyz, opacity, scales, rotations, colors = gaussians
    near, far = 0.5, 2.5
    projection = poses.new_zeros(4, 4)
    projection[0, 0] = projection[1, 1] = 1 / TAN_FOV
    projection[2, 2] = (far + near) / (far - near)
    projection[3, 2] = -(far * near) / (far - near)
    projection[2, 3] = 1
    views = torch.linalg.inv(poses).transpose(-1, -2).contiguous()
    background = poses.new_ones(3)
    images, masks = [], []
    for pose, view in zip(poses, views):
        settings = GaussianRasterizationSettings(
            image_height=256, image_width=256, tanfovx=TAN_FOV, tanfovy=TAN_FOV,
            bg=background, scale_modifier=1.0, viewmatrix=view, projmatrix=view @ projection,
            sh_degree=0, campos=-pose[:3, 3], prefiltered=False, debug=False,
        )
        image, _, _, alpha = GaussianRasterizer(raster_settings=settings)(
            means3D=xyz.contiguous(), means2D=torch.zeros_like(xyz),
            colors_precomp=colors.contiguous(), opacities=opacity.contiguous(),
            scales=scales.contiguous(), rotations=rotations.contiguous(),
        )
        images.append(image.clamp(0, 1))
        masks.append(alpha)
    return torch.stack(images), torch.stack(masks)
