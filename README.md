# SPINS: Sparsely-Supervised Human Novel View Synthesis from a Single Image

**Accepted at [WACV 2027](https://wacv.thecvf.com/Conferences/2027/AcceptedPapers).**

## Abstract

Existing human novel view synthesis (NVS) methods typically rely on textured 3D scans, dense pose-aligned multiview images, or parametric body priors such as SMPL, making their training data costly to acquire and difficult to scale beyond controlled capture settings.
We present **SPINS**, a framework for single-image human NVS that learns feed-forward human 3D Gaussian Splatting (3DGS) from sparse 2D view supervision.
Given a single input image, a human-specific multiview diffusion module first synthesizes a small set of anatomically plausible canonical views.
An object-centric 3DGS reconstruction model, initialized from large-scale pretraining, is then adapted with only sparse 2D human views to convert the synthesized views into a 3DGS representation.
We introduce a sparsely supervised perturb-and-reconstruct objective: Gaussians predicted from the synthesized views are rendered at offset viewpoints, and the reconstruction obtained from those renderings must reproduce the original views.
Geometric errors that are invisible from the supervised views become visible once the asset is rendered from elsewhere, and the round trip converts them into reconstruction error that the model is driven to correct.
The objective, therefore, enforces stable geometry and appearance across viewpoints with nothing beyond the sparse 2D views as supervision.
Trained once on four views per subject of a single dataset, SPINS remains competitive with densely supervised methods across three benchmarks despite using no dense multiview, textured-mesh, or SMPL supervision, and is markedly more resilient to partial occlusions of the input view.
These results show that single-image human 3DGS can be learned without dense multiview capture, textured meshes, or explicit parametric body priors.

## Method

![SPINS generates canonical views, reconstructs a 3D human, renders offset views, and reconstructs again to match the original views.](assets/figures/SPINS_pipeline.png)

## Acknowledgements

We thank the authors of [LGM](https://github.com/3DTopia/LGM) for releasing their code and checkpoints and the creators of [THuman2.0](https://github.com/ytrock/THuman2.0-Dataset) for making the dataset available.

## BibTeX

```bibtex
@inproceedings{dutta2027spins,
  title     = {{SPINS}: Sparsely-Supervised Human Novel View Synthesis from a Single Image},
  author    = {Dutta, Arindam and Zheng, Meng and Gao, Zhongpai and Planche, Benjamin and
               Choudhuri, Anwesa and Chen, Terrence and Wu, Ziyan and Roy-Chowdhury, Amit K.},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027},
  note      = {Accepted}
}
```
