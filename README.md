<div align="center">
<h1>VGGT-μ: Lightweight Relative Pose Regression at Scale</h1>

<a href="https://arxiv.org/abs/2611.36151"><img src="https://img.shields.io/badge/arXiv-2611.36151-b31b1b" alt="arXiv"></a>
<a href="https://www.davnords.com/vggt-mu"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>

[Ludvig Dillén*](https://scholar.google.com/citations?user=vaOyn1AAAAAJ), [David Nordström*](https://scholar.google.com/citations?user=-vJPE04AAAAJ), [Xinyue Zhang](https://scholar.google.com/citations?user=WvixLxcAAAAJ), [Yaroslava Lochman](https://scholar.google.com/citations?user=elZV2kYAAAAJ), [Janne Heikkilä](https://scholar.google.com/citations?user=SCR4RY8AAAAJ), [Fredrik Kahl](https://scholar.google.com/citations?user=P_w6UgMAAAAJ), [Viktor Larsson](https://scholar.google.com/citations?user=vHeD0TYAAAAJ)
</div>

<p align="center">
    <img src="assets/vggtmu.jpg" alt="example" width=100%>
    <br>
    <em>VGGT-μ estimates poses for 1,000 frames in two seconds while being more accurate than VGGT-Ω.</em>
</p>

## Overview
VGGT-μ estimates the cameras of hundreds of images in a single forward pass. It predicts the relative metric pose of every pair of images together with its uncertainty, and turns them into absolute poses by anisotropic pose averaging. It is a 120M-parameter model that loops one pair of frame-attention and global-attention blocks, and processes 500 images in 1.4 s using 5.3 GiB VRAM. Known poses and focal lengths, e.g. of the reference images in visual localization, can optionally be given as input.

## How to Use
```python
from vggtmu import VGGTMu, load_images

model = VGGTMu.from_pretrained().cuda()
images = load_images(["a.jpg", "b.jpg", "c.jpg"]).cuda()  # long side 256
out = model.predict(images)
out["extrinsics"]  # (1, N, 3, 4) camera-from-world, the first camera at the identity
out["intrinsics"]  # (1, N, 3, 3) for the input resolution
out["scale"]       # (1,) metres per unit of the translations
```
`uv run --extra eval demo.py <folder>` writes the cameras of a folder of images to `cameras.npz`. `predict` uses anisotropic pose averaging by default. Known poses and focal lengths are given with `vggtmu.build_conditioning`; the predicted cameras are then in the frame of the given poses (`Conditioning.to_input_frame`).

For 1,000 frames or more, the global attention is sparse by default ([ASAP-3R](https://asap3r.github.io), please cite it if you use it). At 1,000 frames `predict` is 2× faster, at 2,291 frames 2.5×, with pose AUC within 0.6 of dense on Cambridge. It needs Triton, which comes with PyTorch on Linux.
```python
from vggtmu import SparseAttention

model.sparse_attention = None                                           # always dense
model.sparse_attention = SparseAttention(budget=0.02, min_frames=1000)  # the default: 2% of the keys per query
```

For a video, `Odometry` tracks frames against cached keyframe blocks and keeps a pose graph with loop closures (`pip install vggtmu[odometry]`):
```python
from vggtmu.odometry import Odometry

vo = Odometry(model)
for image in load_images(video_frames):  # one at a time works too
    vo.add(image)
poses = vo.finish()  # (N, 4, 4) camera-to-world, in metres
```

For a sparse reconstruction, `reconstruct` refines VGGT-μ's cameras with [LoMa](https://github.com/davnords/LoMa) matches by rounds of triangulation and bundle adjustment. This is the method of [Keystone](https://github.com/sithu31296/keystone) ([Aung et al., *Proper Refinement Matters More Than Accurate SfM Initialization*](https://arxiv.org/abs/2611.39121)), reimplemented in PyTorch so that every step runs on the GPU. Please cite Keystone if you use it (`pip install vggtmu[reconstruction]`):
```python
from vggtmu.reconstruction import reconstruct

rec = reconstruct(model, paths)  # image files
rec.extrinsics, rec.intrinsics   # (N, 3, 4) camera-from-world in metres, (N, 3, 3) in pixels of the original images
rec.points, rec.colors           # (P, 3) and (P, 3) uint8
rec.save("sparse")               # COLMAP model, e.g. for Gaussian splatting
```
`uv run --extra reconstruction demo.py <folder> --reconstruct sparse` does the same for a folder of images. Each image is matched with the 20 images closest to it by VGGT-μ's cameras (`pairs="retrieval"` uses [MegaLoc](https://github.com/gmberton/MegaLoc), `pairs="exhaustive"` all pairs). Images of one size share a camera, and `shared_camera=False` gives every image its own, for photos from different cameras. `num_keypoints=2048` halves the matching time at a small cost in accuracy.

<details>
<summary>Differences from Keystone</summary>

The steps are Keystone's: LoMa matches, RANSAC verification, then rounds of triangulation, bundle adjustment and outlier filtering, using only the predicted cameras. The differences:
- PyTorch on the GPU instead of COLMAP and PoseLib, batched over all pairs, tracks and images (ETH3D: 5 s per scene end to end vs. 61 s for Keystone's refinement alone).
- Pairs from VGGT-μ's cameras instead of retrieval, and no chunking: VGGT-μ predicts 1,000+ images in one pass.
- Tracks link only matches that agree with the current cameras in 3D, so that wrong matches cannot chain distinct points together. Without this, a 1,220-frame video ends up worse than VGGT-μ's cameras.
- Filtering thresholds tighten over the rounds (16 → 4 px, 10° → 2°).

With the last two switched off, ETH3D gives 81.3 / 92.8 / 95.5, close to Keystone's own refinement of the same inputs (81.9 / 93.0 / 95.6).
</details>

## Setup/Install
```bash
pip install vggtmu
```
or, from a clone of this repository,
```bash
uv sync
```

## Benchmarks
Run from a clone of this repository; each command installs what its benchmark needs (`--extra eval`, `sfm` or `odometry`). Each benchmark reads its data from `data/` by default; download it yourself as described below. Results are written to `results/`.

**Multi-view relative pose on RealEstate10K.** Download the test split from the [source](https://google.github.io/realestate10k/) and save the frames of each test sequence in order as `data/re10k_test/<sequence>/images/0000.png, 0001.png, ...` (640x360). Our annotations, [re10k_test.jgz](https://github.com/davnords/storage/releases/download/vggtmu-v1.0/re10k_test.jgz), download automatically.
```bash
uv run --extra eval eval.py relpose
```

**Visual localization on Cambridge Landmarks.** The [official release](https://www.repository.cam.ac.uk/handle/1810/251342) of the five scenes in `data/cambridge/<Scene>`. Each query is localized from its 10 nearest training images (NetVLAD), given their poses (`--cond poses`) and also all focal lengths (`--cond poses+focals`).
```bash
uv run --extra eval eval.py visloc --cond poses+focals
```

**Global SfM on IMC 2023.** VGGT-μ's poses and focal lengths seed COLMAP, which triangulates the SIFT matches and runs bundle adjustment. The five `phototourism` scenes of the [IMC 2023](https://www.kaggle.com/competitions/image-matching-challenge-2023) training set in `data/imc2023/train/phototourism/<scene>`. Matching needs a CUDA build of [COLMAP 4.1.1](https://colmap.github.io/install.html); pycolmap has x86-64 wheels only.
```bash
uv run --extra sfm eval.py sfm --colmap /path/to/colmap
```

**Visual odometry on Cambridge Landmarks and ETH3D SLAM.** Eight Cambridge sequences from the official release in `data/cambridge/<Scene>/<seq>`, with the [retriangulated ground truth](https://drive.google.com/file/d/1esqzZ1zEQlzZVic-H32V6kkZvc4NeS15) unzipped into `data/cambridge`. The six ETH3D SLAM training sequences and the official evaluator download to `data/eth3d-slam` on first use (needs CMake and a C++ compiler).
```bash
uv run --extra odometry eval.py odometry --dataset cambridge
uv run --extra odometry eval.py odometry --dataset eth3d
```

**Reconstruction on ETH3D.** The 25 high-resolution multi-view scenes ([training](https://www.eth3d.net/data/multi_view_training_dslr_undistorted.7z) and [test](https://www.eth3d.net/data/multi_view_test_dslr_undistorted.7z) undistorted DSLR images) extracted into `data/eth3d`. Relative pose AUC over all image pairs, as in Keystone: about 83 / 93.4 / 95.8 at 1° / 3° / 5° after the refinement, from 9.0 / 34.4 / 48.5 for VGGT-μ's cameras, in 5 s per scene on a GH200 (Keystone's refinement of the same cameras and all-pairs matches: 81.9 / 93.0 / 95.6).
```bash
uv run --extra reconstruction eval.py reconstruction
```

**Runtime and memory.**
```bash
uv run --extra eval eval.py complexity
```

### Expected Results
The code in this repository reproduces the paper's numbers.

<details>
<summary>Paper vs. this repository</summary>

| Benchmark | Metric | Paper | This repository |
|---|---|---|---|
| RealEstate10K | AUC@30 / AUC@3 | 92.27 / 55.41 | 92.26 / 55.41 |
| Cambridge, poses | median m / ° / % within (0.5 m, 5°) | 0.31 / 0.32 / 74.0 | 0.31 / 0.32 / 74.1 |
| Cambridge, poses + focals | median m / ° / % within (0.5 m, 5°) | 0.18 / 0.31 / 87.1 | 0.18 / 0.31 / 87.1 |
| Odometry, Cambridge | ATE m / peak VRAM GiB | 1.13 / 0.6 | 1.09 / 0.63 |
| Odometry, ETH3D SLAM | ATE m / peak VRAM GiB | 0.54 / 0.7 | 0.56 / 0.65 |
| Global SfM, IMC 2023 | AUC@0.5 / 1 / 5 / 10 | 40.6 / 56.2 / 81.3 / 87.0 | 40.6 / 56.2 / 81.3 / 87.0 |
| Runtime, 500 frames | s / GiB (GH200) | 1.4 / 5.3 | 1.36 / 5.30 |

</details>

## Training
Training supervises on ground-truth poses and intrinsics while distilling VGGT-Ω at 256 px on MegaDepth (`data/megadepth` with `prep_scene_info/`, as in [DKM](https://github.com/Parskatt/DKM)). It needs the [DINOv3 ViT-B/16](https://github.com/facebookresearch/dinov3) weights for the encoder and the [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) 256 px checkpoint for the teacher.
```bash
uv sync --extra train
uv pip install git+https://github.com/facebookresearch/vggt-omega
uv run --no-sync torchrun --nproc-per-node 4 train.py --name megadepth \
    --dinov3 dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth --teacher vggt_omega_1b_256_text.pt
```
The released model was trained the same way on a mix of 19 datasets, which this repository does not include.

## Pretrained Weights
The weights download when the model is created. Direct link: [vggtmu.pt](https://github.com/davnords/storage/releases/download/vggtmu-v1.0/vggtmu.pt).

## Checklist
- [ ] Publish a depth head.

## Citation
```bibtex
@misc{dillen2026vggtmu,
      title={VGGT-$\mu$: Lightweight Relative Pose Regression at Scale},
      author={Ludvig Dillén and David Nordström and Xinyue Zhang and Yaroslava Lochman and Janne Heikkilä and Fredrik Kahl and Viktor Larsson},
      year={2026},
      eprint={2611.36151},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.36151},
}
```

The reconstruction reimplements Keystone. If you use it, please also cite
```bibtex
@article{aung2026keystone,
  title   = {Keystone: Proper Refinement Matters More Than Accurate SfM Initialization},
  author  = {Sithu Aung and Viktor Kocur and Yaqing Ding and Torsten Sattler and Zuzana Kukelova},
  journal = {arXiv preprint arXiv:2611.39121},
  year    = {2026}
}
```

## License
MIT. The DINOv3 encoder weights are under the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/). The sparse attention kernels in `src/vggtmu/sparse/` come from [ASAP-3R](https://github.com/ry-lu/asap3r) (MIT, The ASAP-3R Authors).
