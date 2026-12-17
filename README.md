# Masked Video–Action Prediction

**Zihan Jin, Dongze Ye, Shawn Li, Yuehan Qin, Defu Cao, Yue Zhao**  
*University of Southern California*

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b)](paper/VAJP.pdf)
[![Data & Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Data%20%26%20Checkpoints-yellow)](https://huggingface.co/datasets/Zihan-Zoe/VA-Joint-Predictor)
[![License: MIT](https://img.shields.io/badge/License-MIT-6a4ce2)](LICENSE)

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="VAJP: one model, different masks">
</p>

> **Actions are not merely conditions of a world model; they are part of the world being modeled.**

## Overview

Today's latent world models learn one mapping: given the current frame and an action, predict the next frame. Inferring the action behind a transition then needs a separate inverse model, and planning needs a policy head or thousands of sampled rollouts.

The **Video–Action Joint Predictor (VAJP)** writes a trajectory as one interleaved sequence of frames and actions and trains a single bidirectional Transformer to fill in whatever is masked:

- **Mask the future** → forward prediction
- **Mask the actions** → action inference
- **Keep only the start and the goal** → planning, in a single forward pass with no search

One model, one checkpoint, different masks.

Naive joint training collapses into *action blindness*: frames are predicted well, but the predictions ignore the actions. VAJP removes its two causes with **Block-Span Joint Masking** (masking whole contiguous blocks, so the model cannot interpolate between neighboring frames) and **visual-only regularization** (SIGReg on frame tokens only).

## Repository Structure

```text
VA-Joint-Predictor/
├── vajp/
│   ├── model.py      # VAJPBlock (frozen-feature model), PixelVAJP (ViT-Tiny from pixels), ForwardOnlyPredictor
│   ├── masks.py      # Block-Span Joint Masking and the unseen evaluation masks
│   ├── sigreg.py     # SIGReg (i.i.d. slices, default) and Orth-SIGReg (orthogonal slices)
│   ├── planner.py    # 1-Shot planner (one forward pass) and CEM
│   └── metrics.py    # probes, effective rank, counterfactual action separation
├── scripts/
│   ├── train_vajp_features.py   # train on cached DINOv2 features
│   ├── train_vajp_pixels.py     # train end-to-end from raw pixels
│   ├── eval_orth_sigreg_slope.py   # estimator-variance check for Orth-SIGReg
│   └── reproduce_tables.py         # print the paper tables from results/*.json
├── results/          # archived result JSONs for every table in the paper
├── assets/           # project-page figures
└── paper/VAJP.pdf
```

## Quick Start

```bash
pip install -r requirements.txt

# Print the paper tables from the archived result files
python scripts/reproduce_tables.py

# Train VAJP on cached DINOv2 features (use --mode fwd_only for the forward-only baseline)
python scripts/train_vajp_features.py --data path/to/features.pt --mode joint --sigreg iid

# Train VAJP end-to-end from raw pixels (ViT-Tiny encoder)
python scripts/train_vajp_pixels.py --data path/to/pixels.pt --sigreg iid
```

`--sigreg orth` switches to the orthogonal-slice variant used in the ablations.

## Data and Checkpoints

- **Environments.** TwoRoom, 3D Cube, Push-T and Reacher come from [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel). FluidRowing-NS is our own Navier–Stokes environment; it is described in the paper appendix.
- **Result files and checkpoints** are on Hugging Face: [Zihan-Zoe/VA-Joint-Predictor](https://huggingface.co/datasets/Zihan-Zoe/VA-Joint-Predictor).

## License

| What | License |
| :--- | :--- |
| Code in this repository | [MIT](LICENSE) |
| Result JSONs and released checkpoints (Hugging Face) | MIT |
| Paper PDF (`paper/VAJP.pdf`) | © 2026 the authors; the arXiv version carries its own license |

Third-party components keep their own licenses:

| Component | Used for | License |
| :--- | :--- | :--- |
| [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) | benchmark environments | MIT |
| [OGBench](https://github.com/seohongpark/ogbench) | 3D Cube | MIT |
| [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) | Push-T | MIT |
| [DeepMind Control Suite](https://github.com/google-deepmind/dm_control) | Reacher, BallInCup | Apache-2.0 |
| [DINOv2](https://github.com/facebookresearch/dinov2) | frozen visual features | Apache-2.0 |
| [LeWM](https://github.com/lucas-maes/le-wm) | baseline (official code) | MIT |
| [DINO-WM](https://github.com/gaoyuezhou/dino_wm) | baseline (official code) | MIT |

## Citation

The arXiv identifier will be filled in once the paper is posted.

```bibtex
@article{jin2026vajp,
  title         = {Masked Video--Action Prediction},
  author        = {Jin, Zihan and Ye, Dongze and Li, Shawn and Qin, Yuehan and Cao, Defu and Zhao, Yue},
  journal       = {arXiv preprint arXiv:XXXX.XXXXX},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  year          = {2026}
}
```
