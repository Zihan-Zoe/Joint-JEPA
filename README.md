# Don't Condition on Actions: Jointly Model Them
### **Joint-JEPA: Rethinking World Models as Multimodal Predictive Learning**

**Zihan Jin, Shawn Li, Yuehan Qin, Defu Cao, Yue Zhao**  
*University of Southern California*

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red)](paper/Joint-JEPA.pdf)
[![Hugging Face Data & Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Joint--JEPA-yellow)](https://huggingface.co/datasets/Zihan-Zoe/Joint-JEPA)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

> **Actions are not merely conditions of a world model; they are part of the world being modeled.**

**Paper:** [paper/Joint-JEPA.pdf](paper/Joint-JEPA.pdf)

---

## Overview

Mainstream JEPA world models inherit an asymmetric problem definition: actions are supplied only as one-way conditioning inputs while visual states are the sole prediction targets, $\hat{z}_{t+1} = F_\theta(z_t, a_t)$.

**Joint-JEPA** recasts world modeling as **equal-footing multimodal masked predictive learning** over interleaved video–action trajectories,
$$X = [u_0, b_0, u_1, b_1, \dots, b_{T-2}, u_{T-1}], \qquad \hat{Z}_{\text{masked}} = F_\theta(Z_{\text{visible}}, M),$$
inside a **single shared 4-layer bidirectional Transformer**—with **zero dedicated forward predictor, zero separate inverse dynamics model, and zero separate policy head**.

### Why Smaller, Faster, and One-Model Multi-Capability?
- **Smaller:** `1.15M` parameters on frozen `DINOv2` features (**17× smaller** than official `DINO-WM` `19.7M`; **15.7× smaller** than `LeWM` `18.0M`), and **`8.15M` vs. `18.03M` (2.2× smaller)** even when training the *exact same* from-scratch raw-pixel `ViT-Tiny` encoder against official `LeWM`.
- **Faster (5–7× Speedup via Zero-Search 1-Shot Planning):** Places start context and terminal goal at the window boundaries and reads out an action plan in **one forward pass (`1.8–2.0 ms`, zero search)** instead of `1,000+` CEM rollouts.
- **Two Action-Blindness Laws Diagnosed & Cured:**
  1. *Orthogonal Subspace Segregation:* Applying joint covariance/KL regularization to `[u; b]` splits video and action into disjoint orthogonal subspaces (`ActSep = 0.006`, `2.0%` CEM despite `0.793` open-loop $R^2$).
  2. *Temporal Interpolation Shortcuts:* Pure i.i.d. random per-token masking lets bidirectional attention linearly interpolate adjacent frames without reading actions (`ActSep = 0.062`, `12–18%` CEM).
  - **Cure:** Vision-only isotropic Gaussian regularization (`i.i.d. SIGReg` or drop-in variance-reduced `Orth-SIGReg`) + **Block-Span Joint Masking**.

---

## Headline Results (`N = 300`, 50 Held-Out Tasks, Seed 42)

### 1. Main 4-Domain Official Benchmark (Frozen `DINOv2`, Matched `1.15M` Backbone)
| Env (`N=300`) | Official `DINO-WM` (`19.7M`, CEM) | Official `LeWM` (`18.0M`, CEM) | `Fwd-Only` + `i.i.d.` (`1.15M`, CEM) | `Fwd-Only` + `Orth` (`1.15M`, CEM) | **`Joint-JEPA` + `i.i.d.`** (`1-Shot` / **CEM**) | **`Joint-JEPA` + `Orth`** (`1-Shot` / **CEM**) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TwoRoom`** | **100.0%** | 70.0% | 96.0% | 92.0% | 98.0% (`2.0ms`) / **100.0%** | 96.0% (`1.8ms`) / **100.0%** |
| **`3D Cube` (UR5e)** | 62.0% | 64.0% | 66.0% | 62.0% | 76.0% / **78.0%** | **78.0%** (`44.9mm`) / 74.0% |
| **`Push-T`** | 28.0% | 76.0% | 30.0% | 18.0% | 24.0% / 26.0% | 28.0% / **38.0%** |
| **`Reacher`** | 28.0% | 64.0% | 68.0% | **86.0%** | 8.0% / 46.0% | 8.0% / 50.0% |
| **4-Env Mean (CEM)** | 54.5% | 68.5% | 65.0% | 64.5% | 62.5% | **65.5%** |
| **3-Env Mean (excl. Reacher)** | 63.3% | 70.0% | 64.0% | 57.3% | 68.0% (`1-Shot` 66.0%) | **70.7%** (`1-Shot` **67.3%**) |

### 2. End-to-End From-Scratch Raw-Pixel `ViT-Tiny` (Identical Pixel Encoder, `2.2×` Smaller)
| Raw $224{\times}224$ Pixels (`N=300`) | Official `LeWM` (`18.03M`, CEM) | **Pixel `Joint-JEPA` (`8.15M`, 1-Shot)** | **Pixel `Joint-JEPA` (`8.15M`, CEM)** | Best Gain vs. `LeWM` | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`TwoRoom`** | 84.0% (`23.1px`, `17.3s`) | **88.0%** (**`18.4px`**, `3.4s`) | 82.0% (`19.3px`, `5.9s`) | **+4.0 pp** | **5.1×** |
| **`BallInCup`** | 16.0% (`8.71cm`, `93.3s`) | **58.0%** (`5.54cm`, `12.4s`) | **78.0%** (**`5.05cm`**, `12.3s`) | **+62.0 pp (4.9×)** | **7.6×** |
| **2-Domain Mean** | 50.0% | **73.0%** | **80.0%** | **+33.0 pp (83.0%)** | **6.3×** |

### 3. Non-Rigid Fluid Dynamics & Zero-Retrain OOD (`FluidRowing-NS`, Zero-Dye 2D Navier–Stokes)
- **`Fwd-Only` (`Orth`):** Nominal CEM `74.0%` | Moving Camera `±28px` `70.0%` | Visual OOD `74.0%`
- **`Joint-JEPA` (`Orth`):** Zero-Search 1-Shot **`98.0%`** | Nominal CEM **`98.0%`** | Moving Camera `90.0%` | Visual OOD **`100.0%`**
- **`Joint-JEPA` (`i.i.d.`):** Zero-Search 1-Shot **`98.0%`** | Nominal CEM `96.0%` | Moving Camera **`94.0%`** | Visual OOD `98.0%`

---

## Repository Structure

```text
Joint-JEPA/
├── joint_jepa/
│   ├── model.py        # JointJEPABlock (1.15M), PixelJointJEPA (8.15M ViT-Tiny), ForwardOnlyJEPA
│   ├── masks.py        # Block-Span Joint Masking + Strictly Unseen Eval Masks (Infill & Backward)
│   ├── sigreg.py       # i.i.d. SIGReg & Orth-QMC SIGReg (Epps-Pulley + Haar QR)
│   ├── planner.py      # Zero-Search 1-Shot (~1.8 ms) Direct Planner & Warm-Seeded CEM
│   └── metrics.py      # Effective Rank, Ridge Probe R^2, Counterfactual ActSepRatio
├── scripts/
│   ├── train_joint_jepa_features.py   # Train on cached DINOv2 4x4 features
│   ├── train_joint_jepa_pixels.py     # Train end-to-end from-scratch pixel ViT-Tiny
│   ├── eval_orth_sigreg_slope.py      # Verify M-projection variance reduction slope
│   └── reproduce_tables.py            # Verify all paper tables directly from results/*.json
└── results/                           # Complete archived JSON results for Tables 1–6
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Verify all 6 paper tables directly from archived benchmark JSONs
python scripts/reproduce_tables.py

# 2. Verify Orth-SIGReg vs i.i.d. SIGReg estimator variance slope
python scripts/eval_orth_sigreg_slope.py

# 3. Train Joint-JEPA on cached DINOv2 4x4 features
python scripts/train_joint_jepa_features.py --data path/to/features.pt --mode joint --sigreg orth

# 4. Train from-scratch raw-pixel ViT-Tiny Pixel Joint-JEPA
python scripts/train_joint_jepa_pixels.py --data path/to/pixels.pt --sigreg orth
```

### Data & Checkpoints
- **Official 4-Domain Benchmarks (`TwoRoom`, `OGBCube`, `Push-T`, `Reacher`):** Provided by [`stable-worldmodel`](https://github.com/facebookresearch/stable-worldmodel).
- **Archived Benchmark JSONs & Trained From-Scratch Pixel `ViT-Tiny` Checkpoints:** Hosted on Hugging Face at [`Zihan-Zoe/Joint-JEPA`](https://huggingface.co/datasets/Zihan-Zoe/Joint-JEPA).

---

## Citation

```bibtex
@article{jin2026jointjepa,
  title={Don't Condition on Actions: Jointly Model Them},
  author={Jin, Zihan and Li, Shawn and Qin, Yuehan and Cao, Defu and Zhao, Yue},
  year={2026}
}
```
