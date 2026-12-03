<div align="center">

# 🧠 Bayesian MK-3D-UNet

### Anatomy-guided 3D lesion segmentation in abdominal CT

**A multi-kernel Bayesian 3D U-Net learns where 12 abdominal organs are, then uses that map to stop the lesion model from predicting tumours in impossible places.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![MONAI](https://img.shields.io/badge/MONAI-1.6-00A3E0)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Params](https://img.shields.io/badge/params-15.1M-555)
![Status](https://img.shields.io/badge/use-research%20only-orange)

<img src="evaluation/stage2_anatomy_gate/representative_exports/LiTS_Batch2_LiTS_Batch2_0057_0000/comparison.png" width="95%" alt="CT slice, ground truth, baseline and anatomy-gated predictions">

<sub>LiTS case 0057: anatomy gating removes false positives outside the organ. Dice <b>0.187 → 0.535</b>.</sub>

</div>

---

## ✨ Highlights

| | |
|---|---|
| 🏗️ **Custom architecture** | Multi-kernel 3D U-Net with parallel 3×3, 5×5 and 7×7 branches, deep supervision and MC-dropout. **15.1M** parameters. |
| 🫁 **Learns anatomy at scale** | Trained on **1,399 CT volumes** from BTCV, AMOS22 and TotalSegmentator to segment **12 organs**. |
| 🎯 **Anatomy-guided lesion detection** | Organ masks become a spatial "gate" that removes impossible predictions. Liver/kidney Dice **+0.067**, pancreas Dice **2.75×**. |
| 📦 **End-to-end pipeline** | Preprocessing → patch training → full-volume sliding-window inference → NIfTI / JSON export → Streamlit app. |
| 🔬 **Honest evaluation** | Micro and per-case metrics, the precision/recall trade-off reported openly, and failure cases kept in the report. |

## 📊 Results

| Experiment | Evaluated on | Baseline | **With anatomy gate** |
|---|---|---:|---:|
| Stage 1: 12-organ anatomy | 157 validation volumes | — | Dice **0.614** |
| Liver/kidney lesions (LiTS + KiTS19) | 69 cases | Dice 0.514 · Precision 0.397 | Dice **0.581** · Precision **0.569** |
| Pancreas lesions (MSD Task07) | 56 full volumes | Dice 0.095 · Precision 0.054 | Dice **0.261** · Precision **0.322** |

<details>
<summary><b>Full breakdown</b></summary>

**LiTS + KiTS19 (69 cases, 15 mm gate, threshold 0.65)**

| Subset | Cases | Baseline Dice | Gated Dice |
|---|---:|---:|---:|
| LiTS Batch 1 | 6 | 0.430 | **0.639** |
| LiTS Batch 2 | 21 | 0.459 | **0.644** |
| KiTS19 | 42 | 0.539 | **0.558** |
| **Overall** | **69** | **0.514** | **0.581** |

| Metric | Baseline | Gated |
|---|---:|---:|
| IoU | 0.346 | **0.409** |
| Precision | 0.397 | **0.569** |
| Recall | **0.732** | 0.593 |
| Predicted / true volume | 1.84 | **1.04** |

**Task07 Pancreas (56 full volumes, 15 mm pancreas gate, threshold 0.80)**

| Metric | Baseline | Gated |
|---|---:|---:|
| Micro Dice | 0.095 | **0.261** |
| IoU | 0.050 | **0.150** |
| Precision | 0.054 | **0.322** |
| Recall | **0.399** | 0.220 |
| Predicted / true volume | 7.40 | **0.68** |

Per case: mean Dice 0.204, median 0.062. 9 cases reach Dice ≥ 0.50 (best **0.807**), and 23 cases score 0.

</details>

> **Trade-off:** the gate greatly improves precision and Dice but lowers recall, because it can cut off true lesion voxels when the organ mask is incomplete.

## 🖼️ Visual results

<table>
<tr>
<td width="50%"><img src="evaluation/stage2_anatomy_gate/representative_exports/LiTS_Batch1_LiTS_Batch1_0010_0000/comparison.png" alt="LiTS case 0010"><br><sub>LiTS 0010: Dice 0.428 → <b>0.753</b></sub></td>
<td width="50%"><img src="evaluation/stage2_anatomy_gate/representative_exports/KiTS19_KiTS19_0046_0000/comparison.png" alt="KiTS case 0046"><br><sub>KiTS19 0046: Dice 0.403 → <b>0.739</b></sub></td>
</tr>
</table>

<p align="center">
  <img src="evaluation/visual_results_stage3/case157_stage3_3d_visualization.png" width="90%" alt="3D view of pancreas, true lesion and predicted lesion"><br>
  <sub>Stage 3, pancreas case 157 in 3D: ground-truth pancreas, ground-truth lesion and predicted lesion</sub>
</p>

## 🏗️ How it works

```mermaid
flowchart TD
    A[3D CT volume] --> B[Preprocess<br/>reorient · resample · clip HU · normalise]
    B --> C[Stage 1<br/>Bayesian MK-3D-UNet<br/>12 organs + background]
    B --> D[Stage 2<br/>Lesion model<br/>background · organ · lesion]
    C --> E[Anatomy gate<br/>organ mask dilated by 15 mm]
    D --> F[Lesion probability map]
    E --> G[Gated lesion mask]
    F --> G
    G --> H[NIfTI mask · probability map · JSON report<br/>volume in mL · connected components]
```

**Model: `BayesianMKUNet3D`** ([`models/bayesian_mk_unet3d.py`](models/bayesian_mk_unet3d.py))
- 4-level 3D encoder–decoder with a bottleneck
- Each block runs **3×3, 5×5 and 7×7** convolutions in parallel, so it sees small and large structures at once
- Auxiliary deep-supervision heads (weight 0.2)
- Dropout layers for **Monte Carlo** sampling and uncertainty experiments

**Training setup (Stage 1)**

| | |
|---|---|
| Data | BTCV + AMOS22 + TotalSegmentator: 1,242 train / 157 val volumes |
| Spacing / patch | 1.5 × 1.5 × 3.0 mm · 96 × 96 × 64 voxels, foreground-centred crops |
| Loss / optimiser | DiceCE + deep supervision · AdamW (lr 1e-4) · cosine LR · mixed precision |
| Hardware | NVIDIA RTX 4000 Ada (20 GB) |

**Downstream tracks**
- **Liver/kidney (LiTS + KiTS19):** the gate uses Stage 1 liver and kidney classes.
- **Pancreas (MSD Task07):** fine-tuned from Stage 1 weights with lesion-aware patch sampling (32 × 96 × 96). It is then run on full volumes with Gaussian-blended sliding windows, and the result is gated by the predicted pancreas.

## 🖥️ Streamlit app

Upload a CT scan (`.nii` / `.nii.gz`), choose **Pancreas** or **Liver/Kidney** mode, and get:
- a lesion mask and probability map (downloadable NIfTI)
- predicted lesion volume in **mL** and connected-component counts
- a JSON report with model, threshold and gate settings

```bash
streamlit run inference/app.py
```

## 🚀 Getting started

```bash
git clone https://github.com/praveen8978-ux/Bayesian-MK-3D-Unet.git
cd Bayesian-MK-3D-Unet
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt  # plus a CUDA build of PyTorch for your GPU
```

Datasets and trained checkpoints are **not** included in the repo because of their size. Download the public datasets (BTCV, AMOS22, TotalSegmentator, LiTS, KiTS19, MSD Task07) and place checkpoints at:

```text
training/checkpoints_exp5_samples4/best.pth                            # Stage 1 anatomy
datasets/stage2/models/stage2_best_balanced.pth                        # LiTS/KiTS lesion model
datasets/stage2/models/task07_finetune_v2/latest_task07_finetune.pth   # Pancreas lesion model
```

<details>
<summary><b>Key scripts</b></summary>

| Step | Script |
|---|---|
| Stage 1 preprocessing | `preprocessing/preprocess_stage1_volumes.py`, `preprocessing/prepare_stage1.py` |
| Stage 1 training | `training/train_stage1.py` |
| Stage 1 evaluation | `evaluation/evaluate_stage1.py`, `evaluation/uncertainty_stage1.py` |
| LiTS/KiTS gate evaluation | `evaluation/evaluate_stage2_anatomy_gate.py`, `evaluation/evaluate_stage2_anatomy_gate_v2.py`, `evaluation/export_stage2_representative_cases.py` |
| Pancreas fine-tuning | `train_stage2_task07_finetune.py` |
| Pancreas full-volume cascade | `evaluation/run_task07_stage3_export_v1.py` |
| Inference / app | `inference/predict.py`, `inference/app.py` |

Detailed write-ups: [`FINAL_BAYESIAN_MK3DUNET_PROJECT_REPORT.md`](FINAL_BAYESIAN_MK3DUNET_PROJECT_REPORT.md) · [`evaluation/STAGE1_BASELINE_REPORT.md`](evaluation/STAGE1_BASELINE_REPORT.md) · [`evaluation/FINAL_STAGE3_PROJECT_REPORT.md`](evaluation/FINAL_STAGE3_PROJECT_REPORT.md)

</details>

## 📁 Project structure

```text
├── models/          # BayesianMKUNet3D architecture
├── preprocessing/   # resampling, normalisation, dataset preparation
├── training/        # Stage 1 training loops and checks
├── stage3/          # pancreas cascade diagnostics and QC overlays
├── evaluation/      # metrics, gate evaluation, exports, reports, figures
├── inference/       # prediction pipeline + Streamlit app
└── configs/         # dataset and model configs
```

## ⚠️ Limitations

- Research prototype, **not a medical device**, not clinically validated.
- Results vary a lot between cases, and some pancreas cases score zero.
- The gate depends on the Stage 1 organ mask. If the mask misses part of the organ, lesions there are cut off (see KiTS19 case 0151 in the report).
- Patch-level validation Dice and full-volume Dice use different protocols and are not directly comparable.

## 👥 Team

Final-year capstone project, **SCOPE, VIT-AP University**

- **Manohar Talabattula**
- **Sumanth Kadiyam**
- **C.K.S.A. Hemanth Raman**
- **B. Praveen Reddy**

**Guide:** Allapati Rajya Lakshmi, Assistant Professor (Senior Grade 1), SCOPE, VIT-AP

Original team repository: [Manohar-Talabattula/Bayesian-MK-3D-Unet](https://github.com/Manohar-Talabattula/Bayesian-MK-3D-Unet)

## 🙏 Acknowledgements

Built on the public BTCV, AMOS22, TotalSegmentator, LiTS, KiTS19 and Medical Segmentation Decathlon datasets, and on PyTorch and MONAI. Please cite the original dataset papers if you use this work.
