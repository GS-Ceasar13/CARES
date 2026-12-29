# CARES: Coherent Alignment and Risk-aware Exemplar Selection for Medical VQA

[![Journal](https://img.shields.io/badge/IEEE%20J--BHI-JBHI--05313--2026-blue.svg)](https://www.embs.org/jbhi/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-yellow.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-red.svg)](https://pytorch.org/)

Official source code, experiment manifests, non-image Official Test OPEN predictions, lightweight alignment and gate checkpoints, and paired bootstrap scoring scripts for:

> **CARES: Coherent Alignment and Risk-aware Exemplar Selection for Medical Visual Question Answering**  
> Shuai Guo, Zhixiang Zhang, Lingzhao Meng, Shaohua Cao, Zhaoxi Wu, Qiankun Li, and Zengxiang Li\*  
> *IEEE Journal of Biomedical and Health Informatics* (`JBHI-05313-2026`)  
> (\*Corresponding author: Zengxiang Li, `shawn.li.zx@singhealth.com.sg`)

---

## Overview

**CARES** is a lightweight exemplar-construction and pre-generation routing framework for **100% frozen** medical vision--language models (primary backbone: `Qwen/Qwen2.5-VL-3B-Instruct`) and a **100% frozen BiomedCLIP** encoder. Every experiment retrieves strictly from each benchmark's official training split without external corpora or VLM fine-tuning.

The pipeline consists of three modular components:
1. **Cross-modal Alignment Head** (`src/xalign_v3/xalign_v3_core.py`): A compact two-layer residual MLP over frozen 512-D BiomedCLIP image and question embeddings trained with multi-positive contrastive loss to score joint image--question support for candidate answers.
2. **Deterministic Anchor-Based Top-5 $\to$ Top-3 Grouping Rule** (`Algorithm 1` in the manuscript): Visits ranked candidates in descending cross-modal support order with zero random seed and zero learned parameters, comparing each unassigned candidate against the group's highest-support anchor ($\gamma = 0.75$, exact equality for `"yes"`/`"no"`).
3. **Linear Risk-aware Injection Gate** (`src/xalign_v3/xalign_v3_risk.py`): A 30-parameter two-output linear layer over standardized 14-dimensional audit features fitted on image-grouped out-of-fold (OOF) paired predictions to choose `Inject` or `Bypass` before a single VLM call.

---

## Headline Official Test OPEN Results (`Qwen2.5-VL-3B-Instruct`, Frozen)

| Benchmark (`Official Test OPEN`) | Plain Base EM / Rec (%) | Strongest External Baseline EM / Rec (%) | **CARES EM / Rec (%)** | Active Wrong-Flip (%) $\downarrow$ | Net Gain vs. Base (pp) | Gate Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **VQA-RAD** ($n=200$, $120$ clusters) | 25.00 / 36.88 | 23.50 / 32.86 (`RULE-adapted`) | **27.00 / 37.59** | **1.33** | **+2.00** | 22.5 |
| **SLAKE 1.0** ($n=645$, $96$ clusters) | 41.09 / 48.42 | 62.02 / 70.62 (`FactMM-RAG-adapted`) | **68.11 / 76.88** | **2.38** | **+27.03** | 86.2 |
| **PathVQA** ($n=3,357$, $849$ clusters) | 2.32 / 5.49 | 21.39 / 25.59 (`RULE-adapted`) | **23.41 / 27.42** | 1.15 | **+21.09** | 99.6 |

- **Zero-Retuning Cross-Backbone Transfer (`Table IX`, `Supplementary Table S15`)**: Reusing the exact same frozen alignment heads and 30-parameter linear gates improves Open Recall over Base and lowers Wrong-Flip below Always Inject in **15 of 15** model--dataset pairs across `InternVL2.5-2B`, `Phi-3.5-Vision-4B`, `Qwen2-VL-2B`, `Qwen2.5-VL-3B`, and `Qwen2.5-VL-7B`.
- **VQA-Med 2019 Validation (`Supplementary Table S16`)**: Reaches **53.90% Exact Match** and **57.95% Token Recall** across all 2,000 official development questions (+36.25 pp over Plain Base).

---

## Repository Layout

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── src/
│   ├── xalign_v3/              # Core alignment head, deterministic anchor grouping, risk gate, unit tests
│   ├── xalign_v5/              # Clean protocol, prompt templates, PathVQA Span router, inference & scoring
│   └── reanalysis/             # Unified OPEN scoring, 20,000-draw cluster bootstrap, ablation & gate replay
├── weights/
│   ├── v5_frozen_9fold/
│   │   ├── alignment_heads/    # 9 primary frozen Cross-modal Alignment Head checkpoints (3 datasets x 3 folds)
│   │   ├── risk_gates/         # 9 primary frozen Risk-aware Injection Gate checkpoints (3 datasets x 3 folds)
│   │   └── router/             # Frozen PathVQA Span router manifest (SHA-256 prefix: ff5e6e0b)
│   └── dev_candidate_B_27fold/ # 27 source-isolated development fold checkpoints (state.pt + fit.json)
├── manifests/
│   ├── v5_9fold_policies.json              # Primary per-fold class weights, lambda, tau, and SHA-256 prefixes (Table S18)
│   ├── train_oof_calibration_summary.json  # Out-of-fold gate discrimination records (AUROC & AUPRC; Table S11)
│   ├── WEIGHT_VALIDATION.json              # Frozen alignment head validation receipt
│   ├── UNGATED_EVIDENCE_MANIFEST.json      # Precomputed ungated evidence package manifest
│   └── SHA256SUMS.txt                      # 93 verified SHA-256 checksums for all weights, manifests, and predictions
├── predictions/
│   ├── official_test_open_main/            # Per-head & per-QID Official Test OPEN predictions & paired 95% CIs (Tables III, V, S2, S3)
│   ├── official_test_open_image_shuffle/   # Per-head & per-QID Current-Image Shuffle predictions and scores (Table IV)
│   └── official_test_open_ablations/       # Per-head & per-QID Official Test OPEN ablation predictions and scores (Table VI)
└── scripts/
    ├── verify_release_integrity.py         # Verifies all 93 SHA-256 hashes and certifies zero raw medical images
    └── verify_release_integrity.ps1        # Windows PowerShell equivalent of the integrity & license check
```

---

## Dataset Access (No Raw Medical Images Redistributed)

In strict compliance with third-party dataset licenses, **zero raw medical images from VQA-RAD, SLAKE 1.0, PathVQA, or VQA-Med 2019 are distributed in this repository**. Obtain the official datasets directly from their original maintainers:

- **VQA-RAD**: Lau et al., *Scientific Data*, 2018
- **SLAKE 1.0**: Liu et al., *IEEE ISBI*, 2021 (English split)
- **PathVQA**: He et al., *ACL*, 2021 (official train/test splits)
- **VQA-Med 2019**: Ben Abacha et al., *ImageCLEF*, 2019 (official train/dev splits)

All fold assignments, prediction records, and image-content clusters link deterministically by question ID (`qid`) and image SHA-256 digest.

---

## Quick Verification

```bash
pip install -r requirements.txt
python scripts/verify_release_integrity.py
pytest src/xalign_v3/tests src/xalign_v5/tests
```

On Windows PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/verify_release_integrity.ps1
```
