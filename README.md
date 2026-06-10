# Polyp Detection — Cross-Modal Generalization Study
**PolypDB | YOLO26s | WLI-trained → 4 unseen modalities**

Trained on White Light Imaging only (90% of dataset). Evaluated on 4 imaging modalities the model never saw during training.

> **Best epoch mAP@50 = 95.12%** (epoch 96 of 100) — trained on WLI only, zero-shot evaluated on LCI / FICE / NBI / BLI

## Results

| Modality | Images | P | R | F1 | mIoU | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|---|---|
| WLI (train) | 538 | 0.939 | 0.894 | 0.916 | 0.845 | 0.902 | 0.751 |
| LCI | 60 | 1.000 | 0.894 | 0.944 | 0.840 | **0.915** | 0.777 |
| FICE | 70 | 0.986 | 0.772 | 0.866 | 0.724 | 0.775 | 0.685 |
| NBI | 146 | 0.825 | 0.698 | 0.756 | 0.639 | 0.673 | 0.500 |
| BLI | 70 | 0.921 | 0.639 | 0.755 | 0.607 | 0.647 | 0.522 |

Best training epoch (epoch 96): mAP@50 = **95.1%**

## Why WLI-only training?

PolypDB has 3,558 WLI images (90% of dataset) vs 60–146 per minor modality. Training separately per modality overfits the small sets. The clinically relevant question: **does a model trained on standard white light generalize to enhanced imaging?**

This study answers that directly — one model, one training distribution, four held-out test sets.

## Training Config

```
Model     : YOLO26s (Ultralytics 8.4.6x, 9.47M params, 20.5 GFLOPs)
Epochs    : 100
Batch     : 32
Image     : 640px
Aug       : HSV(h=0.015,s=0.7,v=0.4) + flipud=0.5 + fliplr=0.5
            + mixup=0.1 + copy_paste=0.1 + close_mosaic=10
Hardware  : Kaggle T4 GPU (~2 hrs)
```

## Dataset Split

| Split | Modality | Images |
|---|---|---|
| train | WLI | 2,511 |
| val | WLI | 538 |
| test | WLI | 539 |
| test | NBI | 146 |
| test | BLI | 70 |
| test | FICE | 70 |
| test | LCI | 60 |

70/15/15 random split on WLI. Minor modalities used as test-only.

## Error Analysis (WLI val, 538 images)

| Category | Count |
|---|---|
| Complete miss (zero predictions) | 7 (1.3%) |
| Low confidence predictions (<0.5) | 27 |
| Imprecise boxes (IoU 0.5–0.75) | 36 |

## Why the Cross-Modal Gap Looks the Way It Does

**LCI generalizes best (91.5%)** — Linked Color Imaging enhances mucosal contrast while preserving white-light color balance. Its color statistics overlap substantially with WLI, making it the easiest transfer.

**FICE sits in the middle (77.5%)** — Flexible Spectral Imaging Color Enhancement uses post-processing to simulate narrow-band contrast. Partial WLI overlap explains the middle-ground performance.

**NBI and BLI drop significantly (67.3% / 64.7%)** — Narrow-band imaging highlights vascular patterns using blue (415nm) and green (540nm) light. This produces fundamentally different color statistics vs WLI. The gap is expected and clinically meaningful: these modalities require either multi-modal training or domain adaptation to close.

The gradient (LCI > FICE > NBI ≈ BLI) matches the spectral distance from WLI — suggesting the gap is driven by color distribution shift, not structural/anatomical differences.

## Repo Structure

```
polypdb-cross-modal/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_data_prep.py       # mask -> bbox, dataset split
│   └── 02_train_eval.py      # training + cross-modal evaluation
└── results/
    └── metrics_summary.json
```

## Reproduce

```bash
pip install -r requirements.txt

# 1. Prepare dataset (run on Kaggle with PolypDB input)
python notebooks/01_data_prep.py

# 2. Train + evaluate
python notebooks/02_train_eval.py
```

## Dataset

PolypDB — Jha et al. 2024
- Paper: https://arxiv.org/abs/2409.00045
- 3,904 colonoscopy images · 5 modalities · 3 hospitals (Norway, Sweden, Vietnam)
- Equipment: Olympus Evis Exera III (Norway/Sweden), Fujinon (Vietnam)

## Related Projects

- [รู้รอบกรุง](https://github.com/Stark-m-murdock/ruurobnkrung) — Thai civic RAG assistant for Bangkok municipal services (LINE OA)
- [Jenna OS](https://github.com/Stark-m-murdock/jenna-os-skeleton) — Autonomous multi-agent AI system with overnight execution
