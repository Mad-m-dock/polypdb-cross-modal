# ============================================================
# 02_train_eval.py
# YOLO26s training + cross-modal evaluation
# Run on Kaggle after 01_data_prep.py
# ============================================================

import os, numpy as np, torch, yaml, cv2
from pathlib import Path
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou

# Config
MODEL      = 'yolo26s.pt'
EPOCHS     = 100
BATCH      = 32
IMGSZ      = 640
CONF       = 0.25
IOU_NMS    = 0.45
YOLO_DATASET = Path('/kaggle/working/yolo_dataset')
DATA_WLI   = str(YOLO_DATASET / 'dataset.yaml')
OUTPUT_DIR = '/kaggle/working/runs'
RUN_NAME   = 'yolo26s_wli'


def compute_miou(model, data_yaml, split='val', conf=0.25):
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    base = Path(data_yaml).parent
    img_dir = base / cfg.get(split, 'images/val')
    label_dir = Path(str(img_dir).replace('images', 'labels'))
    all_ious = []
    for img_path in sorted(list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png'))):
        label_path = label_dir / (img_path.stem + '.txt')
        if not label_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes = []
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cx, cy, bw, bh = map(float, parts[1:5])
                    gt_boxes.append([(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h])
        if not gt_boxes:
            continue
        gt_tensor = torch.tensor(gt_boxes, dtype=torch.float32)
        result = model(str(img_path), conf=conf, verbose=False)[0]
        if len(result.boxes) == 0:
            all_ious.extend([0.0] * len(gt_boxes))
            continue
        iou_matrix = box_iou(gt_tensor, result.boxes.xyxy.cpu())
        all_ious.extend(iou_matrix.max(dim=1).values.tolist())
    return float(np.mean(all_ious)) if all_ious else 0.0


def get_metrics(model, data_yaml, label=''):
    metrics = model.val(data=data_yaml, imgsz=IMGSZ, batch=BATCH,
                        conf=CONF, iou=IOU_NMS, verbose=False)
    p = float(metrics.box.p[0])
    r = float(metrics.box.r[0])
    f1 = 2*p*r/(p+r) if (p+r) > 0 else 0.0
    map50 = float(metrics.box.map50)
    map5095 = float(metrics.box.map)
    miou = compute_miou(model, data_yaml, conf=CONF)
    print(f"\n{'='*40}\n  {label}\n{'='*40}")
    print(f"  P:{p:.4f} R:{r:.4f} F1:{f1:.4f} mIoU:{miou:.4f} mAP50:{map50:.4f} mAP50-95:{map5095:.4f}")
    return {'label': label, 'P': p, 'R': r, 'F1': f1, 'mIoU': miou, 'mAP50': map50, 'mAP5095': map5095}


# Train
model = YOLO(MODEL)
model.train(
    data=DATA_WLI, epochs=EPOCHS, batch=BATCH, imgsz=IMGSZ,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    flipud=0.5, fliplr=0.5, mixup=0.1, copy_paste=0.1, close_mosaic=10,
    cache='ram', device=0, project=OUTPUT_DIR, name=RUN_NAME,
    save=True, plots=True, verbose=True,
)

BEST_WEIGHTS = f'{OUTPUT_DIR}/{RUN_NAME}/weights/best.pt'
best_model = YOLO(BEST_WEIGHTS)
all_results = []

# Evaluate WLI
all_results.append(get_metrics(best_model, DATA_WLI, 'WLI (train modality)'))

# Cross-modal evaluation
MODALITIES = ['NBI', 'BLI', 'FICE', 'LCI']
MODALITY_YAMLS = {m: str(YOLO_DATASET / f'dataset_{m.lower()}.yaml') for m in MODALITIES}
[open(v, 'w').write(yaml.dump({'path': str(YOLO_DATASET), 'train': 'images/train',
    'val': f'images/test/{m}', 'test': f'images/test/{m}', 'nc': 1, 'names': ['polyp']}))
 for m, v in MODALITY_YAMLS.items()]

for mod, yaml_path in MODALITY_YAMLS.items():
    all_results.append(get_metrics(best_model, yaml_path, mod))

# Summary
print("\n" + "="*60)
for r in all_results:
    print(f"{r['label'].split()[0]:<8} mAP50={r['mAP50']:.4f} mAP50-95={r['mAP5095']:.4f}")
print("Done.")
