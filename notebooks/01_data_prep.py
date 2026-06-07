# ============================================================
# 01_data_prep.py
# PolypDB: mask -> YOLO bbox, dataset split
# Run on Kaggle with PolypDB added as input dataset
# ============================================================

import shutil, random, cv2, yaml
from pathlib import Path

POLYPDB = Path('/kaggle/input/datasets/debeshjha1/polypdb/PolypDB/PolypDB/PolypDB_modality_wise')
YOLO_DATASET = Path('/kaggle/working/yolo_dataset')
SEED = 42
TRAIN_R = 0.70
VAL_R = 0.15
random.seed(SEED)


def mask_to_yolo(mask_path, w, h):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []
    _, bw = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        x, y, bw2, bh = cv2.boundingRect(c)
        if bw2 * bh < 100:
            continue
        boxes.append(((x + bw2 / 2) / w, (y + bh / 2) / h, bw2 / w, bh / h))
    return boxes


def copy_split(imgs, split, mod=None):
    sub = f'{split}/{mod}' if mod else split
    idir = YOLO_DATASET / 'images' / sub
    ldir = YOLO_DATASET / 'labels' / sub
    idir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)
    ok = 0
    for ip in imgs:
        img = cv2.imread(str(ip))
        if img is None:
            continue
        h, w = img.shape[:2]
        mp = ip.parent.parent / 'masks' / ip.name
        if not mp.exists():
            for ext in ['.png', '.jpg', '.bmp']:
                if mp.with_suffix(ext).exists():
                    mp = mp.with_suffix(ext)
                    break
        boxes = mask_to_yolo(mp, w, h) if mp.exists() else []
        if not boxes:
            continue
        shutil.copy(ip, idir / ip.name)
        with open(ldir / (ip.stem + '.txt'), 'w') as f:
            for cx, cy, bw, bh in boxes:
                f.write(f'0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n')
        ok += 1
    return ok


# Create dataset directory
YOLO_DATASET.mkdir(parents=True, exist_ok=True)

# WLI -> train / val / test/WLI
wli = sorted((POLYPDB / 'WLI' / 'images').glob('*'))
random.shuffle(wli)
n = len(wli)
nt = int(n * TRAIN_R)
nv = int(n * VAL_R)
print(f"WLI train:{copy_split(wli[:nt], 'train')} val:{copy_split(wli[nt:nt+nv], 'valid')} test:{copy_split(wli[nt+nv:], 'test', 'WLI')}")

# Other modalities -> test/{mod}
for mod in ['NBI', 'BLI', 'FICE', 'LCI']:
    imgs = sorted((POLYPDB / mod / 'images').glob('*'))
    print(f"{mod} test:{copy_split(imgs, 'test', mod)}")

# Write dataset.yaml
cfg = {'path': str(YOLO_DATASET), 'train': 'images/train',
       'val': 'images/valid', 'test': 'images/test', 'nc': 1, 'names': ['polyp']}
with open(YOLO_DATASET / 'dataset.yaml', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)

print('Dataset ready')
