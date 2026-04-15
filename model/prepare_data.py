"""
prepare_data.py
---------------
Reads CarDD COCO-format JSON annotations and organises images into
per-class folders for Keras ImageDataGenerator.

Dominant class assignment: when an image has multiple damage annotations,
the most frequently annotated class for that image wins.

Usage:
    python prepare_data.py

Output structure:
    ~/cardd_data/
        train/  crack/ dent/ glass_shatter/ lamp_broken/ scratch/ tire_flat/
        val/    crack/ dent/ glass_shatter/ lamp_broken/ scratch/ tire_flat/
"""

import os
import json
import shutil
from collections import Counter

# ── Configuration ──────────────────────────────────────────────────────────
COCO_DIR = "/mnt/c/development/sourcecode/CarDD-USTC.github.io/code/CarDD_detection/data/CarDD"
OUT_DIR  = "/home/joeltadeu/cardd_data"

CLASSES = ["dent", "scratch", "crack", "glass_shatter", "lamp_broken", "tire_flat"]
CAT_MAP = {
    1: "dent",
    2: "scratch",
    3: "crack",
    4: "glass_shatter",
    5: "lamp_broken",
    6: "tire_flat"
}

# ── Organise images ────────────────────────────────────────────────────────
print("\n=== Organising images by dominant class ===")

for split in ["train", "val"]:
    ann_file = f"{COCO_DIR}/annotations/instances_{split}2017.json"
    img_dir  = f"{COCO_DIR}/{split}2017"

    with open(ann_file) as f:
        coco = json.load(f)

    # Map image_id -> file_name
    id2file = {img["id"]: img["file_name"] for img in coco["images"]}

    # Collect all annotations per image, then pick dominant class
    id2cats = {}
    for ann in coco["annotations"]:
        iid = ann["image_id"]
        cat = CAT_MAP[ann["category_id"]]
        id2cats.setdefault(iid, []).append(cat)

    id2cat = {iid: Counter(cats).most_common(1)[0][0]
              for iid, cats in id2cats.items()}

    # Copy images into class folders
    for iid, cat in id2cat.items():
        src = f"{img_dir}/{id2file[iid]}"
        dst_dir = f"{OUT_DIR}/{split}/{cat}"
        os.makedirs(dst_dir, exist_ok=True)
        dst = f"{dst_dir}/{id2file[iid]}"
        if not os.path.exists(dst) and os.path.exists(src):
            shutil.copy2(src, dst)

# ── Print distribution ────────────────────────────────────────────────────
print("\nClass distribution:")
for split in ["train", "val"]:
    print(f"  {split}:")
    for cls in CLASSES:
        d = f"{OUT_DIR}/{split}/{cls}"
        n = len(os.listdir(d)) if os.path.exists(d) else 0
        print(f"    {cls:15s}: {n} images")

print(f"\nDone. Data organised in: {OUT_DIR}")
