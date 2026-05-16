"""
data/prepare_yolo_dataset.py

Converts CLEVR scene JSON annotations into YOLO label format for training YOLOv8.

CLEVR objects have pixel_coords [x, y, depth] and size category (small/large).
We use these to compute axis-aligned bounding boxes in YOLO format.

YOLO label format (per line): class_id  cx  cy  w  h   (all normalized 0..1)

Usage:
    python data/prepare_yolo_dataset.py
         --scenes   data/processed/scenes/CLEVR_subsampled_scenes.json
         --images   data/processed/images
         --split    data/processed/train_val_split.json
         --output   data/processed/yolo
"""

import os
import json
import shutil
import argparse
from pathlib import Path
from tqdm import tqdm

# CLEVR image dimensions
IMG_W = 480
IMG_H = 320

# Approximate bounding-box half-sizes in pixels.
# These were calibrated from the CLEVR rendering setup:
#   - camera at (7.5, -6.5, 5.0) looking at (0, 0, 0)
#   - objects are at z ≈ 0.35 (small) or 0.7 (large) above ground
# Depth compensation: pixel_coords[2] is 3-D depth (Blender camera space).
# Base pixel radius at reference depth 8.0 units:
SMALL_RADIUS_PX = 28   # pixels half-width at depth 8
LARGE_RADIUS_PX = 48
REFERENCE_DEPTH  = 8.0


def compute_bbox(obj, img_w=IMG_W, img_h=IMG_H):
    """
    Compute a normalised YOLO bounding box for a CLEVR object.

    Returns (cx, cy, w, h) all in [0, 1], or None if the object
    projects outside the image.
    """
    px, py, depth = obj["pixel_coords"]

    # Choose base radius
    base_r = SMALL_RADIUS_PX if obj["size"] == "small" else LARGE_RADIUS_PX

    # Scale by inverse depth (closer objects look bigger)
    depth = max(depth, 1.0)
    scale = REFERENCE_DEPTH / depth
    r = base_r * scale

    # Clip to image boundaries
    x1 = max(0, px - r)
    y1 = max(0, py - r)
    x2 = min(img_w, px + r)
    y2 = min(img_h, py + r)

    if x2 <= x1 or y2 <= y1:
        return None

    cx = ((x1 + x2) / 2.0) / img_w
    cy = ((y1 + y2) / 2.0) / img_h
    w  = (x2 - x1) / img_w
    h  = (y2 - y1) / img_h

    return (cx, cy, w, h)


def scene_to_yolo_labels(scene):
    """
    Convert one CLEVR scene dict to a list of YOLO label strings.
    Returns an empty list if there are no valid objects.
    """
    lines = []
    for obj in scene.get("objects", []):
        bbox = compute_bbox(obj)
        if bbox is None:
            continue
        cx, cy, w, h = bbox
        lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def prepare_yolo_dataset(
    scenes_path: str,
    images_dir: str,
    split_path: str,
    output_dir: str,
):
    """
    Build the YOLO-format dataset on disk.

    Output structure:
        output_dir/
            images/train/*.png
            images/val/*.png
            labels/train/*.txt
            labels/val/*.txt
    """
    # ── Load scenes ─────────────────────────────────────────────────────────
    print(f"Loading scenes from {scenes_path} ...")
    with open(scenes_path) as f:
        data = json.load(f)
    scenes = {s["image_filename"]: s for s in data["scenes"]}

    # ── Load split ───────────────────────────────────────────────────────────
    print(f"Loading split from {split_path} ...")
    with open(split_path) as f:
        split = json.load(f)

    splits = {
        "train": split.get("train", []),
        "val":   split.get("val",   []),
    }

    # ── Create output directories ────────────────────────────────────────────
    for partition in ("train", "val"):
        Path(output_dir, "images", partition).mkdir(parents=True, exist_ok=True)
        Path(output_dir, "labels", partition).mkdir(parents=True, exist_ok=True)

    # ── Convert ──────────────────────────────────────────────────────────────
    stats = {"train": 0, "val": 0, "skipped": 0}

    for partition, filenames in splits.items():
        print(f"\nProcessing {partition} split ({len(filenames)} images) ...")
        for fname in tqdm(filenames):
            src_img = os.path.join(images_dir, fname)
            if not os.path.exists(src_img):
                stats["skipped"] += 1
                continue

            if fname not in scenes:
                stats["skipped"] += 1
                continue

            scene = scenes[fname]
            labels = scene_to_yolo_labels(scene)

            stem = Path(fname).stem

            # Copy image
            dst_img = os.path.join(output_dir, "images", partition, fname)
            shutil.copy2(src_img, dst_img)

            # Write label file
            dst_lbl = os.path.join(output_dir, "labels", partition, f"{stem}.txt")
            with open(dst_lbl, "w") as f:
                f.write("\n".join(labels))

            stats[partition] += 1

    print(f"\n✓ Dataset prepared:")
    print(f"  Train: {stats['train']} images")
    print(f"  Val:   {stats['val']} images")
    print(f"  Skipped: {stats['skipped']} images")
    print(f"  Output: {os.path.abspath(output_dir)}")
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert CLEVR scenes → YOLO labels")
    parser.add_argument(
        "--scenes", default="data/processed/scenes/CLEVR_subsampled_scenes.json"
    )
    parser.add_argument("--images", default="data/processed/images")
    parser.add_argument("--split",  default="data/processed/train_val_split.json")
    parser.add_argument("--output", default="data/processed/yolo")
    args = parser.parse_args()

    prepare_yolo_dataset(args.scenes, args.images, args.split, args.output)
