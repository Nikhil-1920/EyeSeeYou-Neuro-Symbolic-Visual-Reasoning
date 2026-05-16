# neural_module/training/train.py
#
# Train a YOLOv8 model on the CLEVR dataset.
# Prerequisites:
#   1. Download CLEVR: see data/preprocessing/subsample_clevr.py
#   2. Prepare YOLO labels: python data/prepare_yolo_dataset.py
#   3. Then run this script:  python neural_module/training/train.py

import os
import sys
import shutil
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neural.config import Config
from neural.detector import create_model
from data.prepare_yolo_dataset import prepare_yolo_dataset


def train_model(config):
    """Train a YOLOv8 model on the prepared CLEVR dataset."""
    print(f"Using device: {config.DEVICE}")

    # ── Prepare YOLO-format dataset if not already done ──────────────────
    yolo_dir  = "data/processed/yolo"
    yaml_path = config.YAML_PATH  # data/clevr.yaml

    if not os.path.isdir(os.path.join(yolo_dir, "images", "train")):
        print("YOLO dataset not found — preparing it now...")
        prepare_yolo_dataset(
            scenes_path=config.TRAIN_SCENES,
            images_dir="data/processed/images",
            split_path=config.TRAIN_VAL_SPLIT,
            output_dir=yolo_dir,
        )
    else:
        print(f"YOLO dataset already exists at {yolo_dir}")

    # ── Create and train model ───────────────────────────────────────────
    model = create_model(config)

    print(f"\nStarting YOLOv8 training for {config.NUM_EPOCHS} epochs...")
    results = model.train_model(
        data_yaml=yaml_path,
        epochs=config.NUM_EPOCHS,
        batch_size=config.BATCH_SIZE,
        imgsz=config.IMAGE_SIZE,
    )

    # ── Copy best weights to a stable location ───────────────────────────
    best_model_path = os.path.join(
        config.MODEL_SAVE_DIR, "yolo_clevr", "weights", "best.pt"
    )
    if os.path.exists(best_model_path):
        dest_path = os.path.join(config.MODEL_SAVE_DIR, "best.pt")
        shutil.copy2(best_model_path, dest_path)
        print(f"\n✓ Training complete. Best model saved to: {dest_path}")
    else:
        print("\n✓ Training complete.")
        print(f"  Best model at: {config.MODEL_SAVE_DIR}/yolo_clevr/weights/best.pt")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train YOLOv8 on CLEVR dataset")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch",  type=int, default=None)
    parser.add_argument("--size",   type=int, default=None)
    args = parser.parse_args()

    config = Config()
    if args.epochs: config.NUM_EPOCHS  = args.epochs
    if args.batch:  config.BATCH_SIZE  = args.batch
    if args.size:   config.IMAGE_SIZE  = args.size

    train_model(config)
