# neural_module/inference.py
import os
import sys
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
import torchvision

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neural.detector import create_model
from neural.config import Config


# ─────────────────────────────────────────────────────────────────────────────
# HSV colour ranges calibrated for CLEVR's synthetic lighting.
# CLEVR uses 8 colours: gray, red, blue, green, brown, purple, cyan, yellow.
# ─────────────────────────────────────────────────────────────────────────────
COLOR_RANGES = {
    "red":    ([0,   120, 70],  [10,  255, 255]),
    "gray":   ([0,   0,   40],  [180, 25,  220]),
    "blue":   ([100, 80,  50],  [130, 255, 255]),
    "green":  ([36,  40,  40],  [86,  255, 255]),
    "brown":  ([10,  60,  20],  [22,  200, 200]),
    "purple": ([130, 40,  40],  [160, 255, 255]),
    "cyan":   ([85,  80,  80],  [100, 255, 255]),   # ← was missing
    "yellow": ([22,  100, 100], [36,  255, 255]),
}


def load_trained_model(model_path):
    """Load a trained YOLO model from disk."""
    config = Config()
    config.MODEL_PATH = model_path
    print(f"Loading model from {model_path}...")
    model = create_model(config)
    return model, config


def prepare_image(image_path, config):
    """Load and return both PIL image and numpy array."""
    print(f"Loading image from {image_path}...")
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    image_np = np.array(image)
    return image_path, image, image_np, (width, height)


# ─────────────────────────────────────────────────────────────────────────────
def detect_object_attributes(image_np, boxes):
    """
    Detect color, shape, material, and size for each bounding box.

    Args:
        image_np: HxWx3 uint8 RGB array
        boxes:    Nx4 float array of [x1, y1, x2, y2] boxes

    Returns:
        colors, shapes, materials, sizes — all lists of strings, length N
    """
    colors, shapes, materials, sizes = [], [], [], []
    hsv_image = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)

    for box in boxes:
        x1, y1, x2, y2 = box.astype(int)
        x1 = max(0, x1);  y1 = max(0, y1)
        x2 = min(image_np.shape[1], x2);  y2 = min(image_np.shape[0], y2)

        if x1 >= x2 or y1 >= y2:
            colors.append("gray"); shapes.append("cube")
            materials.append("rubber"); sizes.append("small")
            continue

        obj_region  = image_np[y1:y2, x1:x2]
        hsv_region  = hsv_image[y1:y2, x1:x2]

        # ── Size ──────────────────────────────────────────────────────────
        area = (x2 - x1) * (y2 - y1)
        sizes.append("large" if area > 8000 else "small")

        # ── Color (dominant HSV mask) ──────────────────────────────────────
        scores = {}
        for name, (lo, hi) in COLOR_RANGES.items():
            mask = cv2.inRange(hsv_region, np.array(lo), np.array(hi))
            scores[name] = float(np.sum(mask)) / (255.0 * mask.size + 1e-9)
        colors.append(max(scores, key=scores.get))

        # ── Shape (contour analysis) ───────────────────────────────────────
        gray   = cv2.cvtColor(obj_region, cv2.COLOR_RGB2GRAY)
        _, bm  = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if cnts:
            lc  = max(cnts, key=cv2.contourArea)
            ca  = cv2.contourArea(lc)
            per = cv2.arcLength(lc, True)
            circ = 4 * np.pi * ca / (per * per + 1e-9)
            apx  = cv2.approxPolyDP(lc, 0.04 * per, True)
            _, _, w, h = cv2.boundingRect(lc)
            ar = float(w) / (h + 1e-9)

            if circ > 0.88:                          # round → sphere
                shapes.append("sphere")
            elif len(apx) >= 4 and 0.75 <= ar <= 1.35:  # boxy → cube
                shapes.append("cube")
            elif 0.4 <= ar <= 2.5 and circ > 0.65:  # elongated round → cylinder
                shapes.append("cylinder")
            else:
                shapes.append("cube")                # default
        else:
            shapes.append("cube")

        # ── Material (brightness variance as reflectivity proxy) ──────────
        gray2 = cv2.cvtColor(obj_region, cv2.COLOR_RGB2GRAY).astype(float)
        mean  = gray2.mean() + 1e-9
        refl  = gray2.std() / mean
        materials.append("metal" if refl > 0.22 or gray2.std() > 45 else "rubber")

    return colors, shapes, materials, sizes


# ─────────────────────────────────────────────────────────────────────────────
def detect_objects(model, image_path, image_np, conf_threshold=0.01, iou_threshold=0.5):
    """
    Run object detection + attribute recognition.

    Returns a detections dict with keys:
        boxes, scores, classes, colors, shapes, materials, sizes
    """
    config = Config()

    # ── Run YOLO ──────────────────────────────────────────────────────────
    try:
        results = model(image_path, conf=conf_threshold, iou=0.3,
                        max_det=15, verbose=False)
    except Exception:
        try:
            results = model.predict(image_path, conf=conf_threshold,
                                    iou=0.3, max_det=15, verbose=False)
        except Exception:
            results = model(image_path)

    # ── Parse results ─────────────────────────────────────────────────────
    detections = {
        "boxes":   torch.tensor([]),
        "scores":  torch.tensor([]),
        "classes": torch.tensor([]),
    }

    try:
        if hasattr(results[0], "boxes"):
            detections["boxes"]   = results[0].boxes.xyxy
            detections["scores"]  = results[0].boxes.conf
            detections["classes"] = results[0].boxes.cls
        else:
            detections["boxes"]   = results[0].pred[0][:, :4]
            detections["scores"]  = results[0].pred[0][:,  4]
            detections["classes"] = results[0].pred[0][:,  5]
    except Exception as e:
        print(f"Warning: could not parse model results ({e}). Using empty detections.")

    # ── Confidence filter + NMS ───────────────────────────────────────────
    boxes   = detections["boxes"]
    scores  = detections["scores"]
    classes = detections["classes"]

    if boxes.numel() > 0:
        keep    = scores >= conf_threshold
        boxes   = boxes[keep]
        scores  = scores[keep]
        classes = classes[keep]

        if boxes.numel() > 0:
            nms_idx = torchvision.ops.nms(boxes.float(), scores, iou_threshold)
            boxes   = boxes[nms_idx]
            scores  = scores[nms_idx]
            classes = classes[nms_idx]

    detections["boxes"]   = boxes
    detections["scores"]  = scores
    detections["classes"] = classes

    # ── Attribute extraction ──────────────────────────────────────────────
    if boxes.shape[0] > 0:
        boxes_np = boxes.cpu().numpy()
        clrs, shps, mats, szs = detect_object_attributes(image_np, boxes_np)

        detections["colors"] = torch.tensor(
            [config.COLORS.index(c) if c in config.COLORS else 0 for c in clrs]
        )
        detections["shapes"] = torch.tensor(
            [config.SHAPES.index(s) if s in config.SHAPES else 0 for s in shps]
        )
        detections["materials"] = torch.tensor(
            [config.MATERIALS.index(m) if m in config.MATERIALS else 0 for m in mats]
        )
        detections["sizes"] = torch.tensor(
            [config.SIZES.index(s) if s in config.SIZES else 0 for s in szs]
        )

    return detections


# ─────────────────────────────────────────────────────────────────────────────
def visualize_detections(image, detections, config, threshold=0.01, save_path=None):
    """Visualize detections with coloured bounding boxes and attribute labels."""
    plt.figure(figsize=(12, 8))
    plt.imshow(image)

    boxes  = detections["boxes"].cpu().numpy()
    scores = detections["scores"].cpu().numpy()

    def _attr_list(key, vocab):
        if key in detections:
            return [vocab[t.item()] if t.item() < len(vocab) else "?" for t in detections[key]]
        return ["?"] * len(boxes)

    clrs  = _attr_list("colors",    config.COLORS)
    shps  = _attr_list("shapes",    config.SHAPES)
    mats  = _attr_list("materials", config.MATERIALS)
    szs   = _attr_list("sizes",     config.SIZES)

    BOX_COLOR_MAP = {
        "red": "red", "yellow": "yellow", "green": "limegreen",
        "blue": "dodgerblue", "purple": "darkorchid", "brown": "saddlebrown",
        "gray": "silver", "cyan": "cyan", "?": "white",
    }

    valid = np.where(scores >= threshold)[0]
    print(f"Visualising {len(valid)} objects (threshold={threshold})")

    for i in valid:
        x1, y1, x2, y2 = boxes[i]
        ec    = BOX_COLOR_MAP.get(clrs[i], "white")
        label = f"#{i+1}: {szs[i]} {mats[i]} {clrs[i]} {shps[i]}"

        rect = patches.Rectangle(
            (x1, y1), x2-x1, y2-y1,
            linewidth=2, edgecolor=ec, facecolor="none",
        )
        plt.gca().add_patch(rect)
        plt.text(x1, y1 - 6, label, color="white", fontsize=9, fontweight="bold",
                 bbox=dict(facecolor=ec, alpha=0.75, boxstyle="round,pad=0.2"))
        plt.text((x1+x2)/2, (y1+y2)/2, str(i+1), color="white", fontsize=13,
                 fontweight="bold", ha="center", va="center",
                 bbox=dict(facecolor="black", alpha=0.5, boxstyle="round,pad=0.2"))

    plt.axis("off"); plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved to {save_path}")

    plt.show()
    return valid, boxes[valid], scores[valid]


# ─────────────────────────────────────────────────────────────────────────────
def analyze_spatial_relationships(boxes, image_size, threshold=15):
    """Return dict of spatial relationship pairs between detected objects."""
    rels = {"left_of": [], "right_of": [], "in_front_of": [], "behind": []}
    centers      = [((b[0]+b[2])/2, (b[1]+b[3])/2) for b in boxes]
    bottom_pts   = [((b[0]+b[2])/2,  b[3])           for b in boxes]

    for i in range(len(boxes)):
        for j in range(len(boxes)):
            if i == j: continue
            cx1, cy1 = centers[i];  cx2, cy2 = centers[j]
            by1 = bottom_pts[i][1]; by2 = bottom_pts[j][1]

            if cx1 + threshold < cx2:  rels["left_of"].append((i, j))
            if cx1 > cx2 + threshold:  rels["right_of"].append((i, j))
            # Higher bottom-y = lower in image = closer to camera = in front
            if by1 > by2 + threshold:  rels["in_front_of"].append((i, j))
            if by1 + threshold < by2:  rels["behind"].append((i, j))

    return rels


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CLEVR object detection")
    parser.add_argument("--model",     default="yolov8n.pt")
    parser.add_argument("--image",     required=True)
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--output",    default="results/detection.png")
    args = parser.parse_args()

    model, config = load_trained_model(args.model)
    img_path, orig_img, img_np, img_size = prepare_image(args.image, config)
    detections = detect_objects(model, img_path, img_np, args.threshold)
    visualize_detections(orig_img, detections, config,
                         threshold=args.threshold, save_path=args.output)

    valid_idx, valid_boxes, valid_scores = visualize_detections(
        orig_img, detections, config, threshold=args.threshold, save_path=args.output
    )
    rels = analyze_spatial_relationships(valid_boxes, img_size)
    print("\nSPATIAL RELATIONSHIPS:")
    for rel_type, pairs in rels.items():
        print(f"\n{rel_type.upper()}:")
        for a, b in pairs:
            print(f"  Object #{a+1} is {rel_type} Object #{b+1}")