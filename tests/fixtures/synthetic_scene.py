"""
tests/create_test_image.py

Creates a synthetic 480x320 test image with exactly 3 known objects:
  obj1 — small  RED    CUBE     (left side,   y≈100 high = behind)
  obj2 — large  BLUE   SPHERE   (right side,  y≈100 high = behind, same depth)
  obj3 — medium GREEN  CYLINDER (center, lower y≈220  = in front)

Ground-truth answers:
  "How many objects?" → 3
  "Is there a red object?" → True
  "What color is the leftmost object?" → red
  "What is to the left of the blue sphere?" → red cube (obj1)
  "in_front_of obj3" → True (it has the highest Y / lowest in image)
"""

from PIL import Image, ImageDraw
import os

def create_test_image(path="tests/test_scene.png"):
    img  = Image.new("RGB", (480, 320), color=(30, 30, 40))
    draw = ImageDraw.Draw(img)

    # ── Background gradient dots for visual interest ─────────────────────
    for x in range(0, 480, 40):
        for y in range(0, 320, 40):
            draw.ellipse([x-1, y-1, x+1, y+1], fill=(50, 50, 65))

    # ── obj1: red cube — left, y=60..160 (cy=110) ────────────────────────
    draw.rectangle([60, 60, 160, 160], fill=(200, 40, 40), outline=(255, 80, 80), width=2)
    # Small highlight (makes it look like rubber/plastic)
    draw.ellipse([75, 72, 95, 88], fill=(255, 120, 120))

    # ── obj2: blue sphere — right, y=60..180 (cy=120) ─────────────────────
    draw.ellipse([300, 60, 420, 180], fill=(40, 80, 200), outline=(80, 140, 255), width=2)
    # Metallic specular highlight
    draw.ellipse([318, 75, 345, 100], fill=(180, 200, 255))

    # ── obj3: green cylinder — center, y=180..290 (cy=235 — closest/front) ─
    draw.rectangle([190, 180, 290, 290], fill=(30, 160, 60), outline=(60, 210, 90), width=2)
    # Cylinder top ellipse
    draw.ellipse([190, 172, 290, 196], fill=(50, 190, 80), outline=(60, 210, 90), width=2)
    # Cylinder highlight
    draw.rectangle([200, 185, 215, 270], fill=(70, 200, 90))

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    img.save(path)
    print(f"Test image saved to: {path}")
    print("Ground truth:")
    print("  obj1 — small  red   cube     (left,  y_center≈110)")
    print("  obj2 — large  blue  sphere   (right, y_center≈120)")
    print("  obj3 — medium green cylinder (center, y_center≈235  ← in front)")
    return path


if __name__ == "__main__":
    create_test_image()
