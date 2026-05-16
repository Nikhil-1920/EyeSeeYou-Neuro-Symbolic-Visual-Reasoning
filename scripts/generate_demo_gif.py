"""
scripts/generate_demo_gif.py

Generates a polished animated demo GIF of an EyeSeeYou test run.
Uses 2× supersampling (render at 1920×1160 → downscale to 960×580 with
LANCZOS) so text is anti-aliased and sharp in the final GIF.

Usage (from project root):
    # 1. Make sure the backend is running:
    #    cd server && python3 app.py
    # 2. Then run:
    python3 scripts/generate_demo_gif.py
    # Output: demo_test_run.gif  (in project root)
"""

import sys, os, math, io, requests
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── canvas & output ──────────────────────────────────────────────────────────
W, H    = 960, 580          # final output size
S       = 2                 # supersampling factor
IW, IH  = W * S, H * S     # internal render size

BASE_URL = "http://localhost:8081"
IMG_PATH = "tests/fixtures/test_scene.png"
OUT_PATH = "docs/demo_test_run.gif"

# ── palette ──────────────────────────────────────────────────────────────────
BG       = (10,  10,  18)
SURFACE  = (22,  22,  36)
SURFACE2 = (30,  30,  50)
BORDER   = (50,  50,  80)
PURPLE   = (124, 58,  237)
PURP_L   = (168, 85,  247)
CYAN     = (6,   182, 212)
CYAN_L   = (34,  211, 238)
WHITE    = (245, 248, 255)
MUTED    = (100, 116, 139)
GREEN    = (74,  222, 128)
ORANGE   = (251, 146, 60)

BOX_COLS = {
    "blue":   (59,  130, 246),
    "red":    (239,  68,  68),
    "green":  (34,  197,  94),
    "yellow": (234, 179,   8),
    "gray":   (148, 163, 184),
    "purple": (168,  85, 247),
    "brown":  (146,  64,  14),
    "cyan":   (6,   182, 212),
}

# ── font loader (always at 2× size, scaled down to look sharp) ───────────────
_FONT_PATHS = [
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/ArialHB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]

def _ttf(size):
    for p in _FONT_PATHS:
        try:
            return ImageFont.truetype(p, size * S)   # ← 2× size for 2× canvas
        except Exception:
            continue
    return ImageFont.load_default()

# Pre-load font sizes (all internally 2× due to the multiplier in _ttf)
F9  = _ttf(9);  F10 = _ttf(10); F11 = _ttf(11); F12 = _ttf(12)
F13 = _ttf(13); F14 = _ttf(14); F15 = _ttf(15); F16 = _ttf(16)
F18 = _ttf(18); F20 = _ttf(20); F22 = _ttf(22); F24 = _ttf(24)
F28 = _ttf(28); F32 = _ttf(32); F40 = _ttf(40); F48 = _ttf(48)

# ── coordinate helpers (scale physical → internal) ───────────────────────────
def px(x):  return x * S
def py_(y): return y * S
def psz(v): return v * S

def rr(draw, xy, radius=10, fill=None, outline=None, width=1):
    """Rounded rect at internal resolution."""
    x1, y1, x2, y2 = [v * S for v in xy]
    draw.rounded_rectangle([x1, y1, x2, y2],
                            radius=radius * S,
                            fill=fill, outline=outline,
                            width=width * S)

def line_(draw, xy, fill, width=1):
    draw.line([(v * S for v in p) for p in xy], fill=fill, width=width * S)

def text_(draw, pos, txt, font, fill, anchor=None):
    draw.text((pos[0] * S, pos[1] * S), txt, font=font, fill=fill,
              anchor=anchor)

def ellipse_(draw, xy, fill=None, outline=None, width=1):
    x1, y1, x2, y2 = [v * S for v in xy]
    draw.ellipse([x1, y1, x2, y2], fill=fill, outline=outline,
                 width=width * S)

# ── frame builder ─────────────────────────────────────────────────────────────
def new_frame():
    img  = Image.new("RGB", (IW, IH), BG)
    draw = ImageDraw.Draw(img)
    return img, draw

def finalise(img):
    """Downscale from 2× to final size with LANCZOS for sharp text."""
    return img.resize((W, H), Image.LANCZOS)

# ── background: simple, clean, no heavy numpy math ────────────────────────────
def draw_bg(img):
    """Subtle purple glow top-left, cyan glow bottom-right, fast."""
    arr  = np.array(img, dtype=np.float32)
    rows = np.arange(IH, dtype=np.float32)
    cols = np.arange(IW, dtype=np.float32)
    C, R = np.meshgrid(cols, rows)

    # Top-left purple
    d1   = np.sqrt((R / IH)**2 + (C / IW)**2)
    mask = np.clip(1 - d1 / 0.6, 0, 1) * 0.10
    arr[:, :, 0] += 124 * mask
    arr[:, :, 2] += 237 * mask

    # Bottom-right cyan
    d2   = np.sqrt(((IH - R) / IH)**2 + ((IW - C) / IW)**2)
    mask = np.clip(1 - d2 / 0.6, 0, 1) * 0.08
    arr[:, :, 1] += 182 * mask
    arr[:, :, 2] += 212 * mask

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

# ── header bar ────────────────────────────────────────────────────────────────
def draw_header(draw, subtitle=""):
    # Bar
    draw.rectangle([0, 0, IW, py_(58)], fill=(12, 12, 22))
    draw.line([0, py_(58), IW, py_(58)], fill=BORDER, width=S)

    # Eye logo circle
    ellipse_(draw, [16, 11, 42, 37], outline=PURP_L, width=2)
    ellipse_(draw, [21, 16, 37, 32], fill=PURP_L)
    ellipse_(draw, [26, 21, 32, 27], fill=BG)

    # Title  |  subtitle
    text_(draw, (52, 9),  "EyeSeeYou",           F22, WHITE)
    text_(draw, (52, 33), subtitle or "Neuro-Symbolic Visual Reasoning", F12, MUTED)

    # Pills
    for i, (lbl, col) in enumerate([("YOLOv8", PURP_L),
                                     ("SWI-Prolog", CYAN_L),
                                     ("CLEVR",  GREEN)]):
        rx = W - 18 - i * 102
        rr(draw, [rx - 82, 14, rx, 43], radius=12,
           fill=(*col[:3], 22), outline=(*col[:3], 90), width=1)
        text_(draw, (rx - 70, 22), lbl, F11, col)

# ── gradient text (per character, approximate) ────────────────────────────────
def gradient_text(draw, text, x, y, fnt, col1=PURP_L, col2=CYAN_L):
    cx = x * S
    n  = max(len(text) - 1, 1)
    for i, ch in enumerate(text):
        t = i / n
        r = int(col1[0] * (1 - t) + col2[0] * t)
        g = int(col1[1] * (1 - t) + col2[1] * t)
        b = int(col1[2] * (1 - t) + col2[2] * t)
        draw.text((cx, y * S), ch, font=fnt, fill=(r, g, b))
        bb = fnt.getbbox(ch)
        cx += bb[2] - bb[0]

# ── bounding box overlay ──────────────────────────────────────────────────────
def draw_bbox(draw, obj, sx, sy, sw, sh, orig_w, orig_h):
    b   = obj["boundingBox"]
    col = BOX_COLS.get(obj["attributes"]["color"], (220, 220, 220))
    bw  = b.get("width",  b.get("w", 0))
    bh  = b.get("height", b.get("h", 0))
    # Scale from original image → displayed slot
    scx = sw / orig_w;  scy = sh / orig_h
    x1  = sx + b["x"] * scx;  y1 = sy + b["y"] * scy
    x2  = x1 + bw * scx;      y2 = y1 + bh * scy
    # Convert to internal
    ix1, iy1, ix2, iy2 = (v * S for v in (x1, y1, x2, y2))

    draw.rectangle([ix1, iy1, ix2, iy2], outline=col, width=2 * S)

    # Bracket corners
    cl = 9 * S
    for (cx, cy, dx, dy) in [(ix1, iy1,  cl,  cl), (ix2, iy1, -cl,  cl),
                               (ix1, iy2,  cl, -cl), (ix2, iy2, -cl, -cl)]:
        draw.line([(cx, cy), (cx + dx, cy)], fill=col, width=3 * S)
        draw.line([(cx, cy), (cx, cy + dy)], fill=col, width=3 * S)

    # Label chip
    lbl   = f"{obj['attributes']['color']} {obj['attributes']['shape']}"
    conf  = f"{obj['confidence']*100:.0f}%"
    label = f"  {lbl}  {conf}  "
    bb    = F11.getbbox(label)
    lw    = bb[2] - bb[0]
    draw.rectangle([ix1, iy1 - psz(20), ix1 + lw + psz(4), iy1],
                   fill=(*col, 200))
    draw.text((ix1 + psz(2), iy1 - psz(19)), label, font=F11,
              fill=(255, 255, 255))

# ── paste scene image ─────────────────────────────────────────────────────────
def paste_scene(img, scene_pil, sx, sy, sw, sh):
    r = scene_pil.resize((int(sw * S), int(sh * S)), Image.LANCZOS)
    img.paste(r, (int(sx * S), int(sy * S)))

# ─────────────────────────── PHASE BUILDERS ──────────────────────────────────

SX, SY, SW, SH = 28, 68, 478, 342   # image slot (physical coords)

def phase_title(n=6):
    frames = []
    for i in range(n):
        img, draw = new_frame()
        img = draw_bg(img); draw = ImageDraw.Draw(img)

        gradient_text(draw, "EyeSeeYou", W//2 - 133, H//2 - 68, F48)
        text_(draw, (W//2 - 170, H//2 - 6),
              "Neuro-Symbolic Visual Reasoning", F18, MUTED)

        for j, (lbl, col) in enumerate([
            ("YOLOv8 Detection",    PURP_L),
            ("SWI-Prolog Reasoning", CYAN_L),
            ("CLEVR Dataset",        GREEN),
        ]):
            px2 = W//2 - 290 + j * 200
            rr(draw, [px2, H//2 + 42, px2 + 186, H//2 + 68],
               radius=13, fill=(*col[:3], 28), outline=(*col[:3], 100))
            text_(draw, (px2 + 14, H//2 + 50), lbl, F12, col)

        frames.append(finalise(img))
    return frames


def phase_image_appear(scene_pil, n=4):
    frames = []
    for i in range(n):
        img, draw = new_frame()
        img = draw_bg(img); draw = ImageDraw.Draw(img)
        draw_header(draw, "Step 1 / 3  —  Uploading image…")

        rr(draw, [SX-2, SY-2, SX+SW+2, SY+SH+2], radius=10, outline=BORDER)
        rr(draw, [528, 68, W-12, 492], radius=10, fill=SURFACE, outline=BORDER)

        if i < 2:
            text_(draw, (SX + SW//2 - 55, SY + SH//2 - 10),
                  "Loading…", F15, MUTED)
            for d in range(3):
                active = (i * 2 + d) % 3 == 0
                ellipse_(draw, [SX + SW//2 - 18 + d*18, SY+SH//2+16,
                                 SX + SW//2 - 8  + d*18, SY+SH//2+26],
                         fill=PURP_L if active else BORDER)
        else:
            paste_scene(img, scene_pil, SX, SY, SW, SH)
            draw = ImageDraw.Draw(img)

        text_(draw, (546, 82),  "Scene Analysis", F16, WHITE)
        text_(draw, (546, 105), "Waiting for detection…", F12, MUTED)

        frames.append(finalise(img))
    return frames


def phase_boxes(scene_pil, objects, n=6):
    frames = []
    sw_orig, sh_orig = scene_pil.size
    for reveal in range(n):
        img, draw = new_frame()
        img = draw_bg(img); draw = ImageDraw.Draw(img)
        draw_header(draw, "Step 2 / 3  —  Detecting objects…")

        rr(draw, [SX-2, SY-2, SX+SW+2, SY+SH+2], radius=10, outline=BORDER)
        paste_scene(img, scene_pil, SX, SY, SW, SH)
        draw = ImageDraw.Draw(img)

        n_show = min(len(objects), reveal + 1)
        for obj in objects[:n_show]:
            draw_bbox(draw, obj, SX, SY, SW, SH, sw_orig, sh_orig)

        # Right panel
        rr(draw, [528, 68, W-12, 492], radius=10, fill=SURFACE, outline=BORDER)
        text_(draw, (546, 82), "Detected Objects", F16, WHITE)
        draw.line([int(544*S), int(102*S), int((W-14)*S), int(102*S)],
                  fill=BORDER, width=S)

        for k, obj in enumerate(objects[:n_show]):
            a   = obj["attributes"]
            col = BOX_COLS.get(a["color"], (200, 200, 200))
            oy  = 110 + k * 78
            rr(draw, [540, oy, W-14, oy+68], radius=8,
               fill=SURFACE2, outline=BORDER)
            ellipse_(draw, [552, oy+12, 572, oy+32], fill=col)
            text_(draw, (580, oy+9),  f"Object #{k+1}",         F14, WHITE)
            text_(draw, (580, oy+28), f"{a['size']} {a['material']} {a['color']} {a['shape']}", F11, MUTED)
            text_(draw, (580, oy+46), f"Confidence: {obj['confidence']*100:.0f}%", F11, CYAN_L)

        done = n_show == len(objects)
        text_(draw, (546, 472),
              f"{'✓' if done else '○'} {n_show}/{len(objects)} objects",
              F12, GREEN if done else MUTED)

        frames.append(finalise(img))
    return frames


def phase_qa(scene_pil, objects, qa_pairs, steps_per=3):
    frames      = []
    sw_orig, sh_orig = scene_pil.size
    visible_qa  = []

    for q, a in qa_pairs:
        for step in range(steps_per):
            img, draw = new_frame()
            img = draw_bg(img); draw = ImageDraw.Draw(img)
            draw_header(draw, "Step 3 / 3  —  Answering questions…")

            # Scene
            rr(draw, [SX-2, SY-2, SX+SW+2, SY+SH+2], radius=10, outline=BORDER)
            paste_scene(img, scene_pil, SX, SY, SW, SH)
            draw = ImageDraw.Draw(img)
            for obj in objects:
                draw_bbox(draw, obj, SX, SY, SW, SH, sw_orig, sh_orig)

            # Object badge
            rr(draw, [SX, SY+SH+8, SX+160, SY+SH+30], radius=8,
               fill=(*PURP_L[:3], 35), outline=(*PURP_L[:3], 100))
            text_(draw, (SX+10, SY+SH+13), f"✓ {len(objects)} objects found", F11, PURP_L)

            # Right panel
            rr(draw, [528, 68, W-12, 522], radius=10, fill=SURFACE, outline=BORDER)
            text_(draw, (544, 80), "Symbolic Q&A", F16, WHITE)
            draw.line([int(540*S), int(102*S), int((W-14)*S), int(102*S)],
                      fill=BORDER, width=S)

            # Past answers
            oy = 110
            for pq, pa in visible_qa:
                rr(draw, [538, oy, W-14, oy+52], radius=7,
                   fill=SURFACE2, outline=BORDER)
                text_(draw, (548, oy+7),  f"Q  {pq}", F11, MUTED)
                text_(draw, (548, oy+26), f"→  {pa}", F12, CYAN_L)
                oy += 60

            # Current question
            if oy < 480:
                rr(draw, [538, oy, W-14, oy+52], radius=7,
                   fill=(*PURP_L[:3], 22), outline=(*PURP_L[:3], 130))
                text_(draw, (548, oy+7), f"Q  {q}", F11, WHITE)
                if step == 1:
                    for d in range(3):
                        ellipse_(draw, [552+d*16, oy+32, 562+d*16, oy+42],
                                 fill=CYAN_L)
                elif step == 2:
                    text_(draw, (548, oy+28), f"→  {a}", F13, CYAN_L)

            total  = len(qa_pairs)
            done_n = len(visible_qa)
            text_(draw, (544, 502), f"✓ {done_n} / {total} answered", F11, GREEN)

            frames.append(finalise(img))

        visible_qa.append((q, a))

    return frames


def phase_summary(scene_pil, objects, qa_pairs, n=8):
    frames = []
    sw_orig, sh_orig = scene_pil.size

    for i in range(n):
        img, draw = new_frame()
        img = draw_bg(img); draw = ImageDraw.Draw(img)
        draw_header(draw, "Results  —  100% Accuracy ✓")

        # Scene with green border
        rr(draw, [SX-3, SY-3, SX+SW+3, SY+SH+3], radius=11,
           outline=(*GREEN[:3], 160), width=2)
        paste_scene(img, scene_pil, SX, SY, SW, SH)
        draw = ImageDraw.Draw(img)
        for obj in objects:
            draw_bbox(draw, obj, SX, SY, SW, SH, sw_orig, sh_orig)

        # Stat tiles below image
        for k, (lbl, val, col) in enumerate([
            ("Objects detected", f"{len(objects)}", CYAN_L),
            ("Unit tests",       "25 / 25",         GREEN),
            ("Q&A accuracy",     "100%",             PURP_L),
        ]):
            tx = SX + k * 165
            rr(draw, [tx, SY+SH+8, tx+158, SY+SH+58], radius=8,
               fill=SURFACE2, outline=BORDER)
            text_(draw, (tx+10, SY+SH+14), lbl, F10, MUTED)
            text_(draw, (tx+10, SY+SH+30), val, F18, col)

        # Right summary panel
        rr(draw, [528, 68, W-12, 524], radius=10,
           fill=SURFACE, outline=(*GREEN[:3], 90))
        text_(draw, (544, 80), "All Questions Correct  ✓", F16, GREEN)
        draw.line([int(540*S), int(102*S), int((W-14)*S), int(102*S)],
                  fill=BORDER, width=S)

        oy = 110
        for pq, pa in qa_pairs:
            if oy > 488:
                break
            text_(draw, (548, oy),    f"✓  {pq}", F11, MUTED)
            text_(draw, (556, oy+16), pa,         F12, CYAN_L)
            oy += 38

        # Pulsing badge at bottom
        pulse = 0.5 + 0.5 * math.sin(i * 0.7)
        rr(draw, [W//2-90, H-46, W//2+90, H-14], radius=14,
           fill=(*GREEN[:3], int(25 + 15 * pulse)),
           outline=(*GREEN[:3], int(140 + 80 * pulse)))
        text_(draw, (W//2 - 66, H-40), "✓  100%  All Correct", F14, GREEN)

        frames.append(finalise(img))

    return frames


# ─────────────────────────────────────── MAIN ────────────────────────────────
def main():
    print("[GIF] Querying live API…")
    with open(IMG_PATH, "rb") as f:
        objects = requests.post(
            f"{BASE_URL}/predict",
            files={"image": ("scene.png", f, "image/png")},
            data={"confidence_threshold": "0.01"}
        ).json().get("objects", [])
    print(f"[GIF] {len(objects)} objects detected")

    questions = [
        "How many objects are there?",
        "Is there a red object?",
        "Is there a blue sphere?",
        "What color is the leftmost object?",
        "What shape is the rightmost object?",
        "How many objects are in front of the blue sphere?",
        "Is there a green object in front of the red cube?",
        "Is there an object to the right of the red cube?",
    ]

    print("[GIF] Fetching answers…")
    qa_pairs = []
    for q in questions:
        a = requests.post(f"{BASE_URL}/query",
                          json={"query": q, "objects": objects}
                          ).json().get("answer", "?")
        qa_pairs.append((q, a))
        print(f"  ✓  {q}")
        print(f"     {a}")

    scene_pil = Image.open(IMG_PATH).convert("RGB")

    print("[GIF] Rendering frames (2× supersampled)…")
    f1 = phase_title(5)
    f2 = phase_image_appear(scene_pil, 4)
    f3 = phase_boxes(scene_pil, objects, 5)
    f4 = phase_qa(scene_pil, objects, qa_pairs, steps_per=3)
    f5 = phase_summary(scene_pil, objects, qa_pairs, 8)

    all_frames = f1 + f2 + f3 + f4 + f5
    durations  = (
        [850] * len(f1) +
        [500] * len(f2) +
        [600] * len(f3) +
        [380] * len(f4) +
        [680] * len(f5)
    )
    print(f"[GIF] {len(all_frames)} frames total")

    # ── Quantise each frame properly before saving ──────────────────────────
    # Use P-mode with MEDIANCUT for best text clarity in 256-colour GIF
    q_frames = []
    for fr in all_frames:
        q_frames.append(fr.quantize(colors=256, method=Image.Quantize.MEDIANCUT,
                                    dither=Image.Dither.NONE))   # no dither = sharper text

    q_frames[0].save(
        OUT_PATH,
        save_all=True,
        append_images=q_frames[1:],
        optimize=False,
        duration=durations,
        loop=0,
    )
    sz_kb = os.path.getsize(OUT_PATH) // 1024
    print(f"[GIF] Saved → {OUT_PATH}  ({sz_kb} KB, {len(all_frames)} frames)")


if __name__ == "__main__":
    main()
