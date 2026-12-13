"""Turn the Codex line drawings (assets/img/gen/*.png, dark lines on white) into transparent icons:
assets/img/ico/<name>.png keeps the drawn colours, <name>_light.png is pink-white for dark slides.
Run: uv run --with pillow --with numpy python tools/icons.py"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
src, dst = ROOT / "assets/img/gen", ROOT / "assets/img/ico"
dst.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob("*.png")):
    rgb = np.asarray(Image.open(f).convert("RGB")).astype(np.float32)
    lum = rgb.mean(axis=2)
    alpha = np.clip((245 - lum) / 150, 0, 1)  # white paper -> transparent, ink -> opaque
    ys, xs = np.nonzero(alpha > 0.05)
    pad = 24
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, alpha.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, alpha.shape[1])
    side = max(y1 - y0, x1 - x0)  # square crop centred on the drawing
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    box = (cx - side // 2, cy - side // 2, cx - side // 2 + side, cy - side // 2 + side)
    # ink colour: darken the drawn pixels towards the deck's plum, keep magenta accents
    ink = np.where((rgb[..., 0] > 180) & (rgb[..., 1] < 120), 1, 0)[..., None]
    col = ink * np.array([224, 51, 111]) + (1 - ink) * np.array([112, 16, 52])
    out = np.dstack([col, alpha * 255]).astype(np.uint8)
    light = np.dstack([np.broadcast_to(np.array([255, 225, 236]), col.shape), alpha * 255]).astype(np.uint8)
    for arr, name in [(out, f.stem), (light, f.stem + "_light")]:
        im = Image.fromarray(arr, "RGBA")
        canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        canvas.paste(im.crop((max(box[0], 0), max(box[1], 0), min(box[2], im.width), min(box[3], im.height))),
                     (max(-box[0], 0), max(-box[1], 0)))
        canvas.resize((512, 512), Image.LANCZOS).save(dst / f"{name}.png")
    print(f.stem, "ok")
