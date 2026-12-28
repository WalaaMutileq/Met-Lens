"""Remove excessive white padding / white background around artworks - without cropping the artwork.

Reads images from SOURCE_DIR (never modified) and writes model-ready 224x224 copies to OUTPUT_DIR,
plus a CSV report so the original and trimmed versions can be compared.

How it decides what is "background":
  1. A pixel is "near-white" if all channels >= WHITE_MIN and it is almost colourless.
  2. Only near-white regions that TOUCH THE IMAGE EDGE count as background (flood-fill from the border).
     White areas inside the artwork (white porcelain, lace, paper) are never touched unless they connect
     to the outer white area.
  3. The artwork box = smallest rectangle containing every non-background pixel, plus a safety margin.
     Everything inside the box is kept, so no artwork pixel can be cut off.
  4. White outside the artwork box is replaced by neutral PAD_COLOR on EVERY image (consistency).
  5. If the white border is "excessive" (artwork's long side uses less than TRIM_IF_BELOW of the canvas),
     the artwork is also enlarged to fill the canvas (proportions kept, at most MAX_UPSCALE times).

Usage:  python trim_white_borders.py [SOURCE_DIR] [OUTPUT_DIR]
"""
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

SOURCE_DIR = sys.argv[1] if len(sys.argv) > 1 else "Met_Museum_Images"
OUTPUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "Met_Museum_Images_Trimmed"
DEPARTMENTS = ["Costume_Institute", "Egyptian_Art", "Arms_and_Armor", "Greek_and_Roman_Art", "Asian_Art"]

SIZE = 224
WHITE_MIN = 235          # near-white threshold (0-255) for every channel
MAX_CHROMA = 12          # max (max channel - min channel) for a pixel to count as colourless
MARGIN = 0.03            # safety margin around the artwork box (fraction of box size, at least 2 px)
TRIM_IF_BELOW = 0.90     # trim only if the artwork's long side uses < 90% of the canvas
MAX_UPSCALE = 2.0        # never enlarge the artwork more than 2x (avoids blurry images)
PAD_COLOR = (124, 116, 104)   # neutral grey = ImageNet mean colour (becomes ~0 after normalisation)


def artwork_box(a):
    """Return (x0, y0, x1, y1) of everything that is not edge-connected near-white background."""
    near_white = (a >= WHITE_MIN).all(-1) & ((a.max(-1) - a.min(-1)) < MAX_CHROMA)
    labels, _ = ndimage.label(near_white)
    edge_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    background = np.isin(labels, edge_labels[edge_labels > 0])
    ys, xs = np.where(~background)
    if len(ys) == 0:
        return None, background.mean()
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), background.mean()


def process(path):
    img = Image.open(path).convert("RGB")
    a = np.asarray(img).astype(np.int16)
    h, w = a.shape[:2]
    box, white_before = artwork_box(a)
    info = {"white_before": round(float(white_before), 3)}
    if box is None:                                    # blank / all-white image: leave unchanged
        info.update(action="kept_no_artwork_found", scale=1.0)
        return img.resize((SIZE, SIZE)), info, None
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    m = max(2, int(round(MARGIN * max(bw, bh))))
    x0, y0, x1, y1 = max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)
    bw, bh = x1 - x0, y1 - y0
    info["artwork_long_side_fraction"] = round(max(bw / w, bh / h), 3)

    # Every image gets the same treatment (white outside the artwork box -> neutral padding), so that
    # "white border vs grey border" can never become a pattern. Only images whose white border is
    # excessive are also ENLARGED; the others keep their size.
    excessive = max(bw / w, bh / h) < TRIM_IF_BELOW
    crop = img.crop((x0, y0, x1, y1))
    fit = min(SIZE / bw, SIZE / bh)                            # scale that fills the canvas
    keep = SIZE / max(w, h)                                    # scale that keeps the original size
    scale = min(fit, MAX_UPSCALE * keep) if excessive else min(fit, keep)
    nw, nh = max(1, round(bw * scale)), max(1, round(bh * scale))
    crop = crop.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (SIZE, SIZE), PAD_COLOR)
    ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas.paste(crop, (ox, oy))
    info.update(action="trimmed_and_enlarged" if excessive else "border_replaced",
                scale=round(scale * max(w, h) / SIZE, 2))
    return canvas, info, (ox, oy, ox + nw, oy + nh)


def main():
    rows = []
    for dept in DEPARTMENTS:
        src = os.path.join(SOURCE_DIR, dept)
        dst = os.path.join(OUTPUT_DIR, dept)
        os.makedirs(dst, exist_ok=True)
        files = sorted(f for f in os.listdir(src) if f.lower().endswith(".jpg"))
        for i, f in enumerate(files):
            out, info, content = process(os.path.join(src, f))
            target = os.path.join(dst, f)
            out.save(target, "JPEG", quality=95)
            arr = np.asarray(out).astype(np.int16)
            pure_white = ((arr >= 250).all(-1)).mean()
            rows.append({"Department": dept, "Image_Name": f, **info,
                         "content_box": content, "pure_white_after": round(float(pure_white), 3)})
            if (i + 1) % 250 == 0:
                print(f"  {dept}: {i + 1}/{len(files)}", flush=True)
    report = pd.DataFrame(rows)
    report.to_csv(os.path.join(OUTPUT_DIR, "trim_report.csv"), index=False)
    summary = report.groupby("Department").agg(
        images=("Image_Name", "size"),
        enlarged=("action", lambda s: (s == "trimmed_and_enlarged").mean()),
        white_before=("white_before", "mean"),
        pure_white_after=("pure_white_after", "mean"),
        median_enlargement=("scale", "median"),
    ).round(3)
    print(summary.to_string())
    return report


if __name__ == "__main__":
    main()
