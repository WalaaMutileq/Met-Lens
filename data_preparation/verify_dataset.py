"""Independent verification of the Met_Museum_Images dataset + final CSV report.

Checks every image on disk:
  - opens and fully decodes (not corrupted)
  - RGB, exactly 224x224
  - padded, not cropped (artwork touches two opposite edges at most; the rest is white padding)
  - no exact duplicates (identical file bytes), no visual duplicates (perceptual fingerprint)
  - no duplicate filenames / Object IDs across folders
  - each Object ID belongs to that department in MetObjects.txt
  - exactly 9 class folders and nothing else inside them
Writes final_dataset_report.csv.
"""
import os
import hashlib
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image, ImageChops

ROOT = "Met_Museum_Images"
LOG = os.path.join(ROOT, "download_log.csv")
REPORT = "final_dataset_report.csv"
TARGET = 1000
SIZE = 224
PAD = (255, 255, 255)
VISUAL_DUP_THRESHOLD = 12
DEPARTMENTS = [
    "European Sculpture and Decorative Arts", "Photographs", "Asian Art", "Greek and Roman Art",
    "Costume Institute", "Egyptian Art", "Islamic Art", "Arms and Armor", "Musical Instruments",
]
folder = lambda d: d.replace(" ", "_")


def fingerprint(img):
    bg = Image.new("RGB", img.size, PAD)
    bbox = ImageChops.difference(img, bg).convert("L").point(lambda v: 255 if v > 8 else 0).getbbox()
    content = img.crop(bbox) if bbox else img
    g = np.asarray(content.convert("L").resize((17, 16), Image.LANCZOS), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten(), content.width / content.height, bbox


# 1. Folder structure
subdirs = sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d)))
expected = sorted(folder(d) for d in DEPARTMENTS)
print(f"Class folders found: {len(subdirs)}  (expected 9)  match={subdirs == expected}")

meta = pd.read_csv("MetObjects.txt", usecols=["Object ID", "Department"], encoding="utf-8-sig", low_memory=False)
dept_of = dict(zip(meta["Object ID"], meta["Department"]))

rows, problems = [], []
all_md5, all_ids, sigs = {}, Counter(), []
for dept in DEPARTMENTS:
    d = os.path.join(ROOT, folder(dept))
    files = sorted(os.listdir(d))
    other = [f for f in files if not f.lower().endswith(".jpg")]
    for f in other:
        problems.append((dept, f, "non-image file in class folder"))
    stats = Counter()
    for f in (f for f in files if f.lower().endswith(".jpg")):
        path = os.path.join(d, f)
        oid = int(f[:-4])
        all_ids[oid] += 1
        if dept_of.get(oid) != dept:
            problems.append((dept, f, f"Object ID belongs to {dept_of.get(oid)}"))
        raw = open(path, "rb").read()
        md5 = hashlib.md5(raw).hexdigest()
        if md5 in all_md5:
            problems.append((dept, f, f"exact duplicate of {all_md5[md5]}"))
            stats["exact_dup"] += 1
        all_md5[md5] = f"{folder(dept)}/{f}"
        try:
            with Image.open(path) as im:
                im.load()
                ok = im.size == (SIZE, SIZE) and im.mode == "RGB"
                if not ok:
                    problems.append((dept, f, f"{im.size} {im.mode}"))
                    stats["invalid"] += 1
                bits, aspect, bbox = fingerprint(im)
        except Exception as e:
            problems.append((dept, f, f"corrupted: {e}"))
            stats["corrupted"] += 1
            continue
        # padding check: content may touch at most one pair of opposite edges
        if bbox:
            l, t, r, b = bbox
            touches_lr = l <= 1 and r >= SIZE - 1
            touches_tb = t <= 1 and b >= SIZE - 1
            stats["padded" if not (touches_lr and touches_tb) else "full_frame"] += 1
        sigs.append((bits, aspect, f"{folder(dept)}/{f}", dept))
        stats["valid"] += 1
    rows.append((dept, stats))

# Visual duplicates across the whole dataset (packed bits + popcount, chunked)
B = np.packbits(np.array([s[0] for s in sigs]), axis=1)
A = np.array([s[1] for s in sigs])
pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
visual_pairs = []
for i0 in range(0, len(B), 500):
    x = B[i0:i0 + 500]
    dist = pop[np.bitwise_xor(x[:, None, :], B[None, :, :])].sum(-1, dtype=np.int32)
    shape = np.abs(np.log(A[i0:i0 + 500, None] / A[None, :])) < 0.1
    for i, j in zip(*np.where((dist <= VISUAL_DUP_THRESHOLD) & shape)):
        if i0 + i < j:
            visual_pairs.append((sigs[i0 + i][2], sigs[j][2], int(dist[i, j])))
visual_dup_count = Counter()
for a, b, _ in visual_pairs:
    visual_dup_count[[s[3] for s in sigs if s[2] == b][0]] += 1
    problems.append(("", b, f"visual duplicate of {a}"))

dup_ids = [oid for oid, n in all_ids.items() if n > 1]
for oid in dup_ids:
    problems.append(("", f"{oid}.jpg", "same Object ID in more than one folder"))

# Final report
log = pd.read_csv(LOG, dtype=str).fillna("")
latest = log.drop_duplicates("Object ID", keep="last")
report = []
for dept, st in rows:
    sub = latest[latest["Department"] == dept]
    n = st["valid"]
    unique = n - visual_dup_count[dept] - st["exact_dup"]
    report.append({
        "Department": dept,
        "Target Images": TARGET,
        "Successfully Downloaded Images": n,
        "Unique Images": unique,
        "Failed Downloads": int((sub["status"] == "failed").sum()),
        "Missing Images": max(0, TARGET - unique),
        "Duplicates Skipped": int(sub["status"].isin(["duplicate", "visual_duplicate"]).sum()),
        "Corrupted or Invalid Images": st["corrupted"] + st["invalid"],
        "Padded Images": st["padded"],
        "Full-frame Images (square artwork)": st["full_frame"],
        "Reached Target": unique >= TARGET,
    })
report = pd.DataFrame(report)
total = {c: report[c].sum() for c in report.columns if report[c].dtype != object and c != "Reached Target"}
total.update({"Department": "TOTAL", "Reached Target": bool(report["Reached Target"].all())})
report = pd.concat([report, pd.DataFrame([total])], ignore_index=True)
report.to_csv(REPORT, index=False)

pd.set_option("display.width", 250)
print(report.to_string(index=False))
print(f"\nExact duplicate files: {sum(st['exact_dup'] for _, st in rows)}")
print(f"Visual duplicate pairs: {len(visual_pairs)}")
print(f"Object IDs in more than one folder: {len(dup_ids)}")
print(f"Problems found: {len(problems)}")
for p in problems[:20]:
    print("  ", p)
print(f"\nSaved {os.path.abspath(REPORT)}")
