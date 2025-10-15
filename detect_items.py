#!/usr/bin/env python3
# simple_contours_cleanmerge.py
# Usage:
#   python simple_contours_cleanmerge.py --image page.jpg
# Handy knobs:
#   --min_area 40        # remove dots smaller than this (px)
#   --merge_x 9 --merge_y 3  # how strongly to merge neighbours (px)

import argparse, os
import cv2
import numpy as np
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--maxw", type=int, default=1600, help="display/processing max width")
ap.add_argument("--invert", type=int, default=0, help="invert threshold (0/1)")
# line removal (from previous answer)
ap.add_argument("--rm_lines", type=int, default=1, help="remove horizontal/vertical lines (0/1)")
ap.add_argument("--hlen", type=int, default=45, help="min horizontal line length (px)")
ap.add_argument("--vlen", type=int, default=25, help="min vertical line length (px)")
ap.add_argument("--thick", type=int, default=3, help="line mask dilation (px)")
# NEW: de-speckle + merge controls
ap.add_argument("--min_area", type=int, default=40, help="remove connected components smaller than this area (px)")
ap.add_argument("--merge_x", type=int, default=9, help="horizontal merge radius (px)")
ap.add_argument("--merge_y", type=int, default=3, help="vertical merge radius (px)")
args = ap.parse_args()

img = cv2.imread(args.image)
if img is None:
    raise SystemExit(f"Can't read image: {args.image}")

# resize for speed/view
h, w = img.shape[:2]
if w > args.maxw:
    img = cv2.resize(img, (args.maxw, int(h*args.maxw/w)), interpolation=cv2.INTER_AREA)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (5,5), 0)

# Threshold (robust on uneven pages)
bw = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV if args.invert==0 else cv2.THRESH_BINARY,
    35, 12
)
bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT,(3,3)), 1)

# --- Line removal (unchanged) ---
bw_nolines = bw.copy()
if args.rm_lines:
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(1,args.hlen), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(1,args.vlen)))
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk, iterations=1)
    vert  = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk, iterations=1)
    lines = cv2.bitwise_or(horiz, vert)
    if args.thick > 0:
        dil = cv2.getStructuringElement(cv2.MORPH_RECT, (args.thick, args.thick))
        lines = cv2.dilate(lines, dil, iterations=1)
    bw_nolines = cv2.bitwise_and(bw, cv2.bitwise_not(lines))
else:
    lines = np.zeros_like(bw)

# --- NEW: remove small dots by connected-components area ---
num, labels, stats, _ = cv2.connectedComponentsWithStats(bw_nolines, connectivity=8)
# stats: [label, x, y, w, h, area]; keep area >= min_area
keep = np.zeros(num, dtype=np.uint8)
for i in range(1, num):  # 0 is background
    if stats[i, cv2.CC_STAT_AREA] >= args.min_area:
        keep[i] = 1
clean = keep[labels]
clean = (clean * 255).astype(np.uint8)

# --- NEW: merge close neighbours (anisotropic dilation) ---
if args.merge_x > 0 or args.merge_y > 0:
    k = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(1,args.merge_x), max(1,args.merge_y))
    )
    merged = cv2.dilate(clean, k, iterations=1)
    # optional light erode to tighten blobs back slightly (comment out if you prefer larger)
    merged = cv2.erode(merged, cv2.getStructuringElement(cv2.MORPH_RECT,(2,2)), 1)
else:
    merged = clean

# Contours on merged mask
cnts, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Draw them
vis = img.copy()
cv2.drawContours(vis, cnts, -1, (0,255,0), 2)

# Save intermediates for quick inspection
base = os.path.splitext(args.image)[0]
cv2.imwrite(base + "_bw.png", bw)
cv2.imwrite(base + "_bw_nolines.png", bw_nolines)
cv2.imwrite(base + "_clean.png", clean)
cv2.imwrite(base + "_merged.png", merged)
if args.rm_lines:
    cv2.imwrite(base + "_lines.png", lines)

out_path = base + "_contours_cleanmerge.png"
cv2.imwrite(out_path, vis)
plt.figure(figsize=(12,8))
plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.title(f"Contours: {len(cnts)}  • saved: {os.path.basename(out_path)}")
plt.show()
