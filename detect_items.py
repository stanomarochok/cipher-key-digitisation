#!/usr/bin/env python3
# simple_contours.py
# Usage:
#   python simple_contours.py --image page.jpg
# Optional:
#   python simple_contours.py --image page.jpg --invert 1   # if your result is empty

import argparse, os
import cv2
import numpy as np
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--maxw", type=int, default=1600, help="display/processing max width")
ap.add_argument("--invert", type=int, default=0, help="invert threshold (0/1)")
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

# Adaptive threshold (robust on uneven pages)
bw = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV if args.invert==0 else cv2.THRESH_BINARY,
    35, 12
)

# Light close to connect tiny gaps
bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT,(3,3)), 1)

# Find ALL contours (hierarchy)
cnts, _ = cv2.findContours(bw, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

# Draw them
vis = img.copy()
cv2.drawContours(vis, cnts, -1, (0,255,0), 2)

# Save + show
out_path = os.path.splitext(args.image)[0] + "_contours.png"
cv2.imwrite(out_path, vis)
plt.figure(figsize=(12,8))
plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.title(f"Contours: {len(cnts)} (saved: {os.path.basename(out_path)})")
plt.show()
