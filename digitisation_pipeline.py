# pipeline.py
# Usage: python pipeline.py --in /path/to/image.jpg --sigma 15 --k 2 --pad 10 --alpha 0.35
import argparse
import cv2
import matplotlib.pyplot as plt
from step1_preprocess import PreprocessStep
from step1b_removeDots import RemoveDotsStep
from step1c_removeLines import RemoveLinesStep
from step2_objects import ObjectsStep
from step2b_removeSmallMasks import RemoveSmallMasksStep

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--sigma", type=float, default=15)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--pad_x", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.35)
    # Step 1c
    ap.add_argument("--hlen",   type=int,   default=120)  # min horizontal length
    ap.add_argument("--vlen",   type=int,   default=80)   # min vertical length
    ap.add_argument("--tmax",   type=int,   default=9)    # max thickness scanned
    ap.add_argument("--tstep",  type=int,   default=2)    # step over thicknesses
    ap.add_argument("--bridge", type=int,   default=11)   # fill gaps under letters
    a = ap.parse_args()

    img = cv2.imread(a.inp);  assert img is not None, f"Cannot read {a.inp}"

    # Step 1: binarize + denoise
    bin_img = PreprocessStep(a.sigma, a.k).run(img)
    
    # Step 1b – remove tiny dots
    # bin_img = RemoveDotsStep(min_area=12).run(bin_img)  # tweak 8–20 as needed
    
    # Step 1c – remove lines
    # also erase components wider than 300 px and ≤12 px tall
    bin_img = RemoveLinesStep(hlen=a.hlen, vlen=a.vlen, tmax=a.tmax, tstep=a.tstep, bridge=a.bridge).run(bin_img)

    # Step 2: masks + red overlay (Step 1 image remains unchanged)
    mask_255, labels, stats = ObjectsStep(pad_x=a.pad_x).run(bin_img)
    
    # Step 2b: remove small masks (whiten under them)
    bin_img, mask_255 = RemoveSmallMasksStep(min_w=30, min_h=20).run(bin_img, mask_255)

    # (Optional) visualize red overlay of the remaining masks
    vis = ObjectsStep(pad_x=a.pad_x).overlay(bin_img, mask_255, alpha=a.alpha)

    plt.figure(figsize=(16, 12))  # BIG window
    plt.imshow(vis); plt.axis("off")
    plt.title(f"Pipeline: red masks over binarized image (pad_x={a.pad_x})")
    plt.show()

if __name__ == "__main__":
    main()
