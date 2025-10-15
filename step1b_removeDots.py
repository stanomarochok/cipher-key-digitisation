# step1b_remove_dots.py  (fixed: background not turned to ink)
import argparse, cv2, numpy as np, matplotlib.pyplot as plt

class RemoveDotsStep:
    def __init__(self, min_area=20, wmax=6, hmax=6):
        self.min_area=int(min_area); self.wmax=int(wmax); self.hmax=int(hmax)

    def run(self, bin_img):
        # bin_img: uint8 {0,255}; 0 = ink, 255 = background
        ink = (bin_img == 0).astype(np.uint8)  # 1 = ink

        # cheap pre-open to break 1px specks
        ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT,(2,2)))

        n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        if n <= 1:
            return bin_img

        # stats: [x,y,w,h,area]
        w = stats[:,2]; h = stats[:,3]; a = stats[:,4]

        keep = np.zeros(n, dtype=np.uint8)
        # keep only non-background components that are big enough
        good = (a >= self.min_area) & (w >= 1) & (h >= 1) & (w <= 10**9)  # base rule
        # and also pass the tiny-size gate (if small bbox, must be big enough)
        tiny = (w <= self.wmax) & (h <= self.hmax)
        good = good & (~tiny | (a >= self.min_area))
        keep[1:] = good[1:]                     # NEVER keep background (index 0)

        # rebuild clean ink mask: background -> 0, kept components -> 1
        ink_clean = (keep[labels] == 1).astype(np.uint8)

        # back to 0/255 image (0 = ink, 255 = white)
        out = np.where(ink_clean == 1, 0, 255).astype(np.uint8)
        return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--min_area", type=int, default=20)
    ap.add_argument("--wmax", type=int, default=20)
    ap.add_argument("--hmax", type=int, default=20)
    a = ap.parse_args()

    img = cv2.imread(a.bin, cv2.IMREAD_GRAYSCALE); assert img is not None, a.bin
    out = RemoveDotsStep(a.min_area, a.wmax, a.hmax).run(img)
    plt.figure(figsize=(14,10)); plt.imshow(out, cmap="gray"); plt.axis("off")
    plt.title(f"Removed tiny dots (area≥{a.min_area}, w≤{a.wmax}, h≤{a.hmax})")
    plt.show()
