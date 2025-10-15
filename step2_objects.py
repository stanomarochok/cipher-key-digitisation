# step2_objects.py
# Pads masks along X only, then overlays red masks over the binarized image.
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt

class ObjectsStep:
    def __init__(self, pad_x=10):
        self.pad_x = int(pad_x)

    def run(self, bin_img):
        """
        bin_img: uint8 0/255, text black (0), background white (255)
        Returns:
          merged_mask_255 (uint8 0/255), labels (int32), stats (Nx5)
        """
        ink = (bin_img == 0).astype(np.uint8)  # 1 where black (ink)

        # --- HORIZONTAL-ONLY padding ---
        kx = 2 * self.pad_x + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1))  # height=1 → no vertical growth
        grown = cv2.dilate(ink, kernel)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
        merged_mask_255 = (grown * 255).astype(np.uint8)
        return merged_mask_255, labels, stats

    def overlay(self, bin_img, mask_255, alpha=0.35, color=(255, 0, 0)):
        base_rgb = cv2.cvtColor(bin_img, cv2.COLOR_GRAY2RGB)
        overlay = base_rgb.copy()
        m = mask_255 > 0
        overlay[m] = (overlay[m] * (1 - alpha) + np.array(color, dtype=np.uint8) * alpha).astype(np.uint8)
        return overlay

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--pad_x", type=int, default=10, help="horizontal padding (px)")
    ap.add_argument("--alpha", type=float, default=0.35)
    a = ap.parse_args()

    bin_img = cv2.imread(a.inp, cv2.IMREAD_GRAYSCALE)
    assert bin_img is not None, f"Cannot read {a.inp}"

    step = ObjectsStep(pad_x=a.pad_x)
    mask, _, _ = step.run(bin_img)
    vis = step.overlay(bin_img, mask, alpha=a.alpha)

    plt.figure(figsize=(16, 12))
    plt.imshow(vis); plt.axis("off")
    plt.title(f"Step 2: Red masks with horizontal padding (pad_x={a.pad_x}, alpha={a.alpha})")
    plt.show()
