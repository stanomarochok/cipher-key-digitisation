# step2b_remove_small_masks.py
# Keep only masks whose bbox is at least (min_w x min_h); others → whitened.
import cv2
import numpy as np

class RemoveSmallMasksStep:
    def __init__(self, min_w=20, min_h=10):
        self.min_w = int(min_w)
        self.min_h = int(min_h)

    def run(self, bin_img, mask_255):
        """
        bin_img : uint8 {0,255} (0=black ink, 255=white)
        mask_255: uint8 {0,255} mask from Step 2 (merged/grown objects)
        Returns: bin_img_clean, mask_255_clean
        """
        m = (mask_255 > 0).astype(np.uint8)  # 1 where masked
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)

        # Build keep LUT: keep only components large enough in BOTH width & height
        keep = np.zeros(n, np.uint8)
        if n > 1:
            w = stats[:, 2]; h = stats[:, 3]
            large = (w >= self.min_w) & (h >= self.min_h)
            keep[large] = 1
            keep[0] = 0  # background never kept

        # Pixels of small masks → white in bin_img
        small_mask = (keep[labels] == 0) & (labels > 0)
        bin_clean = bin_img.copy()
        bin_clean[small_mask] = 255

        # Cleaned mask: remove those small components
        mask_clean = (keep[labels] * 255).astype(np.uint8)
        return bin_clean, mask_clean
