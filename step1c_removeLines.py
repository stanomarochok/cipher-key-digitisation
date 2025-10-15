# step1c_remove_lines.py
# Same as before, but bridges gaps so long lines get removed reliably.
import cv2, numpy as np

class RemoveLinesStep:
    def __init__(self, hlen=60, vlen=60, tmax=9, tstep=2, bridge=9):
        self.hlen=int(hlen); self.vlen=int(vlen)
        self.tmax=int(tmax); self.tstep=max(1,int(tstep))
        self.bridge=int(bridge)   # gap size to fill under letters (px)

    def run(self, bin_img):
        ink = (bin_img==0).astype(np.uint8)  # 1=ink
        lines = np.zeros_like(ink)

        # --- bridge small breaks first ---
        if self.bridge > 0:
            bh = cv2.getStructuringElement(cv2.MORPH_RECT, (self.bridge, 1))
            bv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, self.bridge))
            ink_h = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, bh)
            ink_v = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, bv)
        else:
            ink_h = ink_v = ink

        # --- detect horizontal & vertical lines across several thicknesses ---
        for t in range(1, self.tmax+1, self.tstep):
            kh = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3,self.hlen), t))
            kv = cv2.getStructuringElement(cv2.MORPH_RECT, (t, max(3,self.vlen)))
            h = cv2.morphologyEx(ink_h, cv2.MORPH_OPEN, kh)
            v = cv2.morphologyEx(ink_v, cv2.MORPH_OPEN, kv)
            lines = cv2.bitwise_or(lines, cv2.bitwise_or(h, v))

        # small grow so fuzzy edges get erased too
        if self.tmax > 1:
            g = cv2.getStructuringElement(cv2.MORPH_RECT, (self.tstep, self.tstep))
            lines = cv2.dilate(lines, g, 1)

        # remove lines → paint white
        ink_nolines = cv2.bitwise_and(ink, cv2.bitwise_not(lines))
        return np.where(ink_nolines==1, 0, 255).astype(np.uint8)
