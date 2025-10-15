# step1_preprocess.py
# Can be imported OR run directly.
import argparse
import cv2
import matplotlib.pyplot as plt

class PreprocessStep:
    def __init__(self, sigma=15, k=2):
        self.sigma = float(sigma)
        self.k = int(k)

    def run(self, img_bgr):
        L    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[:,:,0]
        bg   = cv2.GaussianBlur(L, (0,0), self.sigma)
        norm = cv2.divide(L, bg, scale=255)
        _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        inv  = 255 - bw
        kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(1,self.k), max(1,self.k)))
        inv  = cv2.morphologyEx(inv, cv2.MORPH_OPEN, kern)
        return 255 - inv

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--sigma", type=float, default=15)
    ap.add_argument("--k", type=int, default=2)
    a = ap.parse_args()

    img = cv2.imread(a.inp)
    assert img is not None, f"Cannot read {a.inp}"

    out = PreprocessStep(a.sigma, a.k).run(img)
    plt.imshow(out, cmap="gray"); plt.axis("off"); plt.title("Step1: Preprocess")
    plt.show()
