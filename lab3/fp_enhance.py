"""
COME6111 Biometrics - Lab 2: Fingerprint Preprocessing
=====================================================
Enhancement pipeline for fingerprint images (FVC2002 DB1_B, 500 dpi optical sensor):

  1. Normalisation      - fixed mean / variance (Hong, Wan & Jain 1998)
  2. Segmentation       - block variance mask to separate the print from background (ROI)
  3. Histogram equalisation (CLAHE) - contrast enhancement
  4. Orientation field  - gradient-based least-squares ridge orientation
  5. Gabor filtering    - orientation-adaptive bank of 16 Gabor kernels (ridge enhancement)
  6. Binarisation       - adaptive Gaussian thresholding
  7. Noise removal      - morphological opening / closing + small-object removal
  8. Thinning           - skeletonisation to 1-pixel-wide ridges

Usage:   python lab2_fingerprint_preprocessing.py --data <folder with .tif> --out results
Requires: opencv-python, numpy, scikit-image, matplotlib
"""
import argparse, glob, os, csv
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize, remove_small_objects


# ----------------------------------------------------------------------------------
# 1. Normalisation
# ----------------------------------------------------------------------------------
def normalize(img, m0=100.0, v0=100.0):
    """Hong et al. normalisation: give the image a desired mean m0 and variance v0."""
    img = img.astype(np.float64)
    m, v = img.mean(), img.var()
    dev = np.sqrt(v0 * (img - m) ** 2 / (v + 1e-9))
    out = np.where(img > m, m0 + dev, m0 - dev)
    return np.clip(out, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------------
# 2. Segmentation (region of interest)
# ----------------------------------------------------------------------------------
def segment(img, block=16, thresh_ratio=0.25):
    """Blocks with low grey-level variance are background. Returns a boolean ROI mask."""
    h, w = img.shape
    f = img.astype(np.float64)
    var = np.zeros_like(f)
    global_std = f.std()
    for y in range(0, h, block):
        for x in range(0, w, block):
            var[y:y + block, x:x + block] = f[y:y + block, x:x + block].std()
    mask = var > thresh_ratio * global_std
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (block * 2 + 1, block * 2 + 1))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask.astype(bool)


# ----------------------------------------------------------------------------------
# 3. Contrast enhancement
# ----------------------------------------------------------------------------------
def equalize(img, use_clahe=True):
    if use_clahe:
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return cv2.equalizeHist(img)


# ----------------------------------------------------------------------------------
# 4. Orientation field
# ----------------------------------------------------------------------------------
def orientation_field(img, sigma_grad=1.0, sigma_block=7.0):
    """Least-squares ridge orientation (radians, 0..pi) at every pixel."""
    f = img.astype(np.float64)
    gx = cv2.Sobel(f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_64F, 0, 1, ksize=3)
    gxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma_block)
    gyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma_block)
    gxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma_block)
    # gradient direction, then rotate 90 deg to get ridge direction
    theta = 0.5 * np.arctan2(2 * gxy, gxx - gyy) + np.pi / 2
    coherence = np.sqrt((gxx - gyy) ** 2 + 4 * gxy ** 2) / (gxx + gyy + 1e-9)
    return np.mod(theta, np.pi), coherence


# ----------------------------------------------------------------------------------
# 5. Orientation-adaptive Gabor filtering
# ----------------------------------------------------------------------------------
def gabor_enhance(img, theta_field, mask, n_orient=16, ksize=31, sigma=4.0, lambd=9.0, gamma=0.5):
    """Filter with a bank of Gabor kernels and keep, at each pixel, the response of the
    kernel whose orientation matches the local ridge orientation."""
    f = img.astype(np.float64) / 255.0
    f = f - f.mean()
    angles = np.arange(n_orient) * np.pi / n_orient
    responses = []
    for a in angles:
        # OpenCV's theta is the direction of the wave normal, i.e. perpendicular to ridges
        k = cv2.getGaborKernel((ksize, ksize), sigma, a + np.pi / 2, lambd, gamma, 0, ktype=cv2.CV_64F)
        k -= k.mean()
        responses.append(cv2.filter2D(f, cv2.CV_64F, k))
    responses = np.stack(responses, 0)
    idx = np.round(theta_field / (np.pi / n_orient)).astype(int) % n_orient
    out = np.take_along_axis(responses, idx[None], 0)[0]
    out[~mask] = 0
    out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)
    # ridges are dark in the input; Gabor gives positive response on bright valleys -> invert
    return (255 - out).astype(np.uint8), angles


# ----------------------------------------------------------------------------------
# 6-8. Binarisation, noise removal, thinning
# ----------------------------------------------------------------------------------
def binarize(img, mask, block=11, C=2):
    """Adaptive Gaussian threshold. Output: ridges = 255 (foreground), valleys = 0."""
    b = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, C)
    b[~mask] = 0
    return b


def clean(binary, min_size=30):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    b = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)    # remove spikes / isolated dots
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, k)        # fill small holes in ridges
    b = remove_small_objects(b > 0, max_size=min_size - 1)
    return (b * 255).astype(np.uint8)


def thin(binary):
    return skeletonize(binary > 0)


# ----------------------------------------------------------------------------------
# Quality measures used to evaluate "ridge clarity improvement"
# ----------------------------------------------------------------------------------
def crossing_number_counts(skel, mask):
    """Count ridge endings (CN=1) and bifurcations (CN=3) inside the eroded ROI."""
    s = skel.astype(np.uint8)
    p = np.pad(s, 1)
    nb = [p[0:-2, 1:-1], p[0:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, 0:-2], p[1:-1, 0:-2], p[0:-2, 0:-2]]
    cn = sum(np.abs(nb[i].astype(int) - nb[(i + 1) % 8].astype(int)) for i in range(8)) // 2
    inner = cv2.erode(mask.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
    ends = int(((cn == 1) & (s == 1) & inner).sum())
    bifs = int(((cn == 3) & (s == 1) & inner).sum())
    return ends, bifs


def ridge_valley_clarity(img, mask, theta, block=32):
    """Mean block-wise Michelson contrast of the grey profile taken across the ridges.
    Higher = clearer separation between ridges and valleys."""
    h, w = img.shape
    vals = []
    for y in range(0, h - block, block):
        for x in range(0, w - block, block):
            if mask[y:y + block, x:x + block].mean() < 0.9:
                continue
            blk = img[y:y + block, x:x + block].astype(np.float64)
            lo, hi = np.percentile(blk, 10), np.percentile(blk, 90)
            vals.append((hi - lo) / (hi + lo + 1e-9))
    return float(np.mean(vals)) if vals else 0.0


def process(path):
    raw = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    norm = normalize(raw)
    mask = segment(norm)
    eq = equalize(norm)
    theta, coh = orientation_field(eq)
    gab, _ = gabor_enhance(eq, theta, mask)
    # binarise raw (baseline) and enhanced, so we can compare
    bin_raw = binarize(raw, mask)
    bin_enh = binarize(gab, mask, block=15, C=0)
    clean_enh = clean(bin_enh)
    skel_raw = thin(bin_raw)
    skel_enh = thin(clean_enh)
    return dict(raw=raw, norm=norm, mask=mask, eq=eq, theta=theta, coh=coh, gabor=gab,
                bin_raw=bin_raw, bin_enh=bin_enh, clean=clean_enh, skel_raw=skel_raw, skel_enh=skel_enh)


def plot_pipeline(r, name, out):
    fig, ax = plt.subplots(2, 4, figsize=(16, 8.5))
    items = [("1. Raw", r["raw"]), ("2. Normalised", r["norm"]), ("3. Segmentation mask", r["mask"]),
             ("4. Histogram equalised (CLAHE)", r["eq"]), ("5. Gabor enhanced", r["gabor"]),
             ("6. Adaptive binarisation", 255 - r["bin_enh"]), ("7. Morphological clean-up", 255 - r["clean"]),
             ("8. Skeleton (thinned)", ~r["skel_enh"])]
    for a, (t, im) in zip(ax.ravel(), items):
        a.imshow(im, cmap="gray"); a.set_title(t, fontsize=11); a.axis("off")
    fig.suptitle(f"Fingerprint preprocessing pipeline - {name}", fontsize=13)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def plot_before_after(r, name, out):
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.6))
    for a, (t, im) in zip(ax, [("Raw image", r["raw"]), ("Enhanced (Gabor)", r["gabor"]),
                               ("Skeleton from RAW binarisation", ~r["skel_raw"]),
                               ("Skeleton after enhancement", ~r["skel_enh"])]):
        a.imshow(im, cmap="gray"); a.set_title(t, fontsize=11); a.axis("off")
    fig.suptitle(f"Before / after - {name}", fontsize=13)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def plot_orientation(r, name, out, step=14):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(r["eq"], cmap="gray")
    h, w = r["eq"].shape
    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            if not r["mask"][y, x]:
                continue
            t = r["theta"][y, x]; dx, dy = 6 * np.cos(t), 6 * np.sin(t)
            ax.plot([x - dx, x + dx], [y - dy, y + dy], "r-", lw=1)
    ax.set_title(f"Orientation field - {name}"); ax.axis("off")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def plot_gabor_bank(out):
    fig, ax = plt.subplots(2, 8, figsize=(14, 3.8))
    for i, a in enumerate(ax.ravel()):
        k = cv2.getGaborKernel((31, 31), 4.0, i * np.pi / 16 + np.pi / 2, 9.0, 0.5, 0)
        a.imshow(k, cmap="gray"); a.set_title(f"{i * 180 / 16:.0f}°", fontsize=9); a.axis("off")
    fig.suptitle("Gabor filter bank (16 orientations, λ = 9 px, σ = 4, γ = 0.5)")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.data, "*.tif")) + glob.glob(os.path.join(args.data, "*.png")))
    print(f"{len(files)} images found")
    rows = []
    plot_gabor_bank(os.path.join(args.out, "gabor_bank.png"))
    for i, f in enumerate(files):
        name = os.path.splitext(os.path.basename(f))[0]
        r = process(f)
        cv2.imwrite(os.path.join(args.out, f"{name}_enhanced.png"), r["gabor"])
        cv2.imwrite(os.path.join(args.out, f"{name}_skeleton.png"), (~r["skel_enh"]).astype(np.uint8) * 255)
        if i < 4 or name in ("101_1", "105_3"):
            plot_pipeline(r, name, os.path.join(args.out, f"{name}_pipeline.png"))
            plot_before_after(r, name, os.path.join(args.out, f"{name}_before_after.png"))
            plot_orientation(r, name, os.path.join(args.out, f"{name}_orientation.png"))
        e0, b0 = crossing_number_counts(r["skel_raw"], r["mask"])
        e1, b1 = crossing_number_counts(r["skel_enh"], r["mask"])
        c0 = ridge_valley_clarity(r["raw"], r["mask"], r["theta"])
        c1 = ridge_valley_clarity(r["gabor"], r["mask"], r["theta"])
        rows.append(dict(image=name, clarity_raw=round(c0, 3), clarity_enh=round(c1, 3),
                         minutiae_raw=e0 + b0, minutiae_enh=e1 + b1,
                         endings_raw=e0, endings_enh=e1, bif_raw=b0, bif_enh=b1,
                         mean_coherence=round(float(r["coh"][r["mask"]].mean()), 3)))
    with open(os.path.join(args.out, "quality_metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    import statistics as st
    print("mean clarity raw  %.3f -> enhanced %.3f" % (st.mean(r["clarity_raw"] for r in rows), st.mean(r["clarity_enh"] for r in rows)))
    print("mean candidate minutiae raw %.1f -> enhanced %.1f" % (st.mean(r["minutiae_raw"] for r in rows), st.mean(r["minutiae_enh"] for r in rows)))


if __name__ == "__main__":
    main()
