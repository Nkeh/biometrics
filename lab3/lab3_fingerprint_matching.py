"""
COME6111 Biometrics - Lab 3: Fingerprint Matching Implementation
================================================================
Minutiae-based fingerprint verification on FVC2002 DB1_B and performance analysis
(FAR, FRR, EER, ROC/DET).

Pipeline
  Part 1  Setup & loading        - images enhanced with the Lab 2 pipeline (fp_enhance.py)
  Part 2  Feature extraction     - skeleton -> crossing number -> minutiae (x, y, theta, type)
                                   + false-minutiae removal (border, short spurs, breaks)
  Part 3  Matching               - Variant A: naive point matching (no alignment, slide code)
                                   Variant B: aligned matching. Candidate reference pairs are chosen
                                   with a rotation-invariant local descriptor, each candidate gives a
                                   rotation + translation, and the transform with most paired minutiae wins.
                                   score = matched / max(n1, n2)
  Part 4  Performance analysis   - genuine (same finger) vs impostor (different finger) scores,
                                   FAR / FRR vs threshold, ROC (sklearn), EER, DET curve,
                                   comparison of distance thresholds 10 / 15 / 20 px.

Usage: python lab3_fingerprint_matching.py --data <folder of FVC .tif> --out results
"""
import argparse, glob, os, itertools, csv, time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from fp_enhance import normalize, segment, equalize, orientation_field, gabor_enhance, binarize, clean, thin


# ==================================================================================
# Part 2 - Minutiae extraction
# ==================================================================================
def crossing_number(skel):
    s = skel.astype(np.uint8)
    p = np.pad(s, 1)
    nb = [p[0:-2, 1:-1], p[0:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, 0:-2], p[1:-1, 0:-2], p[0:-2, 0:-2]]
    cn = sum(np.abs(nb[i].astype(int) - nb[(i + 1) % 8].astype(int)) for i in range(8)) // 2
    return cn * s


def extract_minutiae(path, border=20, min_dist=5):
    """Returns an (N, 4) array [x, y, theta, type] with type 1 = ending, 3 = bifurcation,
    plus the intermediate images for visualisation."""
    raw = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    norm = normalize(raw)
    mask = segment(norm)
    eq = equalize(norm)
    theta, _ = orientation_field(eq)
    gab, _ = gabor_enhance(eq, theta, mask)
    skel = thin(clean(binarize(gab, mask, block=15, C=0)))
    cn = crossing_number(skel)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((2 * border + 1, 2 * border + 1), np.uint8)).astype(bool)
    ys, xs = np.nonzero(((cn == 1) | (cn == 3)) & inner)
    pts = np.array([[x, y, theta[y, x], cn[y, x]] for x, y in zip(xs, ys)], dtype=np.float64)
    if len(pts) == 0:
        return pts, dict(raw=raw, skel=skel, mask=mask)
    # False-minutiae removal: two minutiae closer than min_dist px are typically a spur
    # (ending + bifurcation) or a broken ridge (two endings) -> drop both.
    dmat = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
    np.fill_diagonal(dmat, np.inf)
    keep = dmat.min(1) >= min_dist
    return pts[keep], dict(raw=raw, skel=skel, mask=mask)


# ==================================================================================
# Part 3 - Matching
# ==================================================================================
def angle_diff(a, b):
    """Difference of two ridge orientations defined modulo pi, in [0, pi/2]."""
    d = np.abs(a - b) % np.pi
    return np.minimum(d, np.pi - d)


def pair_count(m1, m2, d_thr, a_thr):
    """Greedy one-to-one pairing of minutiae within distance and angle tolerance."""
    if len(m1) == 0 or len(m2) == 0:
        return 0, []
    d = np.hypot(m1[:, None, 0] - m2[None, :, 0], m1[:, None, 1] - m2[None, :, 1])
    ok = (d < d_thr) & (angle_diff(m1[:, None, 2], m2[None, :, 2]) < a_thr)
    d = np.where(ok, d, np.inf)
    pairs, used1, used2 = [], set(), set()
    for idx in np.argsort(d, axis=None):
        i, j = np.unravel_index(idx, d.shape)
        if not np.isfinite(d[i, j]):
            break
        if i in used1 or j in used2:
            continue
        used1.add(i); used2.add(j); pairs.append((i, j))
    return len(pairs), pairs


def match_naive(m1, m2, d_thr=15, a_thr=np.deg2rad(20)):
    """Variant A (lab slide): no alignment, just count close points."""
    n, pairs = pair_count(m1, m2, d_thr, a_thr)
    return n / max(len(m1), len(m2), 1), pairs, None


def local_descriptor(m, k=4):
    """Rotation/translation-invariant descriptor: sorted distances to the k nearest minutiae
    and the relative ridge angle to each of them."""
    d = np.hypot(m[:, None, 0] - m[None, :, 0], m[:, None, 1] - m[None, :, 1])
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, 1)[:, :k]
    dist = np.take_along_axis(d, nn, 1)
    ang = angle_diff(m[:, None, 2], m[nn, 2])
    return np.concatenate([dist / 20.0, ang], 1)


def transform(m, dtheta, tx, ty, cx, cy):
    """Rotate by dtheta about (cx, cy) then translate by (tx, ty)."""
    c, s = np.cos(dtheta), np.sin(dtheta)
    x, y = m[:, 0] - cx, m[:, 1] - cy
    out = m.copy()
    out[:, 0] = c * x - s * y + cx + tx
    out[:, 1] = s * x + c * y + cy + ty
    out[:, 2] = np.mod(m[:, 2] + dtheta, np.pi)
    return out


def match_aligned(m1, m2, d_thr=15, a_thr=np.deg2rad(20), n_cand=150):
    """Variant B: alignment by reference-minutia pairs (Lesson 3, slide 7) with
    candidate pairs pre-selected by local-structure similarity."""
    if len(m1) < 5 or len(m2) < 5:
        return 0.0, [], None
    D1, D2 = local_descriptor(m1), local_descriptor(m2)
    cost = np.abs(D1[:, None, :] - D2[None, :, :]).sum(-1)
    cost += 0.5 * (m1[:, None, 3] != m2[None, :, 3])          # prefer same minutia type
    cand = np.argsort(cost, axis=None)[:n_cand]
    best = (0, [], None)
    for idx in cand:
        i, j = np.unravel_index(idx, cost.shape)
        for flip in (0.0, np.pi):                               # orientation is only known mod pi
            dth = (m1[i, 2] - m2[j, 2]) + flip
            if abs(np.arctan2(np.sin(dth), np.cos(dth))) > np.deg2rad(60):
                continue                                        # FVC rotations are small
            m2t = transform(m2, dth, m1[i, 0] - m2[j, 0], m1[i, 1] - m2[j, 1], m2[j, 0], m2[j, 1])
            n, pairs = pair_count(m1, m2t, d_thr, a_thr)
            if n > best[0]:
                best = (n, pairs, (dth, m1[i, 0] - m2[j, 0], m1[i, 1] - m2[j, 1], m2[j, 0], m2[j, 1]))
    return best[0] / max(len(m1), len(m2)), best[1], best[2]


# ==================================================================================
# Part 4 - Performance analysis
# ==================================================================================
def far_frr(gen, imp, thresholds):
    gen, imp = np.asarray(gen), np.asarray(imp)
    far = np.array([(imp >= t).mean() for t in thresholds])
    frr = np.array([(gen < t).mean() for t in thresholds])
    return far, frr


def eer_from_scores(gen, imp):
    labels = np.r_[np.ones(len(gen)), np.zeros(len(imp))]
    scores = np.r_[gen, imp]
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fpr - fnr))
    return (fpr[i] + fnr[i]) / 2, thr[i], fpr, tpr, auc(fpr, tpr)


def op_point(gen, imp, target_far):
    """Smallest threshold with FAR <= target -> FRR at that operating point."""
    imp = np.sort(imp)
    t = imp[int(np.ceil((1 - target_far) * len(imp))) - 1] + 1e-9 if target_far > 0 else imp[-1] + 1e-9
    return float((np.asarray(gen) < t).mean()), t


def draw_match(info1, info2, m1, m2, pairs, T, out, title):
    h1, w1 = info1["raw"].shape; h2, w2 = info2["raw"].shape
    canvas = np.full((max(h1, h2), w1 + w2 + 20), 255, np.uint8)
    canvas[:h1, :w1] = info1["raw"]; canvas[:h2, w1 + 20:w1 + 20 + w2] = info2["raw"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(canvas, cmap="gray")
    for m, off in ((m1, 0), (m2, w1 + 20)):
        e = m[m[:, 3] == 1]; b = m[m[:, 3] == 3]
        ax.scatter(e[:, 0] + off, e[:, 1], s=14, facecolors="none", edgecolors="tab:red", lw=1, label="ending" if off == 0 else None)
        ax.scatter(b[:, 0] + off, b[:, 1], s=14, marker="s", facecolors="none", edgecolors="tab:blue", lw=1, label="bifurcation" if off == 0 else None)
    for i, j in pairs:
        ax.plot([m1[i, 0], m2[j, 0] + w1 + 20], [m1[i, 1], m2[j, 1]], "-", color="lime", lw=0.8)
    ax.set_title(title); ax.axis("off"); ax.legend(loc="lower center", ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ---- Part 1 & 2: load images and extract minutiae ----------------------------
    files = sorted(glob.glob(os.path.join(args.data, "*.tif")))
    t0 = time.time()
    feats, infos, ids = {}, {}, {}
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        feats[name], infos[name] = extract_minutiae(f)
        ids[name] = name.split("_")[0]
    counts = [len(v) for v in feats.values()]
    print(f"Extracted minutiae from {len(files)} images in {time.time() - t0:.1f}s; "
          f"mean {np.mean(counts):.1f} (min {min(counts)}, max {max(counts)})")
    np.save(os.path.join(args.out, "minutiae.npy"), feats, allow_pickle=True)

    # minutiae overlay figure
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
    n0 = sorted(feats)[0]
    ax[0].imshow(infos[n0]["raw"], cmap="gray"); ax[0].set_title("Raw " + n0)
    ax[1].imshow(~infos[n0]["skel"], cmap="gray"); ax[1].set_title("Skeleton (Lab 2 pipeline)")
    ax[2].imshow(infos[n0]["raw"], cmap="gray")
    m = feats[n0]
    for x, y, t, ty in m:
        c = "tab:red" if ty == 1 else "tab:blue"
        ax[2].plot([x, x + 10 * np.cos(t)], [y, y + 10 * np.sin(t)], color=c, lw=1.2)
        ax[2].scatter([x], [y], s=16, facecolors="none", edgecolors=c, marker="o" if ty == 1 else "s")
    ax[2].set_title(f"{len(m)} minutiae (red = ending, blue = bifurcation)")
    for a in ax: a.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "minutiae_extraction.png"), dpi=110); plt.close(fig)

    # ---- Part 3: genuine / impostor comparisons --------------------------------------
    names = sorted(feats)
    genuine = [(a, b) for a, b in itertools.combinations(names, 2) if ids[a] == ids[b]]      # 10 x C(8,2) = 280
    impostor = [(a, b) for a, b in itertools.combinations(names, 2) if ids[a] != ids[b]]     # 2800
    print(f"{len(genuine)} genuine and {len(impostor)} impostor comparisons")

    variants = {"A_naive_d15": (match_naive, 15)}
    for d in (10, 15, 20):
        variants[f"B_aligned_d{d}"] = (match_aligned, d)
    results = {}
    for vname, (fn, d) in variants.items():
        t0 = time.time()
        g = np.array([fn(feats[a], feats[b], d_thr=d)[0] for a, b in genuine])
        i = np.array([fn(feats[a], feats[b], d_thr=d)[0] for a, b in impostor])
        eer, thr, fpr, tpr, roc_auc = eer_from_scores(g, i)
        frr_1, _ = op_point(g, i, 0.01)
        frr_01, _ = op_point(g, i, 0.001)
        frr_0, _ = op_point(g, i, 0.0)
        results[vname] = dict(gen=g, imp=i, eer=eer, thr=thr, fpr=fpr, tpr=tpr, auc=roc_auc,
                              frr_far1=frr_1, frr_far01=frr_01, frr_far0=frr_0)
        print(f"{vname:15s} EER={eer * 100:5.2f}%  thr={thr:.3f}  AUC={roc_auc:.4f}  "
              f"FRR@FAR1%={frr_1 * 100:5.2f}%  FRR@FAR0.1%={frr_01 * 100:5.2f}%  FRR@FAR0={frr_0 * 100:5.2f}%  "
              f"genuine mean={g.mean():.3f}  impostor mean={i.mean():.3f}  ({time.time() - t0:.1f}s)")

    # ---- Part 4: tables and plots ----------------------------------------------------
    with open(os.path.join(args.out, "performance_table.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "EER_%", "EER_threshold", "AUC", "FRR_at_FAR_1%", "FRR_at_FAR_0.1%", "FRR_at_FAR_0",
                    "genuine_mean", "impostor_mean"])
        for k, r in results.items():
            w.writerow([k, round(r["eer"] * 100, 2), round(r["thr"], 3), round(r["auc"], 4), round(r["frr_far1"] * 100, 2),
                        round(r["frr_far01"] * 100, 2), round(r["frr_far0"] * 100, 2),
                        round(r["gen"].mean(), 3), round(r["imp"].mean(), 3)])

    best = "B_aligned_d15"
    r = results[best]
    ts = np.linspace(0, 1, 201)
    far, frr = far_frr(r["gen"], r["imp"], ts)
    with open(os.path.join(args.out, "far_frr_by_threshold.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["threshold", "FAR_%", "FRR_%"])
        for t, a, b in zip(ts[::5], far[::5], frr[::5]):
            w.writerow([round(t, 3), round(a * 100, 2), round(b * 100, 2)])

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    bins = np.linspace(0, 1, 41)
    ax[0].hist(r["imp"], bins, alpha=.6, density=True, label="Impostor", color="tab:red")
    ax[0].hist(r["gen"], bins, alpha=.6, density=True, label="Genuine", color="tab:green")
    ax[0].axvline(r["thr"], ls="--", c="k", label=f"EER threshold {r['thr']:.2f}")
    ax[0].set_xlabel("Similarity score"); ax[0].set_ylabel("Density"); ax[0].legend(); ax[0].set_title("Score distributions (aligned, d=15)")
    ax[1].plot(ts, far * 100, label="FAR"); ax[1].plot(ts, frr * 100, label="FRR")
    ax[1].axvline(r["thr"], ls="--", c="k"); ax[1].set_xlabel("Threshold"); ax[1].set_ylabel("Error rate (%)")
    ax[1].set_title(f"FAR / FRR vs threshold (EER = {r['eer'] * 100:.2f}%)"); ax[1].legend()
    for k, v in results.items():
        ax[2].plot(v["fpr"], v["tpr"], label=f"{k} (AUC {v['auc']:.3f}, EER {v['eer'] * 100:.1f}%)")
    ax[2].plot([0, 1], [0, 1], "k:", lw=.8)
    ax[2].set_xlabel("False Accept Rate"); ax[2].set_ylabel("True Accept Rate"); ax[2].set_title("ROC curves - algorithm variants")
    ax[2].legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "performance.png"), dpi=110); plt.close(fig)

    from scipy.stats import norm
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k, v in results.items():
        fnr = 1 - v["tpr"]; ok = (v["fpr"] > 0) & (fnr > 0)
        ax.plot(norm.ppf(v["fpr"][ok]), norm.ppf(fnr[ok]), label=k)
    ticks = [0.001, 0.01, 0.05, 0.2, 0.5]
    ax.set_xticks(norm.ppf(ticks)); ax.set_xticklabels([f"{t * 100:g}" for t in ticks])
    ax.set_yticks(norm.ppf(ticks)); ax.set_yticklabels([f"{t * 100:g}" for t in ticks])
    ax.set_xlabel("FAR (%)"); ax.set_ylabel("FRR (%)"); ax.set_title("DET curves"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "det_curve.png"), dpi=110); plt.close(fig)

    # matched-minutiae visualisations: one genuine, one impostor
    for (a, b), kind in ((genuine[0], "genuine"), (impostor[100], "impostor")):
        s, pairs, T = match_aligned(feats[a], feats[b])
        m2 = feats[b] if T is None else transform(feats[b], *T)
        # draw lines between ORIGINAL positions of the paired minutiae
        draw_match(infos[a], infos[b], feats[a], feats[b], pairs, T, os.path.join(args.out, f"matched_minutiae_{kind}.png"),
                   f"{kind.capitalize()} pair {a} vs {b}: {len(pairs)} paired minutiae, score = {s:.3f}")


if __name__ == "__main__":
    main()
