# =============================================================================
# EE-333 Digital Image Processing - Course Project
# Reference-Based PCB Defect Inspection with Classical Image Processing
# Ebad Naeem, DE-45 Mechatronics, Syndicate C, CMS 461653
#
# Dataset : DeepPCB (Tang et al., 2019) - 1,500 template/test pairs, 640x640,
#           6 defect classes: open, short, mousebite, spur, spurious copper,
#           pin-hole. https://github.com/tangsanli5201/DeepPCB
#
# Pipeline: restoration (median) -> registration (phase correlation, DFT)
#           -> binarization (Otsu) -> morphological tolerance comparison
#           -> connected components -> shape/topology/edge/corner/texture
#           features -> classification (rules, kNN, SVM, random forest)
#
# Kaggle  : CPU is enough (no GPU needed). Either
#           (a) turn Internet ON in the notebook settings (the script clones
#               the dataset from GitHub automatically), or
#           (b) add the DeepPCB folder as a Kaggle dataset (the script finds
#               PCBData/trainval.txt anywhere under /kaggle/input).
# Outputs : figures, CSV tables and the console log in /kaggle/working/outputs
# =============================================================================

import os, sys, time, glob, heapq, math, subprocess, warnings, collections
import numpy as np
import cv2
import scipy.fft as sfft
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from skimage.feature import local_binary_pattern
from skimage.filters import threshold_sauvola
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.metrics import confusion_matrix

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"          # also silences warnings inside joblib workers
cv2.setNumThreads(1)                       # one thread per worker; joblib parallelises images

# ----------------------------------------------------------------------------
# 0. Configuration
# ----------------------------------------------------------------------------
SEED = 0
N_JOBS = -1                                # all CPU cores
SUBSET_ROBUST = 150                        # test images used for robustness experiments
SUBSET_THRESH = 100                        # test images used for the thresholding comparison
IOU_THR = 0.33                             # DeepPCB evaluation criterion (Tang et al., 2019)
CLASS_NAMES = {1: "open", 2: "short", 3: "mousebite", 4: "spur", 5: "copper", 6: "pin-hole"}

ON_KAGGLE = os.path.isdir("/kaggle")
OUT_DIR = "/kaggle/working/outputs" if ON_KAGGLE else os.path.abspath("outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# default pipeline parameters (the tolerance radius and minimum area are re-tuned on trainval in E3)
BASE = dict(
    restore="median3",     # none | median3 | median5 | gauss | glpf
    reg=True,              # phase-correlation registration (integer shift)
    reg_verify=True,       # accept the shift only if it lowers the test/template mismatch
    thr="otsu",            # fixed | otsu | kmeans | meanshift | adaptive | sauvola | tile_otsu
    r=2,                   # tolerance radius (px) of the morphological comparison
    open_k=3,              # opening kernel (removes 1-2 px slivers); 0 = off
    close_k=5,             # closing kernel (merges fragments of one defect); 0 = off
    amin=10,               # minimum blob area (px)
    border=4,              # ignore this many px at the image border
    box_min=34, box_pad=8, # output box: blob box + pad, at least box_min px per side
)

def log(*a):
    print(*a, flush=True)

def savefig(name):
    p = os.path.join(OUT_DIR, name)
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    log("Saved:", p)

# ----------------------------------------------------------------------------
# 1. Dataset discovery
# ----------------------------------------------------------------------------
def find_root():
    bases = ["/kaggle/input", "/kaggle/working", os.getcwd(), os.path.dirname(os.getcwd())]
    for b in bases:
        if not os.path.isdir(b):
            continue
        for dirpath, dirs, files in os.walk(b):
            if dirpath[len(b):].count(os.sep) > 6:
                dirs[:] = []; continue
            if "trainval.txt" in files and "test.txt" in files:
                return dirpath
    dest = "/kaggle/working/DeepPCB" if ON_KAGGLE else os.path.abspath("DeepPCB")
    log("DeepPCB not found locally - cloning from GitHub (needs Internet ON) ...")
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/tangsanli5201/DeepPCB.git", dest], check=True)
    return os.path.join(dest, "PCBData")

ROOT = find_root()
log("Dataset root:", ROOT)

def read_list(name):
    items = []
    for line in open(os.path.join(ROOT, name)):
        p = line.split()
        if len(p) == 2:
            base = os.path.join(ROOT, p[0][:-4])
            items.append(dict(test=base + "_test.jpg", temp=base + "_temp.jpg", ann=os.path.join(ROOT, p[1]),
                              id=os.path.basename(base)))
    return items

TRAIN = read_list("trainval.txt")
TEST = read_list("test.txt")
rng0 = np.random.default_rng(SEED)
TEST_SUB = [TEST[i] for i in sorted(rng0.choice(len(TEST), SUBSET_ROBUST, replace=False))]
TEST_THR = TEST_SUB[:SUBSET_THRESH]

def load_gt(path):
    g = []
    for line in open(path):
        v = line.replace(",", " ").split()
        if len(v) == 5:
            g.append([int(x) for x in v])
    return g

def count_classes(items):
    c = collections.Counter()
    for it in items:
        for g in load_gt(it["ann"]):
            c[g[4]] += 1
    return c

log(f"Train/val pairs: {len(TRAIN)}   Test pairs: {len(TEST)}")
ctr, cte = count_classes(TRAIN), count_classes(TEST)
log("Defects per class (train / test):")
for k in sorted(CLASS_NAMES):
    log(f"  {k} {CLASS_NAMES[k]:10s}: {ctr[k]:5d} / {cte[k]:5d}")

# ----------------------------------------------------------------------------
# 2. Degradation models (noise, illumination, compression) and restoration
# ----------------------------------------------------------------------------
def degrade(img, spec, seed=0):
    """spec = None | ('gauss', sd) | ('sp', density) | ('shift', dx, dy) [applied to template]
       | ('illum', strength) | ('jpeg', quality)"""
    if spec is None:
        return img
    rng = np.random.default_rng(seed)
    kind = spec[0]
    if kind == "gauss":                                  # additive Gaussian noise
        out = img.astype(np.float32) + rng.normal(0, spec[1], img.shape)
        return np.clip(out, 0, 255).astype(np.uint8)
    if kind == "sp":                                     # salt-and-pepper (impulse) noise
        out = img.copy(); u = rng.random(img.shape)
        out[u < spec[1] / 2] = 0; out[u > 1 - spec[1] / 2] = 255
        return out
    if kind == "illum":                                  # low contrast + strong additive ramp
        s = spec[1]
        h, w = img.shape
        ramp = np.tile(np.linspace(0, 1, w, dtype=np.float32), (h, 1))
        out = (1 - 0.65 * s) * img.astype(np.float32) + 160 * s * ramp
        return np.clip(out, 0, 255).astype(np.uint8)
    if kind == "jpeg":                                   # lossy re-compression
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(spec[1])])
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    raise ValueError(spec)

def glpf(img, d0=60.0):
    """Gaussian low-pass filter in the frequency domain (fft2 -> shift -> H -> ishift -> ifft2)."""
    f = img.astype(np.float32)
    M, N = f.shape
    u = np.arange(M) - M / 2; v = np.arange(N) - N / 2
    D2 = u[:, None] ** 2 + v[None, :] ** 2
    H = np.exp(-D2 / (2 * d0 ** 2))
    F = np.fft.fftshift(np.fft.fft2(f))
    g = np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))
    return np.clip(g, 0, 255).astype(np.uint8)

def restore(img, mode):
    if mode == "none":    return img
    if mode == "median3": return cv2.medianBlur(img, 3)
    if mode == "median5": return cv2.medianBlur(img, 5)
    if mode == "gauss":   return cv2.GaussianBlur(img, (5, 5), 1.0)
    if mode == "glpf":    return glpf(img, 60.0)
    raise ValueError(mode)

# ----------------------------------------------------------------------------
# 3. Registration by phase correlation (Fourier shift theorem)
# ----------------------------------------------------------------------------
_WIN = {}
def phase_correlation(ref, mov, search=10):
    """Returns (dx, dy) such that mov(x) = ref(x - d). Peak search restricted to |d| <= search
    (the pairs are pre-aligned, and the periodic PCB layout gives false peaks far away)."""
    h, w = ref.shape
    if (h, w) not in _WIN:
        _WIN[(h, w)] = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    win = _WIN[(h, w)]
    F = sfft.rfft2(ref.astype(np.float32) * win)            # real-input FFT, single precision
    G = sfft.rfft2(mov.astype(np.float32) * win)
    X = G * np.conj(F); X /= np.abs(X) + 1e-9               # normalised cross-power spectrum
    s = np.fft.fftshift(sfft.irfft2(X, s=(h, w)))
    cy, cx = h // 2, w // 2
    sub = s[cy - search:cy + search + 1, cx - search:cx + search + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    def parab(a, b, c):                                     # sub-pixel refinement
        den = a - 2 * b + c
        return 0.0 if abs(den) < 1e-12 else 0.5 * (a - c) / den
    py, px = iy + cy - search, ix + cx - search
    dy = iy - search + parab(s[py - 1, px], s[py, px], s[py + 1, px])
    dx = ix - search + parab(s[py, px - 1], s[py, px], s[py, px + 1])
    return float(dx), float(dy), float(sub.max())

def shift_image(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)

# ----------------------------------------------------------------------------
# 4. Binarization (copper = dark pixels in DeepPCB) - global, clustering, local
# ----------------------------------------------------------------------------
def binarize(img, method):
    """Returns (copper mask uint8 {0,1}, threshold used or None)."""
    if method == "fixed":
        return (img < 128).astype(np.uint8), 128
    if method == "otsu":
        t, m = cv2.threshold(img, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return m, t
    if method == "kmeans":                                   # k = 2 on intensities
        z = img.reshape(-1, 1).astype(np.float32)[::7]
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
        _, _, c = cv2.kmeans(z, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        t = float(c.mean())
        return (img < t).astype(np.uint8), t
    if method == "meanshift":                                # modes of the intensity distribution
        rng = np.random.default_rng(0)
        z = rng.choice(img.reshape(-1), 3000, replace=False).astype(np.float32).reshape(-1, 1)
        bw = max(estimate_bandwidth(z, quantile=0.2), 5.0)
        ms = MeanShift(bandwidth=bw, bin_seeding=True).fit(z)
        modes = np.sort(ms.cluster_centers_.ravel())
        t = float((modes[0] + modes[-1]) / 2) if len(modes) > 1 else 128.0
        return (img < t).astype(np.uint8), t
    if method == "adaptive":                                 # local mean threshold (OpenCV)
        m = cv2.adaptiveThreshold(img, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 51, 10)
        return m, None
    if method == "sauvola":
        t = threshold_sauvola(img, window_size=51, k=0.2)
        return (img < t).astype(np.uint8), None
    if method == "tile_otsu":                                # local Otsu on tiles, interpolated
        return tile_otsu(img), None
    raise ValueError(method)

def tile_otsu(img, tile=64, min_sep=40):
    """Adaptive thresholding: Otsu per tile where the tile is clearly bimodal; low-contrast tiles
    (uniform copper or uniform background) borrow the threshold of their neighbours; the
    threshold surface is then bilinearly interpolated to full resolution."""
    h, w = img.shape
    ny, nx = h // tile, w // tile
    T = np.full((ny, nx), np.nan, np.float32)
    for i in range(ny):
        for j in range(nx):
            b = img[i * tile:(i + 1) * tile, j * tile:(j + 1) * tile]
            t, m = cv2.threshold(b, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            lo, hi = b[m == 0], b[m == 1]
            if lo.size > 0.05 * b.size and hi.size > 0.05 * b.size and hi.mean() - lo.mean() > min_sep:
                T[i, j] = t
    if np.all(np.isnan(T)):
        return binarize(img, "otsu")[0]
    for _ in range(max(ny, nx)):                             # fill missing tiles from neighbours
        if not np.isnan(T).any():
            break
        P = np.pad(T, 1, constant_values=np.nan)
        nb = np.stack([P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:]])
        cnt = (~np.isnan(nb)).sum(0)
        fill = np.where(cnt > 0, np.nansum(nb, axis=0) / np.maximum(cnt, 1), np.nan)
        T = np.where(np.isnan(T), fill, T)
    T = np.nan_to_num(T, nan=float(np.nanmean(T)))
    Tf = cv2.resize(T, (w, h), interpolation=cv2.INTER_LINEAR)
    return (img.astype(np.float32) < Tf).astype(np.uint8)

# ----------------------------------------------------------------------------
# 5. Defect segmentation by morphological tolerance comparison
# ----------------------------------------------------------------------------
def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

def segment_defects(Ct, Cr, P):
    """Extra copper: copper in the test that is not inside the template copper grown by r.
       Missing copper: template copper shrunk by r that is absent in the test.
       The +-r band absorbs edge jitter, residual misalignment and JPEG edge noise."""
    r = P["r"]
    if r > 0:
        extra = Ct & (1 - cv2.dilate(Cr, disk(r)))
        miss = cv2.erode(Cr, disk(r)) & (1 - Ct)
    else:                                                    # plain XOR
        extra = Ct & (1 - Cr); miss = Cr & (1 - Ct)
    m = extra | miss
    if P["open_k"]:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (P["open_k"],) * 2))
    if P["close_k"]:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((P["close_k"],) * 2, np.uint8))
    b = P["border"]
    if b:
        m[:b] = 0; m[-b:] = 0; m[:, :b] = 0; m[:, -b:] = 0
    return m, extra, miss

# ----------------------------------------------------------------------------
# 6. Feature extraction per candidate blob
# ----------------------------------------------------------------------------
FEATURES = ["extra_frac", "area", "width", "height", "aspect", "extent", "solidity", "circularity",
            "eccentricity", "hu1", "hu2", "hu3", "ring_cu_temp", "d_components", "d_holes",
            "dist_to_edge", "n_corners", "edge_density_diff", "lbp_entropy_diff", "mean_gray_diff",
            "n_conductors_touched"]

def n_components(mask):
    return cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1

def n_holes(mask):
    inv = (1 - mask).astype(np.uint8)
    n, lab = cv2.connectedComponents(inv, connectivity=4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    return sum(1 for i in range(1, n) if i not in border)

def lbp_entropy(gray):
    lbp = local_binary_pattern(gray, 8, 1, "uniform")
    h = np.bincount(lbp.astype(int).ravel(), minlength=10).astype(np.float64)
    p = h / h.sum(); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def blob_features(lab, idx, stats, extra, Ct, Cr, t, r, edge_dist):
    x, y, w, h, area = stats[idx]
    H, W = Ct.shape
    pad = 6
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    blob = (lab[y0:y1, x0:x1] == idx).astype(np.uint8)
    ct, cr = Ct[y0:y1, x0:x1], Cr[y0:y1, x0:x1]
    tg, rg = t[y0:y1, x0:x1], r[y0:y1, x0:x1]
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    perim = cv2.arcLength(cnt, True) + 1e-6
    hull_a = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
    mom = cv2.moments(blob, binaryImage=True)
    hu = cv2.HuMoments(mom).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    mu20, mu02, mu11 = mom["mu20"], mom["mu02"], mom["mu11"]
    lam = np.sqrt(((mu20 - mu02) / 2) ** 2 + mu11 ** 2)
    l1, l2 = (mu20 + mu02) / 2 + lam, (mu20 + mu02) / 2 - lam
    ecc = float(np.sqrt(1 - l2 / l1)) if l1 > 1e-9 else 0.0
    ring = cv2.dilate(blob, disk(3)) & (1 - blob)
    ring_cu = float(cr[ring > 0].mean()) if ring.any() else 0.0
    ex = float(extra[y0:y1, x0:x1][blob > 0].mean())
    # Harris corners on the blob outline
    hr = cv2.cornerHarris(np.float32(blob), 2, 3, 0.04)
    n_corn = int((hr > 0.1 * hr.max()).sum()) if hr.max() > 0 else 0
    e_t = cv2.Canny(tg, 50, 150); e_r = cv2.Canny(rg, 50, 150)
    ed = float((e_t > 0).sum() - (e_r > 0).sum()) / blob.size
    lbp_d = lbp_entropy(tg) - lbp_entropy(rg) if blob.shape[0] > 2 and blob.shape[1] > 2 else 0.0
    gd = float(tg[blob > 0].astype(np.float32).mean() - rg[blob > 0].astype(np.float32).mean())
    dist = float(edge_dist[y0:y1, x0:x1][blob > 0].astype(np.float64).mean())
    # topology: which template conductors does the test copper piece containing this blob touch?
    _, lt = cv2.connectedComponents(ct, connectivity=8)
    ids = np.unique(lt[cv2.dilate(blob, disk(1)) > 0]); ids = ids[ids > 0]
    piece = np.isin(lt, ids)
    _, lr = cv2.connectedComponents(cr, connectivity=8)
    touched = np.unique(lr[piece]); n_touch = int((touched > 0).sum())
    return [ex, area, w, h, max(w, h) / max(min(w, h), 1), area / (w * h), area / hull_a,
            4 * np.pi * area / perim ** 2, ecc, hu[0], hu[1], hu[2], ring_cu,
            n_components(ct) - n_components(cr), n_holes(ct) - n_holes(cr), dist, n_corn, ed, lbp_d, gd, n_touch]

def rule_classify(f):
    """Interpretable decision rules from topology (design approach, no training)."""
    d = dict(zip(FEATURES, f))
    if d["extra_frac"] >= 0.5:                               # extra copper
        if d["d_components"] < 0 or d["n_conductors_touched"] >= 2:
            return 2                                         # joins conductors -> short
        if d["n_conductors_touched"] == 0:
            return 5                                         # isolated island -> spurious copper
        return 4                                             # protrusion from one conductor -> spur
    else:                                                    # missing copper
        if d["d_components"] > 0:
            return 1                                         # splits a conductor -> open
        if d["d_holes"] > 0:
            return 6                                         # new enclosed hole -> pin-hole
        return 3                                             # notch open to the edge -> mousebite

# ----------------------------------------------------------------------------
# 7. Full analysis of one pair
# ----------------------------------------------------------------------------
def analyze(item, P, spec=None, temp_spec=None, want_feats=True, want_masks=False, seed=0):
    T = {}
    t0 = time.perf_counter()
    t = cv2.imread(item["test"], cv2.IMREAD_GRAYSCALE)
    r = cv2.imread(item["temp"], cv2.IMREAD_GRAYSCALE)
    t = degrade(t, spec, seed)
    if temp_spec is not None:                                # synthetic misalignment of the template
        r = shift_image(r, temp_spec[1], temp_spec[2])
    T["load"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    t = restore(t, P["restore"])                             # restoration under study (test image)
    r = cv2.medianBlur(r, 3)                                 # fixed clean-up of the golden template
    T["restore"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    Ct, _ = binarize(t, P["thr"])
    Cr, _ = binarize(r, "otsu")                              # golden template: always clean Otsu
    T["binarize"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    dx = dy = 0.0; accepted = False
    if P["reg"]:
        ex, ey, _ = phase_correlation(r, t)
        ex, ey = int(round(ex)), int(round(ey))             # integer shift: no interpolation blur
        if (ex, ey) != (0, 0):
            r2 = shift_image(r, ex, ey); Cr2, _ = binarize(r2, "otsu")
            # verification: keep the shift only if it reduces the copper mismatch
            if not P["reg_verify"] or (Ct ^ Cr2).sum() < (Ct ^ Cr).sum():
                r, Cr, dx, dy, accepted = r2, Cr2, ex, ey, True
    T["register"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    m, extra, miss = segment_defects(Ct, Cr, P)
    n, lab, stats, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    T["morphology"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    boxes, feats = [], []
    edge_dist = None
    if want_feats:
        edge = cv2.Canny((Cr * 255).astype(np.uint8), 50, 150)
        edge_dist = np.minimum(cv2.distanceTransform((edge == 0).astype(np.uint8), cv2.DIST_L2, 3), 640.0) \
            if edge.any() else np.full(edge.shape, 640.0, np.float32)
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < P["amin"]:
            continue
        cx, cy = x + w / 2, y + h / 2
        Wb, Hb = max(w + 2 * P["box_pad"], P["box_min"]), max(h + 2 * P["box_pad"], P["box_min"])
        boxes.append([cx - Wb / 2, cy - Hb / 2, cx + Wb / 2, cy + Hb / 2])
        if want_feats:
            feats.append(blob_features(lab, i, stats, extra, Ct, Cr, t, r, edge_dist))
    T["features"] = time.perf_counter() - t1
    out = dict(id=item["id"], boxes=boxes, feats=feats, gt=load_gt(item["ann"]), shift=(dx, dy),
               reg_accepted=accepted, times=T)
    if want_masks:
        out.update(t=t, r=r, Ct=Ct, Cr=Cr, m=m, extra=extra, miss=miss)
    return out

def run_all(items, P, spec=None, temp_spec=None, want_feats=True):
    return Parallel(n_jobs=N_JOBS)(delayed(analyze)(it, P, spec, temp_spec, want_feats, False, k)
                                   for k, it in enumerate(items))

# ----------------------------------------------------------------------------
# 8. Evaluation
# ----------------------------------------------------------------------------
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)

def match(boxes, gts, labels=None):
    """Greedy one-to-one matching at IoU > IOU_THR. With labels, the class must also agree.
       Returns list of matched gt index (or -1) per box, and best-IoU gt class per box."""
    used = set(); res = []; best_cls = []
    for k, b in enumerate(boxes):
        bi, bj, bc, bcv = 0.0, -1, 0, 0.0
        for j, g in enumerate(gts):
            v = iou(b, g[:4])
            if v > bcv:
                bcv, bc = v, g[4]
            if j in used or (labels is not None and labels[k] != g[4]):
                continue
            if v > bi:
                bi, bj = v, j
        if bi > IOU_THR:
            used.add(bj); res.append(bj)
        else:
            res.append(-1)
        best_cls.append(bc if bcv > IOU_THR else 0)
    return res, best_cls

def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

def eval_detection(results, keep=None):
    """Class-agnostic detection P/R/F1. keep[i] = boolean mask of boxes kept (e.g. not rejected)."""
    tp = fp = fn = 0
    for i, R in enumerate(results):
        boxes = R["boxes"] if keep is None else [b for b, k in zip(R["boxes"], keep[i]) if k]
        mt, _ = match(boxes, R["gt"])
        t = sum(1 for x in mt if x >= 0)
        tp += t; fp += len(boxes) - t; fn += len(R["gt"]) - t
    return prf(tp, fp, fn) + (tp, fp, fn)

def eval_classes(results, preds):
    """Class-aware evaluation (DeepPCB rule: same class and IoU > 0.33). preds[i] = labels per box,
       0 = rejected as false alarm."""
    per = {k: [0, 0, 0] for k in CLASS_NAMES}
    for R, lab in zip(results, preds):
        idx = [k for k, c in enumerate(lab) if c != 0]
        boxes = [R["boxes"][k] for k in idx]; labs = [lab[k] for k in idx]
        mt, _ = match(boxes, R["gt"], labs)
        hit = set()
        for m_, c in zip(mt, labs):
            if m_ >= 0:
                per[c][0] += 1; hit.add(m_)
            else:
                per[c][1] += 1
        for j, g in enumerate(R["gt"]):
            if j not in hit:
                per[g[4]][2] += 1
    tot = np.array(list(per.values())).sum(0)
    return {k: prf(*v) for k, v in per.items()}, prf(*tot)

def collect_xy(results):
    X, y, owner = [], [], []
    for i, R in enumerate(results):
        _, bc = match(R["boxes"], R["gt"])
        for f, c in zip(R["feats"], bc):
            X.append(f); y.append(c); owner.append(i)
    return np.array(X, np.float64), np.array(y), np.array(owner)

def split_preds(results, owner, pred):
    preds = [[] for _ in results]
    for o, p in zip(owner, pred):
        preds[o].append(int(p))
    return preds

def det_f1(results):
    return eval_detection(results)[2]

# =============================================================================
# EXPERIMENTS
# =============================================================================
TIMES = {}

# ---- E1: data overview, histogram, binarization of one example -------------
log("\n" + "=" * 78 + "\nE1: DATA OVERVIEW AND HISTOGRAM ANALYSIS\n" + "=" * 78)
ex = TEST[0]
A = analyze(ex, BASE, want_masks=True)
t_img = cv2.imread(ex["test"], 0)
hist = cv2.calcHist([t_img], [0], None, [256], [0, 256]).ravel()
t_otsu = cv2.threshold(t_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
log(f"Example {ex['id']}: Otsu threshold = {t_otsu:.0f}; copper (dark) fraction = {(t_img < t_otsu).mean():.3f}")
log(f"Distinct grey levels in a JPEG test image: {len(np.unique(t_img))} (ideal binary image: 2)")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].bar(np.arange(256), hist, width=1.0, color="0.3"); ax[0].set_yscale("log")
ax[0].axvline(t_otsu, color="r", ls="--", label=f"Otsu T = {t_otsu:.0f}")
ax[0].set_xlabel("grey level"); ax[0].set_ylabel("pixel count (log)"); ax[0].legend(); ax[0].set_title("Histogram of a test image")
ax[1].imshow(A["Ct"], cmap="gray_r"); ax[1].set_title("Otsu binarization (copper = black)"); ax[1].axis("off")
savefig("E1_histogram_otsu.png")

# class gallery: one crop per defect class
crops = {}
for it in TRAIN[:200]:
    img = cv2.imread(it["test"], 0)
    for g in load_gt(it["ann"]):
        if g[4] not in crops:
            x1, y1, x2, y2, c = g
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            crops[c] = img[max(0, cy - 40):cy + 40, max(0, cx - 40):cx + 40]
    if len(crops) == 6:
        break
fig, ax = plt.subplots(1, 6, figsize=(13, 2.6))
for k, c in enumerate(sorted(crops)):
    ax[k].imshow(crops[c], cmap="gray", vmin=0, vmax=255); ax[k].set_title(f"{c}: {CLASS_NAMES[c]}"); ax[k].axis("off")
savefig("E1_defect_classes.png")

# ---- E2: registration ------------------------------------------------------
log("\n" + "=" * 78 + "\nE2: REGISTRATION BY PHASE CORRELATION\n" + "=" * 78)
def get_shift(it):
    t = cv2.imread(it["test"], 0); r = cv2.imread(it["temp"], 0)
    return phase_correlation(r, t)[:2]
shifts = np.array(Parallel(n_jobs=N_JOBS)(delayed(get_shift)(it) for it in TRAIN + TEST))
mag = np.hypot(shifts[:, 0], shifts[:, 1])
log(f"Measured residual offsets over {len(mag)} pairs: median {np.median(mag):.2f} px, "
    f"95th pct {np.percentile(mag, 95):.2f} px, max {mag.max():.2f} px")
log(f"Pairs with offset >= 1 px: {(mag >= 1).mean() * 100:.1f}%   >= 2 px: {(mag >= 2).mean() * 100:.1f}%")
# synthetic misalignment test: shift the template by a known amount
mis_rows = []
for s in [0, 1, 2, 3, 4, 6, 8]:
    row = [s]
    for reg in [False, True]:
        P = dict(BASE, reg=reg)
        res = run_all(TEST_SUB, P, temp_spec=("shift", s, s // 2), want_feats=False)
        row.append(det_f1(res))
    mis_rows.append(row)
    log(f"Template shifted by ({s}, {s // 2}) px: F1 without registration {row[1]:.3f}, with registration {row[2]:.3f}")
mis = np.array(mis_rows)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].hist(mag, bins=40, color="0.4"); ax[0].set_yscale("log"); ax[0].set_xlabel("measured offset (px)")
ax[0].set_ylabel("pairs (log)"); ax[0].set_title("Residual template/test offset")
ax[1].plot(mis[:, 0], mis[:, 1], "o-", label="no registration"); ax[1].plot(mis[:, 0], mis[:, 2], "s-", label="phase correlation")
ax[1].set_xlabel("synthetic template shift in x (px), y = x // 2"); ax[1].set_ylabel("detection F1"); ax[1].set_ylim(0, 1)
ax[1].legend(); ax[1].grid(alpha=.3); ax[1].set_title("Robustness to misalignment")
savefig("E2_registration.png")
np.savetxt(os.path.join(OUT_DIR, "E2_misalignment.csv"), mis, delimiter=",", header="shift_px,F1_noreg,F1_reg", comments="", fmt="%.4f")

# ---- E3: tune tolerance radius and minimum area on train/val ---------------
log("\n" + "=" * 78 + "\nE3: PARAMETER TUNING ON TRAIN/VAL (class-agnostic detection)\n" + "=" * 78)
tune = []
for r in [1, 2, 3]:
    for amin in [5, 10, 15, 20, 30]:
        P = dict(BASE, r=r, amin=amin)
        p, rc, f, *_ = eval_detection(run_all(TRAIN, P, want_feats=False))
        tune.append((r, amin, p, rc, f))
        log(f"r = {r}, amin = {amin:2d}: P {p:.3f}  R {rc:.3f}  F1 {f:.3f}")
best = max(tune, key=lambda z: z[4])
BEST = dict(BASE, r=best[0], amin=best[1])
log(f"Selected: r = {best[0]}, amin = {best[1]} (train/val F1 {best[4]:.3f})")
np.savetxt(os.path.join(OUT_DIR, "E3_tuning.csv"), np.array(tune), delimiter=",",
           header="r,amin,precision,recall,F1", comments="", fmt="%.4f")

# ---- E4: ablation on the test set -----------------------------------------
log("\n" + "=" * 78 + "\nE4: ABLATION ON THE TEST SET (class-agnostic detection, all 500 pairs)\n" + "=" * 78)
abl = [("Full pipeline", BEST),
       ("No median filter", dict(BEST, restore="none")),
       ("No registration", dict(BEST, reg=False)),
       ("Registration without verification", dict(BEST, reg_verify=False)),
       ("No opening", dict(BEST, open_k=0)),
       ("No closing", dict(BEST, close_k=0)),
       ("Plain XOR (no tolerance, r = 0)", dict(BEST, r=0)),
       ("Fixed threshold 128", dict(BEST, thr="fixed")),
       ("K-means threshold", dict(BEST, thr="kmeans"))]
abl_rows = []
for name, P in abl:
    p, rc, f, tp, fp, fn = eval_detection(run_all(TEST, P, want_feats=False))
    abl_rows.append((name, p, rc, f, tp, fp, fn))
    log(f"{name:34s} P {p:.3f}  R {rc:.3f}  F1 {f:.3f}   (TP {tp}, FP {fp}, FN {fn})")
with open(os.path.join(OUT_DIR, "E4_ablation.csv"), "w") as fh:
    fh.write("config,precision,recall,F1,TP,FP,FN\n")
    for r_ in abl_rows:
        fh.write(f"{r_[0]},{r_[1]:.4f},{r_[2]:.4f},{r_[3]:.4f},{r_[4]},{r_[5]},{r_[6]}\n")
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.barh([a[0] for a in abl_rows][::-1], [a[3] for a in abl_rows][::-1], color="tab:blue")
for k, a in enumerate(abl_rows[::-1]):
    ax.text(a[3] + 0.005, k, f"{a[3]:.3f}", va="center")
ax.set_xlim(0, 1.05); ax.set_xlabel("detection F1 (test set)"); ax.set_title("Ablation of pipeline stages")
savefig("E4_ablation.png")

# ---- E5: classification -----------------------------------------------------
log("\n" + "=" * 78 + "\nE5: DEFECT CLASSIFICATION (train on train/val, evaluate on test)\n" + "=" * 78)
t0 = time.perf_counter()
R_tr = run_all(TRAIN, BEST); R_te = run_all(TEST, BEST)
log(f"Feature extraction for {len(TRAIN) + len(TEST)} pairs: {time.perf_counter() - t0:.1f} s")
Xtr, ytr, _ = collect_xy(R_tr); Xte, yte, own_te = collect_xy(R_te)
acc_rate = np.mean([R["reg_accepted"] for R in R_tr + R_te])
log(f"Registration shift accepted by the verification step in {acc_rate * 100:.1f}% of pairs")
log(f"Candidates: train {len(ytr)} ({(ytr == 0).sum()} false alarms), test {len(yte)} ({(yte == 0).sum()} false alarms)")

models = {
    "kNN (k = 5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", class_weight="balanced")),
    "Random forest": RandomForestClassifier(400, random_state=SEED, n_jobs=N_JOBS, class_weight="balanced_subsample"),
}
cls_rows = []
preds_all = {}
pred_rule = np.array([rule_classify(f) for f in Xte])
preds_all["Rules (no training)"] = pred_rule
for name, mdl in models.items():
    mdl.fit(Xtr, ytr)
    preds_all[name] = mdl.predict(Xte)
for name, pred in preds_all.items():
    pl = split_preds(R_te, own_te, pred)
    keep = [[c != 0 for c in L] for L in pl]
    dp, dr, df, *_ = eval_detection(R_te, keep)
    per, (cp, cr, cf) = eval_classes(R_te, pl)
    true_def = yte > 0
    acc = (pred[true_def] == yte[true_def]).mean()
    cls_rows.append((name, acc, dp, dr, df, cp, cr, cf, per))
    log(f"{name:20s} type accuracy on true defects {acc:.3f} | detection P {dp:.3f} R {dr:.3f} F1 {df:.3f} "
        f"| class-aware P {cp:.3f} R {cr:.3f} F1 {cf:.3f}")
log("\nPer-class F1 (class-aware, IoU > 0.33):")
log("model                 " + "  ".join(f"{CLASS_NAMES[k]:>9s}" for k in CLASS_NAMES))
for row in cls_rows:
    log(f"{row[0]:20s}  " + "  ".join(f"{row[8][k][2]:9.3f}" for k in CLASS_NAMES))
with open(os.path.join(OUT_DIR, "E5_classification.csv"), "w") as fh:
    fh.write("model,type_acc,det_P,det_R,det_F1,cls_P,cls_R,cls_F1," + ",".join(f"F1_{CLASS_NAMES[k]}" for k in CLASS_NAMES) + "\n")
    for row in cls_rows:
        fh.write(f"{row[0]}," + ",".join(f"{v:.4f}" for v in row[1:8]) + "," + ",".join(f"{row[8][k][2]:.4f}" for k in CLASS_NAMES) + "\n")

best_model = max(cls_rows, key=lambda z: z[7])[0]
log(f"Best model (class-aware F1): {best_model}")
labels = [0] + list(CLASS_NAMES)
names = ["false\nalarm"] + [CLASS_NAMES[k] for k in CLASS_NAMES]
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
for a, nm in zip(ax, ["Rules (no training)", best_model]):
    cm = confusion_matrix(yte, preds_all[nm], labels=labels)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    a.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            a.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="w" if cmn[i, j] > .5 else "k")
    a.set_xticks(range(len(labels))); a.set_xticklabels(names, fontsize=8); a.set_yticks(range(len(labels))); a.set_yticklabels(names, fontsize=8)
    a.set_xlabel("predicted"); a.set_ylabel("true (matched ground truth)"); a.set_title(nm)
savefig("E5_confusion.png")
rf = models["Random forest"]
imp = rf.feature_importances_; order = np.argsort(imp)
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(np.array(FEATURES)[order], imp[order], color="tab:green"); ax.set_xlabel("Gini importance")
ax.set_title("Random-forest feature importance")
savefig("E5_feature_importance.png")
log("Top 8 features (random forest): " + ", ".join(f"{FEATURES[i]} {imp[i]:.3f}" for i in order[::-1][:8]))

# example detections figure
def draw(res_idx, pred_labels, ax):
    R = R_te[res_idx]
    img = cv2.cvtColor(cv2.imread(TEST[res_idx]["test"], 0), cv2.COLOR_GRAY2RGB)
    for g in R["gt"]:
        cv2.rectangle(img, (g[0], g[1]), (g[2], g[3]), (0, 200, 0), 2)
    for b, c in zip(R["boxes"], pred_labels):
        if c == 0: continue
        b = [int(v) for v in b]
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (220, 0, 0), 2)
        cv2.putText(img, CLASS_NAMES[c], (b[0], max(10, b[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 0, 0), 2)
    ax.imshow(img); ax.axis("off"); ax.set_title(TEST[res_idx]["id"])
pl_best = split_preds(R_te, own_te, preds_all[best_model])
fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
for a, k in zip(ax, [0, 120, 300]):
    draw(k, pl_best[k], a)
plt.suptitle(f"Green: ground truth. Red: detections labelled by {best_model}")
savefig("E5_detections.png")

# pipeline stages figure
A = analyze(TEST[0], BEST, want_masks=True)
fig, ax = plt.subplots(2, 3, figsize=(13, 8.6))
stages = [(A["r"], "Template (registered)"), (A["t"], "Test (median filtered)"),
          (np.abs(A["t"].astype(int) - A["r"].astype(int)), "|test - template|"),
          (A["Ct"].astype(int) ^ A["Cr"].astype(int), "XOR of Otsu masks"),
          (A["extra"] * 2 + A["miss"], "Tolerance comparison (1 missing, 2 extra)"), (A["m"], "After opening + closing")]
for a, (im, tt) in zip(ax.ravel(), stages):
    a.imshow(im, cmap="gray" if "Tolerance" not in tt else "viridis"); a.set_title(tt); a.axis("off")
savefig("E5_pipeline_stages.png")

# ---- E6: noise models and restoration --------------------------------------
log("\n" + "=" * 78 + f"\nE6: NOISE ROBUSTNESS AND RESTORATION ({len(TEST_SUB)} test pairs)\n" + "=" * 78)
noises = [("clean", None), ("Gaussian sd 50", ("gauss", 50)), ("Gaussian sd 80", ("gauss", 80)),
          ("Gaussian sd 110", ("gauss", 110)), ("Salt & pepper 10%", ("sp", 0.10)),
          ("Salt & pepper 20%", ("sp", 0.20)), ("Salt & pepper 35%", ("sp", 0.35))]
filters = ["none", "median3", "median5", "gauss", "glpf"]
noise_tab = np.zeros((len(noises), len(filters)))
for i, (nn, spec) in enumerate(noises):
    for j, flt in enumerate(filters):
        noise_tab[i, j] = det_f1(run_all(TEST_SUB, dict(BEST, restore=flt), spec=spec, want_feats=False))
    log(f"{nn:18s} " + "  ".join(f"{filters[j]} {noise_tab[i, j]:.3f}" for j in range(len(filters))))
with open(os.path.join(OUT_DIR, "E6_noise.csv"), "w") as fh:
    fh.write("noise," + ",".join(filters) + "\n")
    for i, (nn, _) in enumerate(noises):
        fh.write(nn + "," + ",".join(f"{v:.4f}" for v in noise_tab[i]) + "\n")
fig, ax = plt.subplots(figsize=(11, 3.8))
wbar = 0.16
for j, flt in enumerate(filters):
    ax.bar(np.arange(len(noises)) + (j - 2) * wbar, noise_tab[:, j], wbar, label=flt)
ax.set_xticks(range(len(noises))); ax.set_xticklabels([n.replace(" sd", "\nsd").replace(" & pepper", " & pepper\n") for n, _ in noises], fontsize=9); ax.set_ylabel("detection F1")
ax.set_ylim(0, 1); ax.legend(ncol=5, fontsize=8, loc="lower left"); ax.set_title("Restoration filter vs. noise model")
savefig("E6_noise_restoration.png")
it = TEST_SUB[0]; im0 = cv2.imread(it["test"], 0)
show = [(im0[200:360, 200:360], "clean")]
for nn, spec in [noises[3], noises[6]]:
    d = degrade(im0, spec)
    show += [(d[200:360, 200:360], nn), (cv2.medianBlur(d, 5)[200:360, 200:360], nn + " + median 5")]
fig, ax = plt.subplots(1, 5, figsize=(14, 3))
for a, (im, tt) in zip(ax, show):
    a.imshow(im, cmap="gray", vmin=0, vmax=255); a.set_title(tt, fontsize=9); a.axis("off")
savefig("E6_noise_examples.png")

# ---- E7: thresholding under non-uniform illumination ------------------------
log("\n" + "=" * 78 + f"\nE7: GLOBAL vs CLUSTERING vs LOCAL THRESHOLDING ({len(TEST_THR)} test pairs)\n" + "=" * 78)
methods = ["fixed", "otsu", "kmeans", "meanshift", "adaptive", "sauvola", "tile_otsu"]
def mask_iou(it, method, spec):
    clean = binarize(cv2.medianBlur(cv2.imread(it["test"], 0), 3), "otsu")[0]
    img = cv2.medianBlur(degrade(cv2.imread(it["test"], 0), spec), 3)
    m = binarize(img, method)[0]
    inter = (m & clean).sum(); uni = (m | clean).sum()
    return inter / max(uni, 1)
thr_rows = []
for cond, spec in [("uniform", None), ("ramp, strength 0.5", ("illum", 0.5)), ("ramp, strength 1.0", ("illum", 1.0))]:
    for mth in methods:
        miou = np.mean(Parallel(n_jobs=N_JOBS)(delayed(mask_iou)(it, mth, spec) for it in TEST_THR))
        f = det_f1(run_all(TEST_THR, dict(BEST, thr=mth), spec=spec, want_feats=False))
        thr_rows.append((cond, mth, miou, f))
        log(f"{cond:20s} {mth:10s} copper-mask IoU vs clean {miou:.3f}   detection F1 {f:.3f}")
with open(os.path.join(OUT_DIR, "E7_thresholding.csv"), "w") as fh:
    fh.write("condition,method,mask_IoU,F1\n")
    for r_ in thr_rows:
        fh.write(f"{r_[0]},{r_[1]},{r_[2]:.4f},{r_[3]:.4f}\n")
im0 = cv2.medianBlur(degrade(cv2.imread(TEST_THR[0]["test"], 0), ("illum", 1.0)), 3)
fig, ax = plt.subplots(2, 4, figsize=(14, 7.4))
ax = ax.ravel(); ax[0].imshow(im0, cmap="gray", vmin=0, vmax=255); ax[0].set_title("Degraded input (ramp 1.0)"); ax[0].axis("off")
for a, mth in zip(ax[1:], methods):
    a.imshow(binarize(im0, mth)[0], cmap="gray_r"); a.set_title(mth); a.axis("off")
savefig("E7_thresholding_examples.png")

# ---- E8: compression ----------------------------------------------------------
log("\n" + "=" * 78 + f"\nE8: IMAGE COMPRESSION ({len(TEST_SUB)} test pairs)\n" + "=" * 78)
def huffman_lengths(freq):
    heap = [[w, [s, 0]] for s, w in freq.items()]
    if len(heap) == 1:
        return {heap[0][1][0]: 1}
    heapq.heapify(heap)
    while len(heap) > 1:
        lo = heapq.heappop(heap); hi = heapq.heappop(heap)
        for pair in lo[1:]: pair[1] += 1
        for pair in hi[1:]: pair[1] += 1
        heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])
    return {s: l for s, l in heap[0][1:]}

def run_lengths(mask):
    runs = []
    for row in mask:
        d = np.flatnonzero(np.diff(np.concatenate([[row[0] ^ 1], row, [row[-1] ^ 1]])))
        runs.extend(np.diff(d).tolist())
    return runs

# (a) lossless: run-length + Huffman coding of the binarized test images
bits_rle_huff, bits_raw1, H_all, L_all, png_bits = 0, 0, [], [], 0
for it in TEST_SUB:
    m = binarize(cv2.medianBlur(cv2.imread(it["test"], 0), 3), "otsu")[0]
    runs = run_lengths(m)
    freq = collections.Counter(runs)
    lens = huffman_lengths(freq)
    n = sum(freq.values())
    p = np.array([freq[s] / n for s in freq])
    H_all.append(-(p * np.log2(p)).sum())
    L_all.append(sum(freq[s] * lens[s] for s in freq) / n)
    bits_rle_huff += sum(freq[s] * lens[s] for s in freq)
    bits_raw1 += m.size
    png_bits += len(cv2.imencode(".png", m * 255)[1]) * 8
gray_bits = bits_raw1 * 8
jpg_bits = sum(os.path.getsize(it["test"]) * 8 for it in TEST_SUB)
log(f"Run-length symbols: mean entropy {np.mean(H_all):.3f} bits/run, Huffman mean code length {np.mean(L_all):.3f} bits/run "
    f"(coding efficiency {np.mean(H_all) / np.mean(L_all) * 100:.1f}%)")
log(f"Storage per image (bits per pixel): 8-bit grey {8:.3f} | original JPEG {jpg_bits / bits_raw1:.3f} | "
    f"binary 1 bpp {1:.3f} | binary PNG {png_bits / bits_raw1:.4f} | RLE + Huffman {bits_rle_huff / bits_raw1:.4f}")
log(f"Compression ratio vs 8-bit grey: JPEG {gray_bits / jpg_bits:.1f}:1, binary PNG {gray_bits / png_bits:.1f}:1, "
    f"RLE + Huffman {gray_bits / bits_rle_huff:.1f}:1")
# (b) lossy: JPEG quality vs detection F1
jpeg_rows = []
for q in [95, 75, 50, 30, 15, 5]:
    res = run_all(TEST_SUB, BEST, spec=("jpeg", q), want_feats=False)
    bpp, psnr = [], []
    for it in TEST_SUB[:50]:
        im = cv2.imread(it["test"], 0); ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])
        bpp.append(len(buf) * 8 / im.size); psnr.append(cv2.PSNR(im, cv2.imdecode(buf, 0)))
    jpeg_rows.append((q, np.mean(bpp), np.mean(psnr), det_f1(res)))
    log(f"JPEG quality {q:3d}: {np.mean(bpp):.3f} bpp (ratio {8 / np.mean(bpp):5.1f}:1), PSNR {np.mean(psnr):5.2f} dB, detection F1 {jpeg_rows[-1][3]:.3f}")
J = np.array(jpeg_rows)
np.savetxt(os.path.join(OUT_DIR, "E8_jpeg.csv"), J, delimiter=",", header="quality,bpp,PSNR_dB,F1", comments="", fmt="%.4f")
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(J[:, 1], J[:, 3], "o-")
for q, b, _, f in jpeg_rows:
    ax.annotate(f"Q{int(q)}", (b, f), textcoords="offset points", xytext=(4, -10), fontsize=8)
ax.set_xlabel("bits per pixel (re-compressed test image)"); ax.set_ylabel("detection F1"); ax.set_ylim(0, 1); ax.grid(alpha=.3)
ax.set_title("Lossy compression vs inspection accuracy")
savefig("E8_jpeg_tradeoff.png")

# ---- E9: runtime -----------------------------------------------------------
log("\n" + "=" * 78 + "\nE9: RUNTIME PER IMAGE PAIR (single CPU core, 100 test pairs)\n" + "=" * 78)
stage_t = collections.defaultdict(list); tot = []
for it in TEST[:100]:
    a = time.perf_counter(); R = analyze(it, BEST); tot.append(time.perf_counter() - a)
    for k, v in R["times"].items(): stage_t[k].append(v)
rf_t = time.perf_counter(); models["Random forest"].predict(Xte); rf_t = (time.perf_counter() - rf_t) / len(TEST)
for k, v in stage_t.items():
    log(f"  {k:10s}: {np.mean(v) * 1000:7.2f} ms")
log(f"  classify  : {rf_t * 1000:7.2f} ms (random forest, per image)")
log(f"Total: {np.mean(tot) * 1000:.1f} ms per pair  ->  {1 / np.mean(tot):.1f} pairs/s on one core "
    f"(CPU: {os.cpu_count()} logical cores available)")

log("\nAll outputs are in: " + OUT_DIR)
