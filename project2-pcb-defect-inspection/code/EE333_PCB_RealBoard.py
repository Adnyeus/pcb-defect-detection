# =============================================================================
# EE-333 Digital Image Processing - Course Project (extension)
# Applying the DeepPCB-trained inspection pipeline to a real, home-made board
# Ebad Naeem, DE-45 Mechatronics, Syndicate C, CMS 461653
#
# Inputs : Altium Gerber + Excellon drill files (golden template)
#          one phone photo of each side of the etched board
# Method : Gerber rendering -> board detection -> perspective correction
#          -> orientation search -> ECC homography refinement
#          -> HSV colour segmentation of copper -> morphological tolerance
#          comparison (same functions as EE333_PCB_Inspection.py)
#          -> features -> random forest trained on DeepPCB
#          + a net-connectivity check (shorts / opens between conductors)
#
# Usage  : put this file next to EE333_PCB_Inspection.py and run
#            python EE333_PCB_RealBoard.py --gerbers "<Gerber folder>" \
#                   --top Top_Layer.jpeg --bottom Bottom_Layer.jpeg
#          The first run trains the random forest on DeepPCB (about 1 min) and
#          saves it as rf_deeppcb.joblib; later runs load it.
# Outputs: figures, detections CSV and console log in ./realboard_outputs
# =============================================================================

import os, re, sys, glob, argparse, time
import numpy as np
import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--gerbers", required=True, help="folder with the .GTL/.GBL/.GM and drill .TXT files")
ap.add_argument("--top", required=True, help="photo of the top (component) side")
ap.add_argument("--bottom", required=True, help="photo of the bottom side")
ap.add_argument("--board-mm", type=float, default=None, help="board size in mm (default: read from the .GM outline)")
ap.add_argument("--ppmm", type=int, default=20, help="processing resolution, pixels per mm")
ap.add_argument("--tol-mm", type=float, default=0.25, help="tolerance band radius in mm")
ap.add_argument("--model", default=os.path.join(HERE, "rf_deeppcb.joblib"))
ap.add_argument("--out", default=os.path.join(HERE, "realboard_outputs"))
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# ---- reuse every definition of the main project script (functions only) -------
main_src = open(os.path.join(HERE, "EE333_PCB_Inspection.py"), encoding="utf-8").read()
main_src = main_src.split("# EXPERIMENTS")[0]
cwd = os.getcwd(); os.chdir(HERE)
exec(main_src)                      # defines binarize, segment_defects, blob_features, rule_classify, ...
os.chdir(cwd)

def log(*a):
    print(*a, flush=True)

def savefig(name):
    p = os.path.join(args.out, name); plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close(); log("Saved:", p)

# =============================================================================
# 1. Gerber / Excellon rendering (the golden template)
# =============================================================================
def gerber_units(txt):
    fs = re.search(r"%FSLAX(\d)(\d)Y\d\d\*%", txt)
    return 10 ** int(fs.group(2)) if fs else 1e4, ("%MOIN*%" in txt)

def board_size_mm(gm_path):
    txt = open(gm_path).read(); div, inch = gerber_units(txt)
    xs = [int(v) / div for v in re.findall(r"X(-?\d+)", txt)]; ys = [int(v) / div for v in re.findall(r"Y(-?\d+)", txt)]
    k = 25.4 if inch else 1.0
    return max(max(xs) - min(xs), max(ys) - min(ys)) * k

def render_gerber(path, ppmm, size_mm, ss=4):
    """RS-274X subset used by Altium: C/R apertures, D01 draws, D03 flashes,
    G36/G37 regions and LPD/LPC polarity. Returns a uint8 image, 255 = copper."""
    S = ppmm * ss; N = int(round(size_mm * S)); img = np.zeros((N, N), np.uint8)
    txt = open(path).read(); div, inch = gerber_units(txt); k = 25.4 if inch else 1.0
    apt = {int(m.group(1)): (m.group(2), float(m.group(3)) * k, float(m.group(4) or m.group(3)) * k)
           for m in re.finditer(r"%ADD(\d+)([CR]),([\d.]+)(?:X([\d.]+))?\*%", txt)}
    body = re.sub(r"%[^%]*%", lambda m: " LP" + m.group(0)[3] + " " if m.group(0).startswith("%LP") else " ", txt)
    P = lambda xm, ym: (int(round(xm * S)), int(round((size_mm - ym) * S)))
    cur = None; x = y = 0.0; pol = 255; region = False; pts = []
    for tok in re.split(r"[\*\s]+", body):
        if not tok or tok.startswith("G04"): continue
        if tok == "LPD": pol = 255; continue
        if tok == "LPC": pol = 0; continue
        if tok == "G36": region, pts = True, []; continue
        if tok == "G37":
            if len(pts) > 2: cv2.fillPoly(img, [np.array(pts, np.int32)], pol)
            region = False; pts = []; continue
        m = re.match(r"^(?:G0[123])?(?:X(-?\d+))?(?:Y(-?\d+))?(D0?\d+)?$", tok)
        if not m: continue
        nx = int(m.group(1)) / div * k if m.group(1) else x
        ny = int(m.group(2)) / div * k if m.group(2) else y
        d = m.group(3)
        if d and int(d[1:]) >= 10: cur = int(d[1:]); continue
        dc = int(d[1:]) if d else 1
        if region:
            if dc == 2 and len(pts) > 2:                     # a new contour starts: fill the finished one
                cv2.fillPoly(img, [np.array(pts, np.int32)], pol); pts = []
            pts.append(P(nx, ny))
        elif dc == 1 and cur in apt:
            w = apt[cur][1]; r = max(1, int(round(w * S / 2)))
            cv2.line(img, P(x, y), P(nx, ny), pol, max(1, int(round(w * S))))
            cv2.circle(img, P(x, y), r, pol, -1); cv2.circle(img, P(nx, ny), r, pol, -1)
        elif dc == 3 and cur in apt:
            t, w, h = apt[cur]; cx, cy = P(nx, ny)
            if t == "C": cv2.circle(img, (cx, cy), int(round(w * S / 2)), pol, -1)
            else:
                a, b = int(round(w * S / 2)), int(round(h * S / 2))
                cv2.rectangle(img, (cx - a, cy - b), (cx + a, cy + b), pol, -1)
        x, y = nx, ny
    return cv2.resize(img, (int(round(size_mm * ppmm)),) * 2, interpolation=cv2.INTER_AREA)

def render_drills(paths, ppmm, size_mm, ss=4):
    S = ppmm * ss; N = int(round(size_mm * S)); img = np.zeros((N, N), np.uint8)
    for path in paths:
        txt = open(path).read(); inch = "INCH" in txt; k = 25.4 if inch else 1.0
        fmt = re.search(r"FILE_FORMAT=(\d):(\d)", txt); div = 10 ** int(fmt.group(2)) if fmt else 1e4
        tools, cur, x, y = {}, None, 0.0, 0.0
        for line in txt.splitlines():
            line = line.strip()
            m = re.match(r"^T(\d+)\S*C([\d.]+)", line)
            if m: tools[int(m.group(1))] = float(m.group(2)) * k; continue
            m = re.match(r"^T(\d+)$", line)
            if m: cur = int(m.group(1)); continue
            m = re.match(r"^(?:X(-?\d+))?(?:Y(-?\d+))?$", line)
            if m and (m.group(1) or m.group(2)) and cur in tools:
                if m.group(1): x = int(m.group(1)) / div * k
                if m.group(2): y = int(m.group(2)) / div * k
                cv2.circle(img, (int(round(x * S)), int(round((size_mm - y) * S))), int(round(tools[cur] * S / 2)), 255, -1)
    return cv2.resize(img, (int(round(size_mm * ppmm)),) * 2, interpolation=cv2.INTER_AREA)

# =============================================================================
# 2. Photo geometry: board detection, perspective correction, orientation, ECC
# =============================================================================
def board_corners(bgr):
    """The board is the largest non-background region; the background (blue mat)
    is removed in HSV. Returns the 4 corners TL, TR, BR, BL."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s = hsv[..., 0].astype(int), hsv[..., 1].astype(int)
    bg_h = int(np.median(np.concatenate([h[:20].ravel(), h[-20:].ravel()])))     # mat colour from image edges
    bg = (np.abs(h - bg_h) < 12) & (s > 60)
    m = cv2.morphologyEx((~bg).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    peri = cv2.arcLength(c, True)
    for eps in np.linspace(0.01, 0.1, 30):
        a = cv2.approxPolyDP(c, eps * peri, True)
        if len(a) == 4: break
    else:
        a = cv2.boxPoints(cv2.minAreaRect(c))
    p = np.asarray(a, np.float32).reshape(-1, 2); s_, d_ = p.sum(1), p[:, 0] - p[:, 1]
    return np.array([p[s_.argmin()], p[d_.argmax()], p[s_.argmax()], p[d_.argmin()]], np.float32)

def warp_board(bgr, corners, N):
    H = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [N - 1, 0], [N - 1, N - 1], [0, N - 1]]))
    return cv2.warpPerspective(bgr, H, (N, N), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def substrate_mask(bgr):
    """Colour segmentation: bare FR-4 is yellow-green (hue 22-60 on OpenCV's 0-180 scale)
    and saturated; copper, oxidation and stains are pink/brown (hue < 22) or unsaturated."""
    hsv = cv2.cvtColor(cv2.medianBlur(bgr, 5), cv2.COLOR_BGR2HSV)
    return (hsv[..., 0] >= 22) & (hsv[..., 0] <= 60) & (hsv[..., 1] > 40)

def orient(a, flip, k):
    return np.ascontiguousarray(np.rot90(np.fliplr(a) if flip else a, k))

def best_orientation(gap_photo, copper_tmpl):
    best = None
    for flip in (0, 1):
        for k in range(4):
            g = ~orient(copper_tmpl, flip, k)
            iou = (gap_photo & g).sum() / max((gap_photo | g).sum(), 1)
            if best is None or iou > best[0]: best = (iou, flip, k)
    return best

def ecc_refine(photo_feat, tmpl_feat):
    """Coarse-to-fine ECC (enhanced correlation coefficient) homography."""
    Hm = np.eye(3, dtype=np.float32)
    for sig in (6, 3, 1.5):
        a = cv2.GaussianBlur(tmpl_feat.astype(np.float32), (0, 0), sig)
        b = cv2.GaussianBlur(photo_feat.astype(np.float32), (0, 0), sig)
        try:
            _, Hm = cv2.findTransformECC(a, b, Hm, cv2.MOTION_HOMOGRAPHY,
                                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), None, 5)
        except cv2.error:
            log("  ECC did not converge at sigma", sig, "- keeping the previous estimate"); break
    return Hm

# =============================================================================
# 3. Connectivity check (net-level shorts and opens)
# =============================================================================
def connectivity_check(Ct, Cr, valid, min_px, noise_r, gap_r, min_bridge):
    """Net-level check that is insensitive to edge width.
       Short: a photo copper piece covers two or more template conductors (one event is reported per
              extra conductor, at that conductor). Bridges thinner than noise_r are removed first by an
              opening, so one noisy pixel row across a gap does not count.
       Open : a template conductor is covered by two or more separate photo pieces. Cuts thinner than
              noise_r are filled first by a closing."""
    se = disk(noise_r)
    Cs = cv2.morphologyEx(Ct, cv2.MORPH_OPEN, se); Co = cv2.morphologyEx(Ct, cv2.MORPH_CLOSE, se)
    nt, Lt = cv2.connectedComponents((Cr & valid).astype(np.uint8), connectivity=8)
    def overlaps(Lp):
        both = (Lt > 0) & (Lp > 0)
        u, c = np.unique(np.stack([Lp[both], Lt[both]], 1), axis=0, return_counts=True)
        return u[c >= min_px], c[c >= min_px]
    _, Lps = cv2.connectedComponents((Cs & valid).astype(np.uint8), connectivity=8)
    _, Lpo = cv2.connectedComponents((Co & valid).astype(np.uint8), connectivity=8)
    shorts, opens = [], []
    u, c = overlaps(Lps)
    for p in np.unique(u[:, 0]):
        sel = u[:, 0] == p
        if sel.sum() < 2: continue
        ts, cs = u[sel, 1], c[sel]
        main = ts[np.argmax(cs)]                       # the conductor this piece mostly belongs to
        piece = Lps == p
        for t in ts:
            if t == main: continue
            # bridge = photo copper lying in the design gap between conductor t and the main conductor
            gap = cv2.dilate((Lt == t).astype(np.uint8), disk(gap_r)) & cv2.dilate((Lt == main).astype(np.uint8), disk(gap_r)) & (Cr == 0)
            bridge = piece & (gap > 0)
            frac = bridge.sum() / max(int((gap > 0).sum()), 1)       # share of the design gap that is copper
            if bridge.sum() >= min_bridge:
                shorts.append((bridge, int(t), int(main), int(bridge.sum()), float(frac)))
    u, c = overlaps(Lpo)
    for t in np.unique(u[:, 1]):
        sel = u[:, 1] == t
        if sel.sum() >= 2: opens.append(((Lt == t) & (Co == 0) & valid, int(t), int(sel.sum())))
    return shorts, opens

def locate(mask):
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n < 2: return None
    i = 1 + int(np.argmax(st[1:, 4])); x, y, w, h, a = st[i]
    return [int(x), int(y), int(x + w), int(y + h)]

# =============================================================================
# 4. Random forest trained on DeepPCB (trained once, then loaded)
# =============================================================================
if os.path.exists(args.model):
    pack = joblib.load(args.model); rf = pack["model"]; log("Loaded classifier:", args.model)
else:
    log("Training the random forest on DeepPCB train/val (first run only) ...")
    t0 = time.perf_counter()
    P_train = dict(BASE, r=2, amin=10)
    Xtr, ytr, _ = collect_xy(run_all(TRAIN, P_train))
    rf = RandomForestClassifier(400, random_state=SEED, n_jobs=N_JOBS, class_weight="balanced_subsample").fit(Xtr, ytr)
    joblib.dump(dict(model=rf, features=FEATURES, params=P_train), args.model)
    log(f"Trained on {len(ytr)} candidates in {time.perf_counter() - t0:.0f} s; saved {args.model}")

# =============================================================================
# 5. Run both sides
# =============================================================================
G = args.gerbers
f1 = lambda pat: (glob.glob(os.path.join(G, pat)) or [None])[0]
gm = f1("*.GM") or f1("*.GKO") or f1("*.GM1")
SIZE = args.board_mm or board_size_mm(gm)
PP = args.ppmm; N = int(round(SIZE * PP))
drills = render_drills(glob.glob(os.path.join(G, "*.TXT")) + glob.glob(os.path.join(G, "*.DRL")), PP, SIZE) > 127
log(f"\nBoard size {SIZE:.1f} mm, processing at {PP} px/mm ({N} x {N} px); tolerance {args.tol_mm} mm")

CLASS = {0: "false alarm", **CLASS_NAMES}
BRIDGE_MM2 = 0.3            # minimum copper area (mm^2) crossing a design gap to report a short
STRONG_FRAC = 0.7          # share of the gap filled with copper above which the gap is called "not etched"
COLORS = {1: (255, 64, 64), 2: (255, 0, 255), 3: (255, 160, 0), 4: (0, 200, 255), 5: (0, 140, 255), 6: (160, 90, 255)}
rows = []; vis_align, vis_seg, vis_det = [], [], []
for side, layer_pat, photo in [("top", "*.GTL", args.top), ("bottom", "*.GBL", args.bottom)]:
    log("\n" + "=" * 78 + f"\n{side.upper()} SIDE  ({os.path.basename(photo)} vs {os.path.basename(f1(layer_pat))})\n" + "=" * 78)
    tmpl = render_gerber(f1(layer_pat), PP, SIZE) > 127
    bgr = cv2.imread(photo)
    if bgr is None:
        sys.exit(f"Could not read the photo '{photo}'. Check the file name, extension and folder "
                 f"(current folder: {os.getcwd()}).")
    corners = board_corners(bgr)
    px_per_mm_photo = np.mean([np.linalg.norm(corners[i] - corners[(i + 1) % 4]) for i in range(4)]) / SIZE
    log(f"Photo {bgr.shape[1]} x {bgr.shape[0]} px; board found, native resolution {px_per_mm_photo:.1f} px/mm")
    w = warp_board(bgr, corners, N)
    gap0 = substrate_mask(w)
    iou, flip, k = best_orientation(gap0, tmpl)
    log(f"Orientation: {'mirrored, ' if flip else ''}rotated {90 * k} deg (gap IoU {iou:.3f} after corner warp)")
    T, D = orient(tmpl, flip, k), orient(drills, flip, k)
    sat = cv2.cvtColor(w, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32)
    sat = np.clip((sat - sat.min()) / (np.percentile(sat, 99.5) - sat.min() + 1e-6), 0, 1)
    H = ecc_refine(sat, (~T).astype(np.float32))
    w = cv2.warpPerspective(w, H, (N, N), flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    sub = substrate_mask(w)
    iou2 = (sub & ~T).sum() / max((sub | ~T).sum(), 1)
    log(f"Gap IoU after ECC homography refinement: {iou2:.3f}")

    # copper masks (holes are neither copper nor substrate)
    Dd = cv2.dilate(D.astype(np.uint8), disk(max(1, PP // 8))) > 0
    Ct = (~sub & ~Dd).astype(np.uint8); Cr = (T & ~Dd).astype(np.uint8)
    border = int(round(1.5 * PP)); valid = np.zeros_like(Ct, bool)
    vb = int(round(2.5 * PP)); valid[vb:-vb, vb:-vb] = True      # board edges are hand-cut: ignore a 2.5 mm band

    # (a) tolerance comparison + features + classifier (same functions as the main project)
    P = dict(BASE, r=max(1, int(round(args.tol_mm * PP))), amin=int(round(0.15 * PP * PP)), border=border,
             open_k=3, close_k=5, box_min=int(round(1.7 * PP)), box_pad=int(round(0.4 * PP)))
    m, extra, miss = segment_defects(Ct, Cr, P)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    edge = cv2.Canny((Cr * 255).astype(np.uint8), 50, 150)
    edist = cv2.distanceTransform((edge == 0).astype(np.uint8), cv2.DIST_L2, 3)
    g_t = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY); g_r = (255 - Cr * 200).astype(np.uint8)   # grey proxies
    cands = [i for i in range(1, n) if st[i, 4] >= P["amin"]]
    X = np.array([blob_features(lab, i, st, extra, Ct, Cr, g_t, g_r, edist) for i in cands]) if cands else np.zeros((0, len(FEATURES)))
    pred = rf.predict(X) if len(X) else np.array([], int)
    prob = rf.predict_proba(X).max(1) if len(X) else np.array([])
    rules = [rule_classify(f) for f in X]
    log(f"Tolerance comparison: {len(cands)} candidate regions; random forest keeps {(pred != 0).sum()} as defects "
        f"and rejects {(pred == 0).sum()} as false alarms")
    for c in sorted(CLASS_NAMES):
        log(f"   {CLASS_NAMES[c]:10s}: random forest {(pred == c).sum():3d} | rules {sum(r == c for r in rules):3d}")
    for i, c, pr, rl in zip(cands, pred, prob, rules):
        x, y, ww, hh, a = st[i]
        rows.append([side, "classifier", int(x / PP * 100) / 100, int(y / PP * 100) / 100, round(ww / PP, 2), round(hh / PP, 2),
                     round(a / PP / PP, 3), CLASS[int(c)], round(float(pr), 2), CLASS[int(rl)]])

    # (b) net-level connectivity check
    shorts, opens = connectivity_check(Ct, Cr, valid, min_px=int(0.5 * PP * PP), noise_r=max(1, int(round(0.15 * PP))),
                                       gap_r=int(round(0.6 * PP)), min_bridge=int(round(BRIDGE_MM2 * PP * PP)))
    ns = sum(f >= STRONG_FRAC for *_, f in shorts)
    log(f"Connectivity check: {ns} short(s) with the gap not etched, {len(shorts) - ns} possible short(s) "
        f"with the gap partly etched, {len(opens)} possible open(s)")
    conn_boxes = []
    for region, t, main, area, frac in shorts:
        b = locate(region)
        grade = "short (gap not etched)" if frac >= STRONG_FRAC else "possible short (gap partly etched)"
        conn_boxes.append(("short" if frac >= STRONG_FRAC else "possible", b))
        rows.append([side, "connectivity", round(b[0] / PP, 2), round(b[1] / PP, 2), round((b[2] - b[0]) / PP, 2),
                     round((b[3] - b[1]) / PP, 2), round(area / PP / PP, 2), grade, round(frac, 2),
                     f"conductor {t} merged with conductor {main}"])
    for region, t, k_ in opens:
        b = locate(region)
        if b is None: continue
        conn_boxes.append(("open", b)); rows.append([side, "connectivity", round(b[0] / PP, 2), round(b[1] / PP, 2),
                          round((b[2] - b[0]) / PP, 2), round((b[3] - b[1]) / PP, 2), "", "open", "",
                          f"conductor {t} split into {k_} pieces"])
    for kind, b in conn_boxes:
        log(f"   {kind:8s} at x = {b[0] / PP:5.1f} mm, y = {b[1] / PP:5.1f} mm (corrected photo, from its top-left corner)")

    # figures
    rgb = cv2.cvtColor(w, cv2.COLOR_BGR2RGB)
    ov = rgb.copy(); ov[cv2.morphologyEx(T.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0] = (255, 0, 0)
    vis_align.append((ov, f"{side}: template edges (red) on corrected photo"))
    vis_seg.append((rgb, Ct, Cr, side))
    det = rgb.copy()
    for i, c in zip(cands, pred):
        if c == 0: continue
        x, y, ww, hh, a = st[i]; pad = P["box_pad"]
        cv2.rectangle(det, (x - pad, y - pad), (x + ww + pad, y + hh + pad), COLORS[int(c)], 3)
    for kind, b in conn_boxes:
        cx, cy = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
        col = {"short": (255, 0, 0), "possible": (255, 150, 0), "open": (0, 0, 255)}[kind]
        cv2.circle(det, (cx, cy), int(1.6 * PP), col, 5)
    vis_det.append((det, side))

# ---- figures ---------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(14, 7.2))
for a, (im, tt) in zip(ax, vis_align):
    a.imshow(im); a.set_title(tt); a.axis("off")
savefig("R1_alignment.png")
fig, ax = plt.subplots(2, 3, figsize=(14, 9.6))
for r, (rgb, Ct, Cr, side) in enumerate(vis_seg):
    for a, (im, tt) in zip(ax[r], [(rgb, f"{side}: corrected photo"), (Ct, "copper from HSV segmentation"), (Cr, "golden template (Gerber - drills)")]):
        a.imshow(im, cmap=None if im.ndim == 3 else "gray"); a.set_title(tt); a.axis("off")
savefig("R2_segmentation.png")
fig, ax = plt.subplots(1, 2, figsize=(15, 8.2))
for a, (im, side) in zip(ax, vis_det):
    a.imshow(im); a.set_title(f"{side}: classifier boxes and connectivity circles"); a.axis("off")
handles = [plt.Line2D([], [], color=np.array(COLORS[c]) / 255, lw=3, label=CLASS_NAMES[c]) for c in sorted(CLASS_NAMES)]
handles += [plt.Line2D([], [], color="r", marker="o", lw=0, mfc="none", ms=12, mew=2, label="short, gap not etched"),
            plt.Line2D([], [], color=(1, .59, 0), marker="o", lw=0, mfc="none", ms=12, mew=2, label="possible short"),
            plt.Line2D([], [], color="b", marker="o", lw=0, mfc="none", ms=12, mew=2, label="possible open")]
fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, frameon=False)
savefig("R3_detections.png")

with open(os.path.join(args.out, "realboard_detections.csv"), "w") as fh:
    fh.write("side,method,x_mm,y_mm,w_mm,h_mm,area_mm2,label,rf_confidence_or_gap_fraction,rule_label_or_note\n")
    for r in rows: fh.write(",".join(str(v) for v in r) + "\n")
log("\nSaved:", os.path.join(args.out, "realboard_detections.csv"))
log("All outputs are in:", args.out)
