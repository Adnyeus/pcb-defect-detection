# ============================================================
# EE-333 Digital Image Processing — Project (EXTRA EXPERIMENTS)
# Efficient Image Processing Techniques for Environmental
# Monitoring and Sustainability
# CMS ID: 461653   ->  XX = 46, YY = 16, ZZ = 53
#
# Companion to the main script. Four additions:
#   A. Kernel-size sweep on the SAME backend (GPU on Kaggle):
#      crossover kernel size + empirical complexity exponents
#   B. Measured GPU energy (NVML) for the key filtering cases
#   C. Noise-reduction study: PSNR/SSIM vs D0 on synthetic noise,
#      and measured noise amplification of the high-pass filter
#   D. Two extra implementations in the sweep (A):
#      separable spatial filter (two 1-D passes) and padded FFT
#
# Kaggle-ready, CUDA (CuPy) with CPU fallback. Part B needs a CUDA
# GPU and the pynvml package; it is skipped (with a message) if
# either is unavailable. Saves figures + a CSV to /kaggle/working/outputs/
# ============================================================

import os
import time
import csv
import numpy as np
import matplotlib.pyplot as plt

from skimage import io as skio
from skimage import color, transform
from skimage.metrics import structural_similarity as ssim_fn
from skimage.metrics import peak_signal_noise_ratio as psnr_fn

OUT_DIR = "/kaggle/working/outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# 1. Backend detection: CuPy (GPU) if available, else NumPy
# ------------------------------------------------------------
USE_GPU = False
GPU_NAME = "n/a (CPU)"
cp = None
cnd = None
try:
    import cupy as cp
    import cupyx.scipy.ndimage as cnd
    _ = cp.zeros(1)
    cp.cuda.Stream.null.synchronize()
    GPU_NAME = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    print("CUDA GPU detected:", GPU_NAME)
    USE_GPU = True
except Exception as e:
    print("CUDA/CuPy not available -> using CPU:", repr(e))

if USE_GPU:
    xp = cp
    ndi = cnd
    DTYPE = cp.float32
else:
    import scipy.ndimage as ndi
    xp = np
    DTYPE = np.float64

print("Backend       :", "GPU (CuPy)" if USE_GPU else "CPU (NumPy/SciPy)")
print("Working dtype :", DTYPE)

# ------------------------------------------------------------
# 2. Helpers
# ------------------------------------------------------------
def sync():
    if USE_GPU:
        cp.cuda.Stream.null.synchronize()

def to_np(a):
    return cp.asnumpy(a) if USE_GPU else np.asarray(a)

def timed_min(fn, repeats=3, warmup=1):
    """Minimum wall time (s) of `repeats` runs after `warmup` untimed runs; GPU-synchronised."""
    for _ in range(warmup):
        fn()
    sync()
    best = float("inf")
    out = None
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        out = fn()
        sync()
        best = min(best, time.perf_counter() - t0)
    return out, best

def save_fig(name):
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print("Saved:", path)

def mse_of(x, y, c=0):
    if c:
        x, y = x[c:-c, c:-c], y[c:-c, c:-c]
    return float(np.mean((x - y) ** 2))

# ------------------------------------------------------------
# 3. Parameters and image (same as the main script)
# ------------------------------------------------------------
CMS = "461653"
XX = int(CMS[0:2]) or 10     # 46
YY = int(CMS[2:4]) or 10     # 16
ZZ = int(CMS[4:6]) or 10     # 53
sigma       = 5
sigma_large = ZZ if ZZ >= sigma else 25

IMG_PATH = "/kaggle/input/datasets/ebadnaeem/cameraman/cameraman.tif"
img_u8 = skio.imread(IMG_PATH)
if img_u8.ndim == 3:
    img_u8 = color.rgb2gray(img_u8)
if img_u8.shape != (256, 256):
    img_u8 = transform.resize(img_u8, (256, 256), preserve_range=True)
if img_u8.max() <= 1.0:
    img_u8 = img_u8 * 255.0
img_np = img_u8.astype(np.float64)
img    = xp.asarray(img_np, dtype=DTYPE)
M, N   = img_np.shape
print("Image shape :", img_np.shape)

def kernel_1d(s):
    r = int(np.ceil(3 * s))
    ax = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-ax**2 / (2 * s**2))
    g /= g.sum()
    return xp.asarray(g, dtype=DTYPE), 2 * r + 1

def kernel_2d(s):
    """Normalised 2-D Gaussian = outer product of the normalised 1-D kernel with itself."""
    g1, k = kernel_1d(s)
    return g1[:, None] * g1[None, :], k

def lpf_H(shape, D0):
    M_, N_ = shape
    u = xp.arange(M_) - M_ // 2
    v = xp.arange(N_) - N_ // 2
    V, U = xp.meshgrid(v, u)
    D2 = U.astype(DTYPE)**2 + V.astype(DTYPE)**2
    return xp.exp(-D2 / (2 * D0**2)).astype(DTYPE)

def freq_filter(im, H):
    F = xp.fft.fftshift(xp.fft.fft2(im))
    out = xp.real(xp.fft.ifft2(xp.fft.ifftshift(F * H)))
    return out.astype(DTYPE)

def next_fast_len(n):
    """Smallest integer >= n whose only prime factors are 2, 3, 5 (fast FFT sizes)."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1

def freq_filter_padded(im, Hp, Mp):
    """Symmetric-pad to Mp x Mp, FFT-filter with Hp, crop back (the 'fair' linear-convolution version)."""
    extra = Mp - M
    pb = extra // 2
    pa = extra - pb
    padded = xp.pad(im, ((pb, pa), (pb, pa)), mode="symmetric")
    out = freq_filter(padded, Hp)
    return out[pb:pb + M, pb:pb + N]

def spatial_2d(im, g2):
    return ndi.convolve(im, g2, mode="reflect")

def spatial_sep(im, g1):
    return ndi.convolve1d(ndi.convolve1d(im, g1, axis=0, mode="reflect"), g1, axis=1, mode="reflect")

# ============================================================
# PART A + D : kernel-size sweep (spatial 2-D, separable, FFT, padded FFT)
# ============================================================
print("\n" + "=" * 78)
print("PART A + D : KERNEL-SIZE SWEEP  (min time over repeats, milliseconds)")
print("=" * 78)

SIGMAS = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25]
if USE_GPU:
    SIGMAS += [30, 40, sigma_large]          # large 2-D kernels are only practical on the GPU
SIGMAS = sorted(set(SIGMAS))

rows = []
print(f"{'sigma':>6} {'k':>4} {'spatial2D':>10} {'separable':>10} {'FFT':>8} {'FFT_pad':>8}"
      f" {'MSE_FFT':>9} {'MSE_pad':>9}   (MSE vs spatial 2-D, matched D0 = M/(2*pi*sigma))")
for s in SIGMAS:
    g1, k = kernel_1d(s)
    g2, _ = kernel_2d(s)
    D0m = M / (2 * np.pi * s)                     # FFT filter matched to spatial sigma
    Hu = lpf_H(img.shape, D0m)
    Mp = next_fast_len(M + k - 1)
    Hp = lpf_H((Mp, Mp), Mp / (2 * np.pi * s))

    reps2d = 3 if USE_GPU or k <= 61 else 2
    o2d, t2d = timed_min(lambda: spatial_2d(img, g2), repeats=reps2d, warmup=1)
    osep, tsep = timed_min(lambda: spatial_sep(img, g1), repeats=10, warmup=1)
    offt, tfft = timed_min(lambda: freq_filter(img, Hu), repeats=30, warmup=2)
    opad, tpad = timed_min(lambda: freq_filter_padded(img, Hp, Mp), repeats=30, warmup=2)

    ref = to_np(o2d).astype(np.float64)
    m_fft = mse_of(ref, to_np(offt).astype(np.float64))
    m_pad = mse_of(ref, to_np(opad).astype(np.float64))
    rows.append(dict(sigma=s, k=k, t_spatial2d_ms=t2d * 1e3, t_separable_ms=tsep * 1e3,
                     t_fft_ms=tfft * 1e3, t_fft_padded_ms=tpad * 1e3,
                     mse_fft_vs_spatial=m_fft, mse_padded_vs_spatial=m_pad, padded_size=Mp))
    print(f"{s:6} {k:4d} {t2d*1e3:10.3f} {tsep*1e3:10.3f} {tfft*1e3:8.3f} {tpad*1e3:8.3f}"
          f" {m_fft:9.4f} {m_pad:9.4f}")

with open(os.path.join(OUT_DIR, "extras_sweep.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

ks     = np.array([r["k"] for r in rows], dtype=float)
t_2d   = np.array([r["t_spatial2d_ms"] for r in rows])
t_sep  = np.array([r["t_separable_ms"] for r in rows])
t_fft  = np.array([r["t_fft_ms"] for r in rows])
t_pad  = np.array([r["t_fft_padded_ms"] for r in rows])

def crossover(t_slow, t_fast):
    """Smallest k from which `t_fast` stays below `t_slow` for every larger k in the sweep.
    Returns (k_before, k_from) bracket, or None."""
    idx = None
    for i in range(len(ks) - 1, -1, -1):
        if t_fast[i] < t_slow[i]:
            idx = i
        else:
            break
    if idx is None:
        return None
    return (int(ks[idx - 1]) if idx > 0 else None, int(ks[idx]))

def exponent(t, kmin=19):
    sel = ks >= kmin
    p, c = np.polyfit(np.log(ks[sel]), np.log(t[sel]), 1)
    pred = p * np.log(ks[sel]) + c
    ss_res = np.sum((np.log(t[sel]) - pred) ** 2)
    ss_tot = np.sum((np.log(t[sel]) - np.mean(np.log(t[sel]))) ** 2)
    return p, 1 - ss_res / ss_tot

print("\nCrossover kernel size (FFT stays faster from this k upward; bracket = (last k where it was slower, first k where it is faster)):")
for name, ts in (("2-D spatial", t_2d), ("separable spatial", t_sep)):
    print(f"  FFT (unpadded) vs {name:18s}: {crossover(ts, t_fft)}")
    print(f"  FFT (padded)   vs {name:18s}: {crossover(ts, t_pad)}")
print("\nEmpirical complexity: slope of log(time) vs log(k) over k >= 19 (theory: 2-D spatial 2, separable 1, FFT 0):")
for name, t in (("2-D spatial", t_2d), ("separable spatial", t_sep), ("FFT unpadded", t_fft), ("FFT padded", t_pad)):
    p, r2 = exponent(t)
    print(f"  {name:18s}: slope = {p:5.2f}   (R^2 = {r2:.3f})")

plt.figure(figsize=(7, 4.6))
plt.loglog(ks, t_2d,  "o-", label="Spatial 2-D (direct)")
plt.loglog(ks, t_sep, "^-", label="Spatial separable (2 x 1-D)")
plt.loglog(ks, t_fft, "s-", label="FFT, unpadded")
plt.loglog(ks, t_pad, "d-", label="FFT, symmetric-padded")
plt.xlabel("kernel size k (pixels)")
plt.ylabel("minimum time (ms)")
plt.title(f"Filtering time vs kernel size, 256x256  [{'GPU' if USE_GPU else 'CPU'}]")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
save_fig("extras_A_sweep_time.png")
plt.show()

# ============================================================
# PART B : measured GPU energy (NVML)
# ============================================================
print("\n" + "=" * 78)
print("PART B : MEASURED GPU ENERGY")
print("=" * 78)

ASSUMED_GRID_G_CO2_PER_KWH = 400.0    # ASSUMPTION - replace with a sourced value for your grid before quoting CO2
MIN_SECONDS = 3.0                      # each case is looped for >= this long so the counter has resolution

class EnergyMeter:
    """GPU energy via NVML: total-energy counter if supported, else integrated power polling."""
    def __init__(self):
        self.mode = None
        self.err = ""
        try:
            import pynvml
            self.nv = pynvml
            pynvml.nvmlInit()
            self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
            try:
                pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
                self.mode = "energy counter"
            except Exception:
                pynvml.nvmlDeviceGetPowerUsage(self.h)
                self.mode = "power polling (10 ms)"
        except Exception as e:
            self.err = repr(e)

    def measure(self, work, seconds):
        """Run work() repeatedly for ~`seconds`; return (joules, elapsed_s, n_calls)."""
        import threading
        nv, h = self.nv, self.h
        samples, stop = [], threading.Event()

        def poll():
            while not stop.is_set():
                samples.append((time.perf_counter(), nv.nvmlDeviceGetPowerUsage(h) / 1000.0))
                time.sleep(0.01)

        sync()
        n, t0 = 0, time.perf_counter()
        if self.mode == "energy counter":
            e0 = nv.nvmlDeviceGetTotalEnergyConsumption(h)
            while time.perf_counter() - t0 < seconds:
                work(); n += 1
            sync()
            elapsed = time.perf_counter() - t0
            joules = (nv.nvmlDeviceGetTotalEnergyConsumption(h) - e0) / 1000.0
        else:
            th = threading.Thread(target=poll, daemon=True); th.start()
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < seconds:
                work(); n += 1
            sync()
            elapsed = time.perf_counter() - t0
            stop.set(); th.join()
            joules = sum(0.5 * (p0 + p1) * (t1 - t0_) for (t0_, p0), (t1, p1) in zip(samples[:-1], samples[1:]))
        return joules, elapsed, n

meter = EnergyMeter() if USE_GPU else None
energy_rows = []
if meter is None or meter.mode is None:
    why = "no CUDA GPU (CPU run)" if meter is None else f"pynvml / NVML power reading unavailable: {meter.err}"
    print("Part B skipped:", why)
else:
    print(f"GPU: {GPU_NAME}   measurement mode: {meter.mode}   (each case looped for >= {MIN_SECONDS:.0f} s)")
    # idle baseline
    j_idle, t_idle, _ = meter.measure(lambda: time.sleep(0.005), MIN_SECONDS)
    p_idle = j_idle / t_idle
    print(f"Idle baseline power: {p_idle:.1f} W")

    g2_5, k5 = kernel_2d(sigma)
    g2_L, kL = kernel_2d(sigma_large)
    g1_L, _  = kernel_1d(sigma_large)
    H5, HL   = lpf_H(img.shape, sigma), lpf_H(img.shape, sigma_large)
    MpL      = next_fast_len(M + kL - 1)
    HpL      = lpf_H((MpL, MpL), MpL / (2 * np.pi * sigma_large))
    cases = [
        (f"Spatial 2-D  sigma={sigma} (k={k5})",              lambda: spatial_2d(img, g2_5)),
        (f"Spatial 2-D  sigma={sigma_large} (k={kL})",        lambda: spatial_2d(img, g2_L)),
        (f"Spatial separable sigma={sigma_large} (k={kL})",   lambda: spatial_sep(img, g1_L)),
        (f"FFT unpadded D0={sigma}",                          lambda: freq_filter(img, H5)),
        (f"FFT unpadded D0={sigma_large}",                    lambda: freq_filter(img, HL)),
        (f"FFT padded   sigma={sigma_large} (k={kL})",        lambda: freq_filter_padded(img, HpL, MpL)),
    ]
    print(f"\n{'case':44s} {'ms/img':>9} {'avg W':>7} {'J/img (total)':>14} {'J/img (net)':>12} {'Wh/1e6 img (net)':>17}")
    for name, fn in cases:
        fn(); sync()                                   # warm-up
        j, el, n = meter.measure(fn, MIN_SECONDS)
        j_net = j - p_idle * el
        row = dict(case=name, ms_per_image=el / n * 1e3, avg_power_w=j / el, joules_per_image=j / n,
                   net_joules_per_image=j_net / n, wh_per_million_net=j_net / n * 1e6 / 3600.0)
        energy_rows.append(row)
        print(f"{name:44s} {row['ms_per_image']:9.3f} {row['avg_power_w']:7.1f} {row['joules_per_image']:14.5f}"
              f" {row['net_joules_per_image']:12.5f} {row['wh_per_million_net']:17.2f}")

    # savings for the large kernel
    e_sp = next(r for r in energy_rows if r["case"].startswith(f"Spatial 2-D  sigma={sigma_large}"))
    e_ff = next(r for r in energy_rows if r["case"].startswith(f"FFT unpadded D0={sigma_large}"))
    e_pd = next(r for r in energy_rows if r["case"].startswith("FFT padded"))
    ratio = e_sp["net_joules_per_image"] / e_ff["net_joules_per_image"]
    saved_kwh = (e_sp["net_joules_per_image"] - e_ff["net_joules_per_image"]) * 1e6 / 3.6e6
    print(f"\nEnergy ratio spatial 2-D / FFT unpadded (sigma={sigma_large}, net of idle): {ratio:.0f}x")
    print(f"Energy ratio spatial 2-D / FFT padded   (sigma={sigma_large}, net of idle): "
          f"{e_sp['net_joules_per_image'] / e_pd['net_joules_per_image']:.0f}x")
    print(f"Energy saved per million images (FFT unpadded instead of spatial 2-D): {saved_kwh:.4f} kWh")
    print(f"  -> {saved_kwh * ASSUMED_GRID_G_CO2_PER_KWH:.1f} g CO2 at an ASSUMED {ASSUMED_GRID_G_CO2_PER_KWH:.0f} g CO2/kWh "
          f"(GPU board only; excludes CPU, host and cooling)")
    print(f"Time ratio for comparison (from ms/img): "
          f"{e_sp['ms_per_image'] / e_ff['ms_per_image']:.0f}x ;  average power: spatial {e_sp['avg_power_w']:.0f} W, FFT {e_ff['avg_power_w']:.0f} W")

    names = [r["case"].replace("  ", " ") for r in energy_rows]
    plt.figure(figsize=(9, 4.2))
    plt.barh(names[::-1], [r["net_joules_per_image"] for r in energy_rows][::-1])
    plt.xscale("log")
    plt.xlabel("net GPU energy per image (J, idle power subtracted)")
    plt.title(f"Measured energy per 256x256 filtering call [{GPU_NAME}]")
    plt.grid(True, axis="x", which="both", alpha=0.3)
    plt.tight_layout()
    save_fig("extras_B_energy.png")
    plt.show()

# ============================================================
# PART C : quantitative noise-reduction study + noise amplification
# ============================================================
print("\n" + "=" * 78)
print("PART C : NOISE REDUCTION (GLPF) AND NOISE AMPLIFICATION (GHPF), synthetic Gaussian noise")
print("=" * 78)

rng = np.random.default_rng(0)                 # fixed seed -> reproducible
NOISE_SD = [10, 20, 40]
D0_LIST = np.geomspace(3, 128, 41)
clean = img_np
best_info = {}
curves = {}
fields = {}
print("Noise is clipped to [0,255] after adding. PSNR/SSIM are against the clean image (data range 255).")
print(f"{'noise sd':>8} {'noisy PSNR':>11} {'D0=46 PSNR':>11} {'D0=16 PSNR':>11} {'best D0':>8} {'best PSNR':>10} {'best SSIM':>10} {'noisy SSIM':>11}")
noisy_for_fig = None
for sn in NOISE_SD:
    field = rng.normal(0, sn, clean.shape)
    fields[sn] = field
    noisy = np.clip(clean + field, 0, 255)
    p_noisy = psnr_fn(clean, noisy, data_range=255)
    s_noisy = ssim_fn(clean, noisy, data_range=255)
    xn = xp.asarray(noisy, dtype=DTYPE)
    ps, ss = [], []
    for D0 in D0_LIST:
        f = np.clip(to_np(freq_filter(xn, lpf_H(img.shape, D0))).astype(np.float64), 0, 255)
        ps.append(psnr_fn(clean, f, data_range=255))
        ss.append(ssim_fn(clean, f, data_range=255))
    ps, ss = np.array(ps), np.array(ss)
    curves[sn] = (ps, ss, p_noisy)
    ib = int(np.argmax(ps))
    def at(D0):
        f = np.clip(to_np(freq_filter(xn, lpf_H(img.shape, D0))).astype(np.float64), 0, 255)
        return psnr_fn(clean, f, data_range=255)
    best_info[sn] = (D0_LIST[ib], ps[ib], ss[ib])
    print(f"{sn:8d} {p_noisy:11.2f} {at(XX):11.2f} {at(YY):11.2f} {D0_LIST[ib]:8.1f} {ps[ib]:10.2f} {ss[ib]:10.3f} {s_noisy:11.3f}")
    if sn == 20:
        noisy_for_fig = noisy

plt.figure(figsize=(7, 4.3))
for sn in NOISE_SD:
    ps, ss, p_noisy = curves[sn]
    line, = plt.semilogx(D0_LIST, ps, label=f"noise sd = {sn}")
    plt.axhline(p_noisy, ls=":", color=line.get_color())
plt.axvline(XX, color="gray", ls="--", lw=0.8); plt.text(XX, plt.ylim()[0] + 0.3, f" D0={XX}", fontsize=8)
plt.axvline(YY, color="gray", ls="--", lw=0.8); plt.text(YY, plt.ylim()[0] + 0.3, f" D0={YY}", fontsize=8)
plt.xlabel("GLPF D0 (frequency samples)")
plt.ylabel("PSNR vs clean image (dB)")
plt.title("Denoising with GLPF: PSNR vs D0 (dotted = noisy input)")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
save_fig("extras_C_psnr_vs_D0.png")
plt.show()

# image comparison at noise sd = 20
D0_best20 = best_info[20][0]
xn = xp.asarray(noisy_for_fig, dtype=DTYPE)
panels = [("Clean", clean), ("Noisy (sd=20)", noisy_for_fig)]
for D0 in (XX, YY, D0_best20):
    panels.append((f"GLPF D0={D0:.0f}" + (" (best)" if D0 == D0_best20 and D0 not in (XX, YY) else ""),
                   np.clip(to_np(freq_filter(xn, lpf_H(img.shape, D0))).astype(np.float64), 0, 255)))
plt.figure(figsize=(16, 3.6))
for i, (t, a) in enumerate(panels):
    plt.subplot(1, len(panels), i + 1)
    plt.imshow(a, cmap="gray", vmin=0, vmax=255); plt.title(t, fontsize=9); plt.axis("off")
plt.tight_layout()
save_fig("extras_C_noise_images.png")
plt.show()

# noise amplification in the high-pass output: HP is linear, so HP(noisy) - HP(clean) = HP(noise) exactly
print("\nNoise amplification by the Gaussian high-pass filter (unclipped noise field):")
print("  noise-to-signal ratio = std(noise component) / std(signal component)")
print(f"{'noise sd':>8} {'input ratio':>12} " + " ".join(f"{'GHPF D0='+str(d)+' ratio':>20} {'(x input)':>10}" for d in (XX, YY)))
for sn in NOISE_SD:
    r_in = sn / clean.std()
    cells = []
    for D0 in (XX, YY):
        Hh = 1 - lpf_H(img.shape, D0)
        s_out = to_np(freq_filter(img, Hh)).astype(np.float64).std()
        n_out = to_np(freq_filter(xp.asarray(fields[sn], dtype=DTYPE), Hh)).astype(np.float64).std()
        cells.append((n_out / s_out, n_out / s_out / r_in))
    print(f"{sn:8d} {r_in:12.3f} " + " ".join(f"{a:20.3f} {b:9.1f}x" for a, b in cells))

print("\nAll output files are in:", OUT_DIR)
