# ============================================================
# EE-333 Digital Image Processing — Project
# Efficient Image Processing Techniques for Environmental
# Monitoring and Sustainability
# CMS ID: 461653   ->  XX = 46, YY = 16, ZZ = 53
# Kaggle-ready, CUDA (CuPy) with CPU fallback.
# Saves all figures to /kaggle/working/outputs/ and prints all results to the console.
# ============================================================

import os
import time
import numpy as np
import matplotlib.pyplot as plt

from skimage import io as skio
from skimage import color, transform

# ------------------------------------------------------------
# Output directory (this is what Kaggle exposes in the "Output" tab)
# ------------------------------------------------------------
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
# 2. GPU sync / conversion / save helpers
# ------------------------------------------------------------
def sync():
    if USE_GPU:
        cp.cuda.Stream.null.synchronize()

def to_np(a):
    return cp.asnumpy(a) if USE_GPU else np.asarray(a)

def timed_call(fn, repeats=3, warmup=1):
    """Run fn() `warmup` times untimed, then `repeats` timed runs.
    GPU is synchronised before and after every timed call.
    Returns (last output, minimum time, mean time) in seconds."""
    for _ in range(warmup):
        fn()
    sync()
    times, out = [], None
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        out = fn()
        sync()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return out, float(np.min(times)), float(np.mean(times))

def save_fig(name):
    """Save the current matplotlib figure to OUT_DIR and print its path."""
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print("Saved:", path)

# ------------------------------------------------------------
# 3. Parameters from CMS ID 461653
# ------------------------------------------------------------
CMS = "461653"
XX = int(CMS[0:2]) or 10     # 46
YY = int(CMS[2:4]) or 10     # 16
ZZ = int(CMS[4:6]) or 10     # 53

sigma       = 5
sigma_large = ZZ if ZZ >= sigma else 25

print(f"\nCMS ID: {CMS}")
print(f"XX = {XX}, YY = {YY}, ZZ = {ZZ}")
print(f"sigma = {sigma}, sigma_large = {sigma_large}\n")

# ------------------------------------------------------------
# 4. Load image from Kaggle input
# ------------------------------------------------------------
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
print("Image min/max:", img_np.min(), img_np.max())

# ------------------------------------------------------------
# 5. Filter and helper functions
# ------------------------------------------------------------
def gaussian_kernel_2d(sigma):
    """Normalised 2-D Gaussian, size k = 2*ceil(3*sigma)+1 (covers +/-3 sigma)."""
    r = int(np.ceil(3 * sigma))
    k = 2 * r + 1
    ax = np.arange(-r, r + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    g = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    g /= g.sum()
    return xp.asarray(g, dtype=DTYPE), k

def gaussian_lpf_H(shape, D0):
    """Centred Gaussian low-pass H(u,v) = exp(-D^2 / (2 D0^2)); D0 in frequency samples."""
    M_, N_ = shape
    u = xp.arange(M_) - M_ // 2
    v = xp.arange(N_) - N_ // 2
    V, U = xp.meshgrid(v, u)
    D2 = U.astype(DTYPE)**2 + V.astype(DTYPE)**2
    return xp.exp(-D2 / (2 * D0**2)).astype(DTYPE)

def freq_filter(im, H):
    """fft2 -> fftshift -> multiply by H -> ifftshift -> ifft2 (real part)."""
    F = xp.fft.fftshift(xp.fft.fft2(im))
    G = F * H
    out = xp.real(xp.fft.ifft2(xp.fft.ifftshift(G)))
    return out.astype(DTYPE)

def show_gray(arr, title, vmin=0, vmax=255):
    plt.imshow(to_np(arr), cmap="gray", vmin=vmin, vmax=vmax)
    plt.title(title)
    plt.axis("off")

def sigma_equiv(D0, size=M):
    """A Gaussian of std D0 (frequency samples) is a spatial Gaussian of
    std size/(2*pi*D0) pixels (and vice versa): sigma_s * D0 = size/(2*pi)."""
    return size / (2 * np.pi * D0)

# ============================================================
# Q1.1  Spectrum — grayscale AND colored plots
# ============================================================
F = xp.fft.fftshift(xp.fft.fft2(img))
mag_log = to_np(xp.log1p(xp.abs(F)))

# (a) Grayscale spectrum alone
plt.figure(figsize=(5, 5))
plt.imshow(mag_log, cmap="gray")
plt.title("Log-magnitude spectrum (grayscale)")
plt.axis("off")
plt.tight_layout()
save_fig("q1_1_spectrum_grayscale.png")
plt.show()

# (b) Colored spectrum alone (magma — perceptually uniform)
plt.figure(figsize=(5, 5))
plt.imshow(mag_log, cmap="magma")
plt.title("Log-magnitude spectrum (magma)")
plt.axis("off")
plt.tight_layout()
save_fig("q1_1_spectrum_colored.png")
plt.show()

# (c) Combined figure for the report
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
show_gray(img, "Original 256x256 cameraman")
plt.subplot(1, 3, 2)
plt.imshow(mag_log, cmap="gray")
plt.title("Log-magnitude spectrum (grayscale)")
plt.axis("off")
plt.subplot(1, 3, 3)
plt.imshow(mag_log, cmap="magma")
plt.title("Log-magnitude spectrum (magma)")
plt.axis("off")
plt.tight_layout()
save_fig("q1_1_spectrum_combined.png")
plt.show()

# ============================================================
# Q1.2  Gaussian Low-Pass Filtering (D0 = XX, YY)
# ============================================================
H_lp_XX = gaussian_lpf_H(img.shape, XX)
H_lp_YY = gaussian_lpf_H(img.shape, YY)

out_glpf_XX = freq_filter(img, H_lp_XX)
out_glpf_YY = freq_filter(img, H_lp_YY)

plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1); show_gray(img,        "Original")
plt.subplot(1, 3, 2); show_gray(out_glpf_XX, f"GLPF D0={XX}")
plt.subplot(1, 3, 3); show_gray(out_glpf_YY, f"GLPF D0={YY}")
plt.tight_layout()
save_fig("q1_2_glpf.png")
plt.show()

# ============================================================
# Q1.3  Gaussian High-Pass Filtering (D0 = XX, YY)
# ============================================================
out_ghpf_XX = freq_filter(img, 1 - H_lp_XX)
out_ghpf_YY = freq_filter(img, 1 - H_lp_YY)
vis_ghpf_XX = xp.clip(out_ghpf_XX + 128, 0, 255)
vis_ghpf_YY = xp.clip(out_ghpf_YY + 128, 0, 255)

plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1); show_gray(img,        "Original")
plt.subplot(1, 3, 2); show_gray(vis_ghpf_XX, f"GHPF D0={XX} (+128)")
plt.subplot(1, 3, 3); show_gray(vis_ghpf_YY, f"GHPF D0={YY} (+128)")
plt.tight_layout()
save_fig("q1_3_ghpf.png")
plt.show()

# ============================================================
# Q2  Spatial Gaussian convolution and timing
# ============================================================
kern5, k5 = gaussian_kernel_2d(sigma)
kernL, kL = gaussian_kernel_2d(sigma_large)

print(f"Kernel size for sigma={sigma}       : k = {k5}")
print(f"Kernel size for sigma_large={sigma_large}: k = {kL}")

REPS_SP5, REPS_SPL, REPS_FR = 3, 3, 20     # timed repetitions (after 1 warm-up each)

out_sp5, t_sp5_min, t_sp5_avg = timed_call(
    lambda: ndi.convolve(img, kern5, mode="reflect"),
    repeats=REPS_SP5, warmup=1
)
out_spL, t_spL_min, t_spL_avg = timed_call(
    lambda: ndi.convolve(img, kernL, mode="reflect"),
    repeats=REPS_SPL, warmup=1
)

plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1); show_gray(img,   "Original")
plt.subplot(1, 2, 2); show_gray(out_sp5, f"Spatial Gaussian sigma={sigma}, k={k5}")
plt.tight_layout()
save_fig("q2_spatial_sigma5.png")
plt.show()

# ============================================================
# Q3  Frequency-domain Gaussian LPF and timing (unpadded, M x N FFT)
# ============================================================
H5 = gaussian_lpf_H(img.shape, sigma)
HL = gaussian_lpf_H(img.shape, sigma_large)

out_fr5, t_fr5_min, t_fr5_avg = timed_call(
    lambda: freq_filter(img, H5), repeats=REPS_FR, warmup=1
)
out_frL, t_frL_min, t_frL_avg = timed_call(
    lambda: freq_filter(img, HL), repeats=REPS_FR, warmup=1
)

plt.figure(figsize=(10, 4))
plt.subplot(1, 3, 1); show_gray(img,    "Original")
plt.subplot(1, 3, 2); show_gray(out_sp5, f"Spatial sigma={sigma}")
plt.subplot(1, 3, 3); show_gray(out_fr5, f"Frequency D0={sigma}")
plt.tight_layout()
save_fig("q3_spatial_vs_freq.png")
plt.show()

# ============================================================
# Q4  Comparison, MSE, equivalence check, timing summary
# ============================================================
a = to_np(out_sp5).astype(np.float64)
b = to_np(out_fr5).astype(np.float64)

crop = 20
def mse_of(x, y, c=0):
    if c:
        x, y = x[c:-c, c:-c], y[c:-c, c:-c]
    return float(np.mean((x - y) ** 2))

mse_whole  = mse_of(a, b)
mse_center = mse_of(a, b, crop)
rmse_whole = np.sqrt(mse_whole)
psnr_whole = 10 * np.log10(255.0**2 / mse_whole)

# --- Why D0 = sigma is NOT the counterpart of spatial sigma: matched-D0 test ---
D0_match   = sigma_equiv(sigma)                    # = M / (2*pi*sigma)  ~ 8.149
sig_eq_D5  = sigma_equiv(sigma)                    # spatial sigma equal to D0 = sigma (same number)
sig_eq_XX  = sigma_equiv(XX)
sig_eq_YY  = sigma_equiv(YY)
sig_eq_big = sigma_equiv(sigma_large)              # D0 = 53  <->  0.769 px

H_match = gaussian_lpf_H(img.shape, D0_match)
out_frM = freq_filter(img, H_match)
c_ = to_np(out_frM).astype(np.float64)
mse_match_whole  = mse_of(a, c_)
mse_match_center = mse_of(a, c_, crop)

border = np.zeros(a.shape, dtype=bool)
border[:crop, :] = border[-crop:, :] = True
border[:, :crop] = border[:, -crop:] = True
sq_match = (a - c_) ** 2
match_border_mse   = float(sq_match[border].mean())
match_interior_mse = float(sq_match[~border].mean())

# Same matched filter but with symmetric padding (removes the periodic-border effect)
PAD = 3 * (k5 // 2)                                # 45 px
img_pad = xp.asarray(np.pad(img_np, PAD, mode="symmetric"), dtype=DTYPE)
H_pad   = gaussian_lpf_H(img_pad.shape, img_pad.shape[0] / (2 * np.pi * sigma))
out_frP = to_np(freq_filter(img_pad, H_pad)).astype(np.float64)[PAD:-PAD, PAD:-PAD]
mse_match_padded = mse_of(a, out_frP)

# Figure: matched result and difference maps (same colour scale)
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1); show_gray(out_frM, f"Frequency, matched D0={D0_match:.2f}")
plt.subplot(1, 3, 2); plt.imshow(np.abs(a - b), cmap="magma", vmin=0, vmax=50)
plt.title(f"|Spatial - Freq (D0={sigma})|"); plt.axis("off")
plt.subplot(1, 3, 3); plt.imshow(np.abs(a - c_), cmap="magma", vmin=0, vmax=50)
plt.title(f"|Spatial - Freq (D0={D0_match:.2f})|"); plt.axis("off")
plt.tight_layout()
save_fig("q4_matched_comparison.png")
plt.show()

# ------------------------------------------------------------
# sigma_large results (spatial vs frequency), shown for completeness
# ------------------------------------------------------------
a_L = to_np(out_spL).astype(np.float64)
b_L = to_np(out_frL).astype(np.float64)
out_frLM = freq_filter(img, gaussian_lpf_H(img.shape, sig_eq_big))   # matched D0 = M/(2*pi*sigma_large)
c_L = to_np(out_frLM).astype(np.float64)

plt.figure(figsize=(14, 4))
plt.subplot(1, 4, 1); show_gray(img,      "Original")
plt.subplot(1, 4, 2); show_gray(out_spL,  f"Spatial sigma={sigma_large}, k={kL}")
plt.subplot(1, 4, 3); show_gray(out_frL,  f"Frequency D0={sigma_large} (as specified)")
plt.subplot(1, 4, 4); show_gray(out_frLM, f"Frequency D0={sig_eq_big:.2f} (matched to sigma={sigma_large})")
plt.tight_layout()
save_fig("q2_q3_sigma_large.png")
plt.show()

mse_L_freq_vs_orig  = mse_of(b_L, img_np)
mse_L_sp_vs_freq    = mse_of(a_L, b_L)
mse_L_sp_vs_matched = mse_of(a_L, c_L)
mse_L_sp_vs_matched_int = mse_of(a_L, c_L, 60)

# --- Derived efficiency numbers ---
speed_small_min = t_sp5_min / t_fr5_min
speed_small_avg = t_sp5_avg / t_fr5_avg
speed_large_min = t_spL_min / t_frL_min
speed_large_avg = t_spL_avg / t_frL_avg
theory_ratio    = (kL / k5) ** 2                   # predicted spatial slow-down k=31 -> 319
measured_ratio  = t_spL_min / t_sp5_min
fft_ratio       = t_frL_min / t_fr5_min
t_saved         = t_spL_min - t_frL_min            # seconds per image (large kernel)
hours_per_million = t_saved * 1e6 / 3600.0
pad_pixels_ratio  = ((M + kL - 1) * (N + kL - 1)) / (M * N)

def ms(t):
    return f"{t * 1e3:8.3f} ms ({t:.4f} s)"

print("\n================ TIMING RESULTS ================")
print(f"Backend: {'GPU (CuPy) - ' + GPU_NAME if USE_GPU else 'CPU (NumPy/SciPy)'}   dtype: {DTYPE.__name__}")
print(f"Timed runs after 1 warm-up: spatial sigma={sigma}: {REPS_SP5}, spatial sigma={sigma_large}: {REPS_SPL}, FFT: {REPS_FR}")
print(f"Spatial   sigma={sigma:<3} k={k5:<4} min={ms(t_sp5_min)}  avg={ms(t_sp5_avg)}")
print(f"Spatial   sigma={sigma_large:<3} k={kL:<4} min={ms(t_spL_min)}  avg={ms(t_spL_avg)}")
print(f"Frequency D0={sigma:<3}        min={ms(t_fr5_min)}  avg={ms(t_fr5_avg)}")
print(f"Frequency D0={sigma_large:<3}        min={ms(t_frL_min)}  avg={ms(t_frL_avg)}")
print("------------------------------------------------")
print(f"Speed-up of FFT, sigma={sigma}       : {speed_small_min:.1f}x (min), {speed_small_avg:.1f}x (avg)")
print(f"Speed-up of FFT, sigma={sigma_large}      : {speed_large_min:.0f}x (min), {speed_large_avg:.0f}x (avg)")
print(f"Spatial growth k={k5} -> k={kL}  : theory (k ratio)^2 = {theory_ratio:.0f}x, measured = {measured_ratio:.0f}x")
print(f"FFT time ratio D0={sigma_large} / D0={sigma}    : {fft_ratio:.2f}")
print(f"Time saved per image (sigma={sigma_large}) : {t_saved:.4f} s  ->  {hours_per_million:.1f} h per million images")
print(f"Padded-FFT pixel count for k={kL}   : {pad_pixels_ratio:.1f}x the unpadded image")
print("FFT faster than spatial at k =", k5, ":", t_fr5_min < t_sp5_min)
print("------------------------------------------------")
print(f"MSE whole image (sigma={sigma} vs D0={sigma})   : {mse_whole:.4f}   (RMSE {rmse_whole:.2f} grey levels, PSNR {psnr_whole:.2f} dB)")
print(f"MSE central crop ({crop}-px border excluded)  : {mse_center:.4f}")
print(f"Equivalent spatial sigma of D0={XX}: {sig_eq_XX:.3f} px, of D0={YY}: {sig_eq_YY:.3f} px")
print(f"Matched D0 = M/(2*pi*sigma) = {D0_match:.3f}  (D0={sigma} <-> spatial sigma {sig_eq_D5:.3f} px)")
print(f"  MSE whole image                    : {mse_match_whole:.4f}")
print(f"  MSE interior ({crop}-px border excluded): {mse_match_center:.4f}")
print(f"  Mean sq. error, {crop}-px border band   : {match_border_mse:.4f}")
print(f"  Mean sq. error, interior           : {match_interior_mse:.4f}")
print(f"  MSE whole image, symmetric-padded FFT ({PAD} px): {mse_match_padded:.4f}")
print(f"sigma_large={sigma_large}: D0={sigma_large} <-> spatial sigma {sig_eq_big:.3f} px; spatial sigma={sigma_large} <-> D0 {sig_eq_big:.3f}")
print(f"  MSE (freq D0={sigma_large} vs original image)        : {mse_L_freq_vs_orig:.4f}")
print(f"  MSE (spatial sigma={sigma_large} vs freq D0={sigma_large})     : {mse_L_sp_vs_freq:.4f}")
print(f"  MSE (spatial sigma={sigma_large} vs matched D0={sig_eq_big:.2f})  : whole {mse_L_sp_vs_matched:.4f}, 60-px interior {mse_L_sp_vs_matched_int:.4f}")
print("================================================")

print("All output files are in:", OUT_DIR)
