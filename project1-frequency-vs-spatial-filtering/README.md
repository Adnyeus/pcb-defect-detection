# Project 1 — Efficient Image Processing for Environmental Monitoring and Sustainability

Assigned EE-333 project. Gaussian low-pass and high-pass filtering in the frequency domain, and a comparison of FFT filtering with spatial convolution in terms of output, run time, complexity and energy, motivated by large-scale environmental image processing.

Parameters come from CMS ID 461653 (XX = 46, YY = 16, ZZ = 53): D₀ = 46 and 16 for Question 1, σ = 5 (k = 31) and σ_large = 53 (k = 319) for Question 2.

## Contents

```
report/    EE333_Project1_Report.pdf / .docx
code/      EE333_main_script.py      Questions 1 and 2 of the brief + timing and MSE analysis
           EE333_extras_script.py    kernel-size sweep, measured GPU energy, noise study
data/      cameraman.tif             256 x 256 test image
results/
  main/    spectrum, GLPF, GHPF, spatial vs. frequency, matched-D0 and sigma_large figures + console_output.txt
  extras/  sweep, energy and noise figures, extras_sweep.csv + console_output.txt
```

## How to run

The results were produced on a **Kaggle notebook with a Tesla T4 GPU**. The scripts use CuPy when a CUDA GPU is present and fall back to NumPy/SciPy on the CPU otherwise; CPU timings will differ from the report.

1. Upload `data/cameraman.tif` to Kaggle as a dataset and add it to the notebook.
2. Both scripts read the image from `IMG_PATH` near the top of the file
   (`/kaggle/input/datasets/ebadnaeem/cameraman/cameraman.tif`). Change it if your path differs, or point it at `../data/cameraman.tif` to run locally.
3. Settings → Accelerator → **GPU T4**.
4. Run `EE333_main_script.py` in one cell, then `EE333_extras_script.py` in another.
   The energy part of the extras script needs `pynvml` (`!pip install pynvml`); without it, that part is skipped.
5. Figures are written to `/kaggle/working/outputs/` and all numbers are printed to the console.

## Key results

| Case | Spatial (min) | FFT (min) | Speed-up |
|---|---|---|---|
| σ = 5, k = 31 | 1.397 ms | 0.454 ms | 3.1× |
| σ = 53, k = 319 | 58.845 ms | 0.489 ms | 120× |

- **Kernel sweep (k = 5 to 319):** FFT time is flat (log-log slope 0.00); direct 2-D convolution grows with slope 1.76 (theory 2). The FFT beats direct 2-D convolution from k ≈ 13–19, but a separable spatial filter beats the FFT up to k ≈ 121–151.
- **Energy (NVML counter):** 4.40 J per image for the 319 × 319 direct convolution vs. 0.0169 J for the FFT (261× gross, 1201× net of idle power).
- **Noise study:** a GLPF with D₀ = 46 improves PSNR by 3.2 dB at noise sd 20 but costs 1.8 dB at sd 10; the best D₀ falls as noise rises (106 / 66 / 41). The GHPF raises the noise-to-signal ratio 4.5× (D₀ = 46) and 2.9× (D₀ = 16).
- **Why σ = 5 and D₀ = 5 differ:** a spatial Gaussian of σ pixels corresponds to D₀ = M / 2πσ. With D₀ = 8.149 the interior MSE is 0.0085, and symmetric padding brings the whole-image MSE to 0.0065.

<p align="center">
  <img src="results/extras/extras_A_sweep_time.png" width="70%" alt="Filtering time vs kernel size">
</p>
