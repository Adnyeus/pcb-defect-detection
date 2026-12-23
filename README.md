# EE-333 Digital Image Processing — Course Projects

**Ebad Naeem** · DE-45 Mechatronics (Syndicate C) · NUST · Fall 2026
Instructor: Lt. Col. Adnan Khalil

This repository holds the two image-processing projects I submitted for my Digital Image Processing course:

| # | Project | What it does | Folder |
|---|---|---|---|
| 1 | **Efficient Image Processing for Environmental Monitoring** (assigned) | Frequency-domain Gaussian filtering vs. spatial convolution on a GPU: speed, energy, accuracy and noise behaviour | [`project1-frequency-vs-spatial-filtering`](project1-frequency-vs-spatial-filtering) |
| 2 | **Reference-Based PCB Defect Inspection** (self-selected) | A classical pipeline (restoration, DFT registration, thresholding, morphology, features, classification) that finds and classifies copper defects on DeepPCB, plus a test on a real home-etched board | [`project2-pcb-defect-inspection`](project2-pcb-defect-inspection) |

Each folder contains the report (PDF and Word), the code, the input data and the results, with its own README explaining how to run it.

<p align="center">
  <img src="project2-pcb-defect-inspection/report/pcb_pipeline_diagram.png" width="85%" alt="PCB inspection pipeline">
</p>

## Headline results

**Project 1** (Tesla T4, CuPy, 256 × 256 image)
- For a 319 × 319 Gaussian kernel, FFT filtering is **120–153× faster** than direct 2-D convolution (0.49 ms vs. 58.8 ms) and uses **about 261× less GPU energy** per image.
- FFT cost does not depend on kernel size. It overtakes direct 2-D convolution at k ≈ 13–19, but a separable spatial filter stays faster up to k ≈ 121–151.
- The brief's spatial σ = 5 and frequency D₀ = 5 outputs differ (MSE 99.9) because the matching cutoff is D₀ = M / 2πσ = 8.15, not σ. With matched parameters the interior MSE drops to 0.0085.

**Project 2** (DeepPCB test set, 500 pairs, IoU > 0.33)
- Detection F1 is **0.911** from the pipeline alone and **0.957** with a random forest, which rejects 79% of false alarms.
- Class-aware F1 is **0.948** across six defect classes. Hand-written topology rules alone label 97.3% of real defects correctly.
- Runtime is about 30 ms per image pair on one CPU core.

## Requirements

Python 3.9+ and the packages in [`requirements.txt`](requirements.txt):

```
pip install -r requirements.txt
```

Project 1 was run on a Kaggle GPU notebook (CuPy is preinstalled there). Project 2 needs only a CPU.

## Notes

- The DeepPCB dataset is not redistributed here. The PCB script downloads it from its [original repository](https://github.com/tangsanli5201/DeepPCB) on first run.
- The real-board test in Project 2 uses the Gerber files and photos of my PocketPal PCB, included in `project2-pcb-defect-inspection/real-board/`.
