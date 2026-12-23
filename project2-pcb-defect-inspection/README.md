# Project 2 — Reference-Based PCB Defect Inspection with Classical Image Processing

Self-selected EE-333 project (approved by the instructor). Each test image of a bare PCB is compared with a defect-free "golden" template. The defects found are classified as **open, short, mousebite, spur, spurious copper** or **pin-hole**, using only techniques from the course syllabus: histograms, restoration filters, the DFT, thresholding and clustering, morphology, feature extraction, classification and compression.

![Pipeline](report/pcb_pipeline_diagram.png)

## Contents

```
report/        EE333_PCB_Report.pdf / .docx, pcb_pipeline_diagram.png
code/          EE333_PCB_Inspection.py   full pipeline and experiments E1–E9 on DeepPCB
               EE333_PCB_RealBoard.py    the same pipeline applied to photos of a real board
data/          DATASET.md                DeepPCB source (downloaded by the script)
results/
  deeppcb/     E1–E8 figures, CSV tables and console_output.txt
real-board/
  gerbers/     Altium Gerber + Excellon drill files of the PocketPal PCB (golden template)
  photos/      Top_Layer.jpeg, Bottom_Layer.jpeg
  results/     R1 alignment, R2 colour segmentation, R3 detections, CSV and console output
```

## 1. DeepPCB experiments

```
cd code
pip install numpy scipy opencv-python scikit-image scikit-learn matplotlib joblib
python EE333_PCB_Inspection.py
```

- Runs on a CPU (no GPU needed); a full run takes roughly 8–10 minutes on a multi-core PC.
- On first run, DeepPCB is cloned from GitHub into `code/DeepPCB/`, so Git and an internet connection are needed. Alternatively, extract the repository zip next to the script.
- Outputs go to `code/outputs/`. Save the console with `python EE333_PCB_Inspection.py > console_output.txt`.
- It also runs unchanged on Kaggle (CPU, Internet on).

| ID | Experiment | Main result |
|---|---|---|
| E1 | Histogram analysis, Otsu | Bimodal histogram; Otsu T = 39 |
| E2 | Phase-correlation registration | F1 stays ≥ 0.81 for template shifts up to (8, 4) px, against 0.12 without it |
| E3 | Tuning on train/val | Tolerance r = 2 px, minimum area 10 px (F1 0.946) |
| E4 | Ablation | F1 0.911 full; 0.476 without the morphological tolerance; 0.710 without opening |
| E5 | Classification | Random forest class-aware F1 **0.948**; rules (no training) 0.887 |
| E6 | Noise and restoration | Gaussian filter best for Gaussian noise; 5×5 median and frequency-domain GLPF best for 35% salt-and-pepper noise |
| E7 | Thresholding under uneven light | Tile-wise adaptive Otsu F1 0.880, against 0.328 for global Otsu |
| E8 | Compression | Run-length + Huffman 82.3:1 lossless; JPEG down to quality 5 costs only 0.003 F1 |
| E9 | Runtime | 29.7 ms per pair on one CPU core |

## 2. Real-board test (PocketPal PCB)

An extension that runs the DeepPCB-trained pipeline on phone photos of a home-etched, double-sided board. The golden template is rendered directly from the Gerber files. The photos are perspective-corrected, oriented automatically and refined with an ECC homography. Copper is segmented by hue in HSV, and a net-level connectivity check reports conductors that are joined (shorts) or split (opens).

```
cd code
python EE333_PCB_RealBoard.py --gerbers ../real-board/gerbers --top ../real-board/photos/Top_Layer.jpeg --bottom ../real-board/photos/Bottom_Layer.jpeg
```

- Needs `EE333_PCB_Inspection.py` in the same folder. On first run it trains the random forest on DeepPCB (about a minute) and saves `rf_deeppcb.joblib`.
- Outputs go to `code/realboard_outputs/`.

**Findings:**
- The alignment is accurate (gap IoU 0.705 on the top side).
- On the bottom side, a block of pads designed with isolation rings shows only drill holes in solid copper. These are likely shorts to the copper pour and should be checked with a multimeter.
- Most top-side detections come from the low photo resolution (about 7 px/mm). A 600 dpi flatbed scan is the recommended next step.

![Real-board detections](real-board/results/R3_detections.png)

## Reference

S. Tang, F. He, X. Huang and J. Yang, "Online PCB defect detector on a new PCB defect dataset," arXiv:1902.06197, 2019.
