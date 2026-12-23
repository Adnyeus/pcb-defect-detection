# DeepPCB dataset

The PCB project is evaluated on **DeepPCB** (Tang et al., 2019): 1,500 template/test image pairs
(640 × 640 px) with bounding boxes for six defect classes.

- Repository: https://github.com/tangsanli5201/DeepPCB
- Paper: S. Tang, F. He, X. Huang and J. Yang, "Online PCB defect detector on a new PCB defect dataset," arXiv:1902.06197, 2019.

The dataset is **not** included here: it is released for research use by its authors.
`EE333_PCB_Inspection.py` clones it automatically on its first run (Git and an internet connection
required), or finds an extracted copy (`PCBData/trainval.txt`) next to the script.
