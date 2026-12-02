# Leakage-controlled benchmark for brain MRI and CT classification

Code, split files and image hashes for the study "Beyond leakage control: internal and external evaluation of convolutional, transformer and state-space models for brain MRI and CT classification".

The repository lets a reader check which image went to which partition, confirm that no image was shared between development and test sets, rerun every experiment, and recompute every table and figure from the saved predictions. No image data are redistributed. Each dataset has to be obtained from its original source under its own terms.

## Contents

| Path | What it holds |
|---|---|
| `code/brainai_rerun.py` | The full pipeline: data audit, hashing, grouping, partitioning, training of 14 models, ensembling, statistics, calibration, Grad-CAM, gate analysis, cost measurement and the CQ500 external test |
| `code/BrainAI_rerun_kaggle.ipynb` | The same pipeline as a Kaggle notebook (the version used for the reported results) |
| `code/cq500_sensitivity.py` | The CQ500 alternative analyses of Table S5 |
| `figure_scripts/` | Scripts that draw Figures 2, 3 and 6 to 11 from `results/` |
| `results/manifests/<task>.csv` | One row per image: path, label, MD5, 256-bit difference hash, size, group, split (`dev` or `test`) and fold |
| `results/manifests/<task>_audit.json` | Audit summary: files read, duplicates and label conflicts removed, grouping rule, number of groups |
| `results/manifests/cq500_external.csv` | One row per CQ500 slice used: patient, label, series, slice thickness, DICOM transfer syntax and distance to the nearest Kaggle stroke image |
| `results/tables/` | Every result table as CSV (test metrics with bootstrap CIs, per-fold and per-class metrics, McNemar tests, clean-subset and patient-level results, CQ500 results, gate statistics, cost) |
| `results/runs/<task>/<model>/fold<k>/` | `meta.json` (settings and timings), `history.csv` (per-epoch validation loss and macro-F1) and `preds.npz` (test probabilities) for every trained model |
| `SHA256SUMS.txt` | SHA-256 checksum of every file in the release |

Task names: `tumor` (brain tumor MRI), `tumor_figshare` (Figshare), `alzheimer` (Kaggle Alzheimer's MRI), `oasis` (OASIS-1), `stroke` (brain stroke CT); `*_naive` are the image-level random splits used only for the naive-split comparison.

## Datasets

| Task | Source |
|---|---|
| tumor | Kaggle, `masoudnickparvar/brain-tumor-mri-dataset` |
| tumor_figshare | Figshare article 1512427 (Cheng et al.) |
| alzheimer | Kaggle, `lukechugh/best-alzheimer-mri-dataset-99-accuracy` |
| oasis | Kaggle, `ninadaithal/imagesoasis` (slices from OASIS-1) |
| stroke | Kaggle, `afridirahman/brain-stroke-ct-image-dataset` |
| CQ500 (external test) | Kaggle, `crawford/qureai-headct` (Qure.ai CQ500) |

## Checking the splits without rerunning

```python
import pandas as pd
m = pd.read_csv('results/manifests/tumor.csv')
dev, test = m[m.split == 'dev'], m[m.split == 'test']
print(len(set(dev.md5) & set(test.md5)))        # exact copies across the split: 0
print(len(set(dev.group) & set(test.group)))    # groups across the split: 0
```

To check a local copy of a dataset against the manifests, compute the MD5 of each file and compare it with the `md5` column.

## Rerunning

The pipeline was run on Kaggle with one NVIDIA T4 GPU. Attach the datasets listed above as notebook inputs and run `code/BrainAI_rerun_kaggle.ipynb`. On Colab the notebook asks for a Kaggle API token at run time and keeps it in memory only. The main settings are in the `CFG` dictionary at the top of the script; Table S1 of the paper lists them all. If the `results` folder of this release is attached as an extra input, the pipeline copies its split files and saved runs and reuses them; without it, the partitions are drawn afresh with seed 42.

To redraw the figures from the saved results:

```bash
pip install -r requirements.txt
cd figure_scripts && python fig6_7.py && python fig8.py && python fig9.py && python fig10.py && python fig11.py
python code/cq500_sensitivity.py
```

## Licence

Code: MIT licence (`LICENSE`). Manifests, hashes, result tables and predictions: CC BY 4.0. The manifests hold file names, labels and hashes only; the images themselves remain under the terms of their original providers, including the CQ500 licence (CC BY-NC-SA 4.0) and the OASIS data use agreement.

## Citation

Please cite the paper and this archive; see `CITATION.cff`.
