# Risk-controlled triage of wind turbine blade defects (WTBs2025)

Code, notebooks and saved results for the paper *Risk-Controlled Triage of Wind Turbine Blade Defects with a Detector Ensemble: A Leakage-Aware Study on WTBs2025* (Maria Tariq, Muhammad Salman Khalid Awan; Lahore Garrison University).

The study audits the open WTBs2025 dataset (near-duplicate images, duplicate boxes, label problems), builds a grouped, leakage-aware split, trains YOLO11s (640 px and 960 px) and RT-DETR-l detectors, and adds an image-level gate that sets a confidence cutoff per defect class from calibration images so that a target share (80 percent) of damaged images is flagged for review.

## Contents

| Folder | What it holds |
|---|---|
| `notebooks/` | Google Colab notebooks, in the order of the steps (see below) |
| `results/` | Text reports printed by the notebooks (the numbers in the paper's tables) |
| `scripts/` | Step 19 (class selection on validation, gate baselines), Step 21 (ensemble, seven-class load) and the export cell for the data files |
| `data/` | Audit tables (`data/audit/`), file lists of the split (`data/splits/`) and ground-truth boxes (`data/ground_truth/`); no images. See `data/README.md` |

## Notebooks

| Step | Notebook | Purpose |
|---|---|---|
| 1 | `step01_audit.ipynb` | Audit of WTBs2025: near-duplicate image groups, duplicate boxes, label problems (threshold 12) |
| 2 | `step02_final_split.ipynb` | Final clean grouped split: label/folder check, real vs GAN vs augmented images, groups never cross train/val/test |
| 3 | `step03_baseline_yolo11s_640.ipynb` | Train YOLO11s at 640 px on the grouped split |
| 4 | `step04_cache_predictions.ipynb` | Save raw predictions of the 640 px model and measure the recall ceiling |
| 5 | `step05_image_level_analysis.ipynb` | Duplicate-box removal and the first image-level gate on one fixed split |
| 6 | `step06_finetune_960.ipynb` | Fine-tune that model at 960 px |
| 7 | `step07_fusion_offline.ipynb` | Merge the two detectors by NMS and by weighted box fusion |
| 8 | `step08_gate_resampling.ipynb` | 500 random splits of the pooled images (first version of the gate study) |
| 9 to 13 | `step09_to_13_verifier_headroom_gate_checks.ipynb` | Perfect-verifier simulation, review load over the certifiable classes, high-probability gate, union-load correction, second-dataset audit, healthy-tile false flags (final version, with the GPU memory fix) |
| 14 | `step14_second_dataset_tile_audit.ipynb` | Audit of unannotated drone tiles (second dataset) |
| 15 | `step15_second_dataset_recalibration.ipynb` | Unchanged and recalibrated gate on the second dataset |
| 16 | `step16_extra_seeds.ipynb` | Seeds 1 and 2 for both detectors (one seed per run) |
| 17 | `step17_three_seed_gate_tables.ipynb` | Three-seed gate tables and the val / test protocol check |
| 20 | `step20_rtdetr_second_family.ipynb` | RT-DETR-l with a separate calibration half of the validation images |

`step01_02_full_pipeline.ipynb` runs Steps 1 and 2 together in one notebook. `notebooks/earlier_versions/` keeps superseded versions of Steps 9 and 17 for the record; the numbered notebooks above are the final ones.

Each notebook starts with notes on how to run it. They were written for a free Colab T4 GPU and a Google Drive folder named `wtb`.

## Data

The images are not included. Download WTBs2025 from its record: https://figshare.com/articles/dataset/WTBs2025/28876391 (released by its authors under CC BY 4.0; please cite the dataset article and record). The split and the provenance tags in `data/` refer to images by `<class folder>/images/<file name>`.

The saved detector predictions (YOLO11s seeds 0 to 2 at 640 and 960 px, and RT-DETR-l, on the validation and test images) are in the release [`data-v1`](https://github.com/salmankhalidawan-tech/wtb-risk-triage/releases/tag/data-v1) as `predictions.zip`. Unzip it into `data/` so that the folders `data/predictions/cache*/` exist.

## Licence

The code is released under the MIT licence (see `LICENSE`). The images remain under the licence of the WTBs2025 record (CC BY 4.0). The second dataset used in Steps 14 and 15 (Foster 2021; Shihavuddin and Chen 2018, both on Mendeley Data) is licensed CC BY-NC 3.0 (non-commercial) and is not redistributed here.

## Citation

If you use this repository, please cite the paper (reference to be added after publication).
