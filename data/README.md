# Data files (no images)

This folder is filled by `scripts/export_release_files.py`. It holds:

- `splits/`: lists of images (`<class folder>/images/<file name>`) for training, validation (halves A and B) and test.
- `audit/`: provenance tags and audit tables of WTBs2025 (real, augmented, GAN, excluded, near-duplicate group).
- `ground_truth/`: boxes of the validation and test images, with exact duplicate rows kept as in the source.
- `predictions/`: saved detector predictions (confidence floor 0.01) for the YOLO11s models (seeds 0 to 2, 640 and 960 px) and RT-DETR-l, on the validation and test images.

The predictions are large. They are attached to the release `data-v1` as `predictions.zip` and are not committed to the repository.

## data/audit/ (Step 1 output)
`inventory.csv` (one row per image: folder, size, boxes, near-duplicate group), `pairs.csv` (near-duplicate pairs with Hamming distance), `boxes.csv` (all boxes with relative area), `lightning_tags.csv` (real / augmented / GAN tags for the lightning folder) and `summary.txt` (printed audit summary). Images are named `<class folder>/images/<file name>`. The contact sheets of images from the audit are not included.
