# Dataset files

The full PlantVillage image export is intentionally not committed to GitHub.
Use `scripts/prepare_plantvillage_full.py` to download and export the dataset
locally or to Google Drive.

The generated output contains:
- `selected_15_classes/`: the 15 classes in the project's classifier scope.
- `other_classes/`: all remaining classes provided by the installed TFDS
  PlantVillage builder.
- `manifest.csv`: one row per exported image, including SHA-256.
- `dataset_metadata.json`: source/builder versions and class counts.

See [the full dataset preparation guide](../docs/PLANTVILLAGE_DATASET_PACKAGE.md).

Do not treat a newly downloaded export as the exact historical training files
unless the original image-level manifest is available and verified.
