# Full PlantVillage dataset package

This package provides a reproducible way to download and inventory the complete
PlantVillage dataset through TensorFlow Datasets (TFDS). It separates the 15
classes used by the project's MobileNetV2 classifier from all remaining classes.

## Important distinction

- **Complete source dataset:** every class exposed by the installed TFDS
  `plant_village` builder.
- **Project scope:** the 15 selected classes listed in
  `data/dataset_catalog.json`.
- **Other classes:** exported separately for completeness and inspection. They
  are not counted as classes used by the 15-class classifier.
- This script performs dataset preparation only. It does not train a model,
  change notebook files, or overwrite `model/best_model.keras`.

A fresh TFDS export must not be described as the exact historical image set
used in an earlier training run unless the original image-level manifest is
available and verified. The script records a manifest for the newly exported
files so that this new export can be audited.

## Files created by the script

After running, the output folder has this structure:

```text
PlantVillage-full/
├── selected_15_classes/
│   ├── Pepper__bell___Bacterial_spot/
│   └── ...
├── other_classes/
│   ├── ...
├── manifest.csv
└── dataset_metadata.json
```

Each manifest row records the exported file path, class, group, image size and
SHA-256 checksum. Metadata records the TFDS and dataset-builder versions,
class counts and total image counts.

## Run in Google Colab

1. Open a new Colab notebook (the existing training and demo notebooks do not
   need to be edited).
2. Run:

   ```python
   !pip -q install tensorflow-datasets pillow
   ```

3. Download this repository's script or copy
   `scripts/prepare_plantvillage_full.py` into the Colab session.
4. Run:

   ```python
   !python prepare_plantvillage_full.py --mount-drive
   ```

5. The default output location is
   `/content/drive/MyDrive/PlantVillage-full`.

To choose another Drive folder:

```python
!python prepare_plantvillage_full.py --mount-drive --output "/content/drive/MyDrive/datasets/PlantVillage-full"
```

The first run downloads/prepares the TFDS source data and may take time and
storage. Keep enough free Google Drive space for the exported JPEG files and
the TFDS cache.

## Run locally

Install dependencies and run:

```bash
python -m pip install tensorflow-datasets pillow
python scripts/prepare_plantvillage_full.py --output ./PlantVillage-full
```

The script refuses to write into a non-empty output directory. Choose a new
folder for another export, or manually back up and clear the old output first.

## Dataset source and redistribution

Source: [TensorFlow Datasets — PlantVillage](https://www.tensorflow.org/datasets/catalog/plant_village).

This repository stores the preparation script and documentation, not the
dataset image files. Before sharing or redistributing downloaded images, check
the current dataset source terms, original dataset license and any applicable
attribution requirements. Downloading through TFDS does not itself grant this
project additional redistribution rights.

## Relationship to the existing training artifacts

The project catalog documents the 15-class subset and historical run summary.
This full-dataset export is a separate inventory/preparation utility. It does
not change the two existing Colab notebooks, the trained model, or historical
training metrics. Counts and image identities from a new export may differ
from an earlier run because dataset-builder versions or source ordering may
change.
