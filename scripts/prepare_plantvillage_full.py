#!/usr/bin/env python3
"""Download and inventory the complete PlantVillage dataset via TensorFlow Datasets.

This utility exports images locally (or to Google Drive in Colab). It does not
train a model and does not modify notebooks or model artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SELECTED_CLASSES = {
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato__Bacterial_spot",
    "Tomato__Early_blight",
    "Tomato__Late_blight",
    "Tomato__Leaf_Mold",
    "Tomato__Septoria_leaf_spot",
    "Tomato__Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato__healthy",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export every PlantVillage image and separate the 15 project classes."
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output folder. In Colab, the default is /content/drive/MyDrive/PlantVillage-full.",
    )
    parser.add_argument(
        "--tfds-data-dir",
        default=None,
        help="TensorFlow Datasets cache. Defaults to the standard TFDS cache directory.",
    )
    parser.add_argument(
        "--mount-drive",
        action="store_true",
        help="Mount Google Drive first (Google Colab only).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.mount_drive:
        try:
            from google.colab import drive  # type: ignore
        except ImportError as exc:
            raise SystemExit("--mount-drive chỉ dùng được trong Google Colab.") from exc
        drive.mount("/content/drive")

    if args.output:
        output_dir = Path(args.output).expanduser()
    elif Path("/content/drive/MyDrive").exists() or args.mount_drive:
        output_dir = Path("/content/drive/MyDrive/PlantVillage-full")
    else:
        output_dir = Path.cwd() / "PlantVillage-full"

    if args.tfds_data_dir:
        tfds_data_dir = Path(args.tfds_data_dir).expanduser()
    else:
        tfds_data_dir = Path.home() / "tensorflow_datasets"

    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(
            f"Thư mục đầu ra không rỗng: {output_dir}\n"
            "Hãy chọn --output khác hoặc tự sao lưu/xóa thư mục cũ trước khi chạy."
        )

    try:
        import numpy as np
        import tensorflow_datasets as tfds
        from PIL import Image
    except ImportError as exc:
        raise SystemExit(
            "Thiếu thư viện. Cài bằng: pip install tensorflow-datasets pillow"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    selected_root = output_dir / "selected_15_classes"
    other_root = output_dir / "other_classes"
    selected_root.mkdir(parents=True, exist_ok=True)
    other_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.csv"

    print("Preparing TensorFlow Datasets: plant_village")
    builder = tfds.builder("plant_village", data_dir=str(tfds_data_dir))
    builder.download_and_prepare()
    label_names = builder.info.features["label"].names
    if not label_names:
        raise RuntimeError("Không đọc được danh sách nhãn từ TFDS.")

    missing = sorted(SELECTED_CLASSES.difference(label_names))
    if missing:
        raise RuntimeError(
            "Các lớp dự kiến không tồn tại trong phiên bản dataset hiện tại: "
            + ", ".join(missing)
        )

    counts: Counter[str] = Counter()
    manifest_rows = 0
    split = builder.as_dataset(split="train", shuffle_files=False)

    with manifest_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "index",
                "class_name",
                "group",
                "relative_path",
                "width",
                "height",
                "sha256",
            ],
        )
        writer.writeheader()

        for index, sample in enumerate(tfds.as_numpy(split), start=1):
            class_name = label_names[int(sample["label"])]
            group = "selected_15_classes" if class_name in SELECTED_CLASSES else "other_classes"
            class_dir = (selected_root if group == "selected_15_classes" else other_root) / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            image_array = np.asarray(sample["image"], dtype=np.uint8)
            image = Image.fromarray(image_array).convert("RGB")
            filename = f"{index:07d}.jpg"
            image_path = class_dir / filename
            image.save(image_path, format="JPEG", quality=95, optimize=True)

            relative_path = image_path.relative_to(output_dir).as_posix()
            writer.writerow(
                {
                    "index": index,
                    "class_name": class_name,
                    "group": group,
                    "relative_path": relative_path,
                    "width": image.width,
                    "height": image.height,
                    "sha256": sha256_file(image_path),
                }
            )
            counts[class_name] += 1
            manifest_rows += 1

            if index % 1000 == 0:
                csv_file.flush()
                print(f"Exported {index:,} images...")

    selected_counts = {
        name: counts[name] for name in sorted(counts) if name in SELECTED_CLASSES
    }
    other_counts = {
        name: counts[name] for name in sorted(counts) if name not in SELECTED_CLASSES
    }
    metadata = {
        "dataset": "PlantVillage",
        "provider": "TensorFlow Datasets",
        "builder_name": builder.name,
        "builder_version": str(builder.info.version),
        "tfds_version": tfds.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "total_images_exported": manifest_rows,
        "total_classes": len(counts),
        "selected_class_names": sorted(SELECTED_CLASSES),
        "selected_class_count": len(selected_counts),
        "selected_image_count": sum(selected_counts.values()),
        "other_class_count": len(other_counts),
        "other_image_count": sum(other_counts.values()),
        "class_counts": dict(sorted(counts.items())),
        "selected_15_class_counts": selected_counts,
        "other_class_counts": other_counts,
        "manifest": "manifest.csv",
        "image_export": "JPEG quality 95; SHA-256 is calculated from exported JPEG files.",
        "important_note": (
            "This is a fresh export from the installed TFDS version. It is not evidence "
            "that the exported files are byte-for-byte or image-for-image identical to "
            "any earlier training run unless that run's original file manifest exists."
        ),
    }
    metadata_path = output_dir / "dataset_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nExport completed.")
    print(f"Output: {output_dir.resolve()}")
    print(f"Images: {manifest_rows:,} across {len(counts)} classes")
    print(
        f"Selected 15 classes: {sum(selected_counts.values()):,}; "
        f"other classes: {sum(other_counts.values()):,}"
    )
    print(f"Manifest: {manifest_path}")
    print(f"Metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
