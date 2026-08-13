"""Validate image paths referenced by an M3Diff annotation file."""

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check that every image path in a JSON annotation exists."
    )
    parser.add_argument("--annotation", required=True, type=Path)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument(
        "--max-missing",
        type=int,
        default=20,
        help="maximum number of missing paths to print (default: 20)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    annotation = args.annotation.expanduser().resolve()
    image_root = args.image_root.expanduser().resolve()

    if args.max_missing < 0:
        raise ValueError("--max-missing must be non-negative")
    if not annotation.is_file():
        raise FileNotFoundError(f"Annotation file not found: {annotation}")
    if not image_root.is_dir():
        raise NotADirectoryError(f"Image root not found: {image_root}")

    with annotation.open(encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list):
        raise ValueError("Annotation root must be a JSON array")

    checked = 0
    missing = 0
    shown = 0
    for record_number, record in enumerate(records, start=1):
        image_paths = record.get("image", [])
        if isinstance(image_paths, str):
            image_paths = [image_paths]
        if not isinstance(image_paths, list):
            raise ValueError(f"Record {record_number} has a non-list image field")

        for relative_path in image_paths:
            if not isinstance(relative_path, str):
                raise ValueError(f"Record {record_number} has a non-string image path")
            path = Path(relative_path)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(
                    f"Record {record_number} has an unsafe image path: {relative_path}"
                )
            checked += 1
            if not (image_root / path).is_file():
                missing += 1
                if shown < args.max_missing:
                    print(f"MISSING record={record_number}: {relative_path}")
                    shown += 1

    print(f"Checked {checked} image references across {len(records)} records.")
    if missing:
        raise SystemExit(f"Missing {missing} image files under {image_root}")
    print("All referenced image files exist.")


if __name__ == "__main__":
    main()
