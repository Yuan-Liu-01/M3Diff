"""Evaluate generated captions with the COCO caption metrics."""

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a prediction file against a reference file."
    )
    parser.add_argument(
        "--reference",
        required=True,
        type=Path,
        help="path to the reference JSON file",
    )
    parser.add_argument(
        "--prediction",
        required=True,
        type=Path,
        help="path to the model prediction file (.json or .jsonl)",
    )
    return parser.parse_args()


def load_predictions(prediction_file: Path) -> list[dict]:
    """Load COCO predictions from a JSON array or a JSON Lines file."""
    if prediction_file.suffix.lower() == ".jsonl":
        predictions = []
        with prediction_file.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    predictions.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON on line {line_number} of {prediction_file}: {error}"
                    ) from error
    elif prediction_file.suffix.lower() == ".json":
        with prediction_file.open(encoding="utf-8") as file:
            predictions = json.load(file)
    else:
        raise ValueError(
            f"Unsupported prediction format: {prediction_file.suffix or '<none>'}. "
            "Expected .json or .jsonl."
        )

    if not isinstance(predictions, list):
        raise ValueError("The prediction file must contain a list of COCO results.")
    return predictions


def evaluate(reference_file: Path, prediction_file: Path) -> dict[str, float]:
    """Run COCO caption evaluation and return the metric scores."""
    from pycocoevalcap.eval import COCOEvalCap
    from pycocotools.coco import COCO

    if not reference_file.is_file():
        raise FileNotFoundError(f"Reference file not found: {reference_file}")
    if not prediction_file.is_file():
        raise FileNotFoundError(f"Prediction file not found: {prediction_file}")

    coco = COCO(str(reference_file))
    coco_result = coco.loadRes(load_predictions(prediction_file))
    evaluator = COCOEvalCap(coco, coco_result)
    evaluator.params["image_id"] = coco_result.getImgIds()
    evaluator.evaluate()
    return evaluator.eval


def main() -> None:
    args = parse_args()
    reference_file = args.reference.expanduser().resolve()
    prediction_file = args.prediction.expanduser().resolve()
    scores = evaluate(reference_file, prediction_file)
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
