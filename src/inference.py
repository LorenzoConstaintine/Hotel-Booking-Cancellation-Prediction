"""Batch inference entrypoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import FINAL_DIR, RAW_DATA_PATH
from src.preprocess import transform


DEFAULT_MODEL_PATH = FINAL_DIR / "final_model.joblib"
DEFAULT_OUTPUT_PATH = FINAL_DIR / "final_predictions.csv"


def run_inference(
    input_path: Path = RAW_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    bundle = joblib.load(model_path)
    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    threshold = float(bundle["threshold"])

    raw_df = pd.read_csv(input_path)
    x = transform(raw_df, preprocessor)
    probabilities = model.predict_proba(x)[:, 1]
    labels = (probabilities >= threshold).astype(int)

    output = pd.DataFrame(
        {
            "row_index": raw_df.index,
            "prediction_probability": probabilities,
            "prediction_label": labels,
            "threshold": threshold,
            "model_name": bundle.get("model_name", "final_model"),
        }
    )
    if "is_canceled" in raw_df.columns:
        output["true_label"] = raw_df["is_canceled"].to_numpy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"predictions: {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run batch inference with the finalized model.")
    parser.add_argument("--input", type=Path, default=RAW_DATA_PATH, help="Input raw CSV path.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Final model bundle path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output predictions CSV path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_inference(args.input, args.model, args.output)


if __name__ == "__main__":
    main()
