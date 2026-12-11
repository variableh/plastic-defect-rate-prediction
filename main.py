"""Command-line entry point for training and predicting."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from plastic_defect.config import DATA_PATH, OUTPUT_DIR, PREDICTION_DIR
from plastic_defect.data import clean_and_build_target, load_excel, temporal_split
from plastic_defect.modeling import train_evaluate
from plastic_defect.predict import predict_orders


def main() -> None:
    parser = argparse.ArgumentParser(description="Plastic rejection-rate prediction")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train", help="Train, select, and evaluate models")
    predict_parser = commands.add_parser("predict", help="Predict new orders from model features")
    predict_parser.add_argument("--input", required=True, help="CSV containing the ten model features")
    predict_parser.add_argument("--output", required=True, help="Destination prediction CSV")
    args = parser.parse_args()

    if args.command == "train":
        frame, quality = clean_and_build_target(load_excel(DATA_PATH))
        split = temporal_split(frame)
        results = train_evaluate(split, OUTPUT_DIR)
        print("Data quality counts:", quality)
        print(results["comparison"].to_string(index=False))
        print("Selected model:", results["selected_model"])
        print("Test error analysis:", results["error_summary"])
        return

    input_frame = pd.read_csv(args.input)
    output = predict_orders(input_frame)
    # Create the requested parent directory when needed.
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    result = input_frame.copy()
    result["predicted_rejection_rate"] = output["predicted_rejection_rate"].to_numpy()
    result.to_csv(target, index=False)
    print(f"Wrote {len(result)} predictions to {target}")


if __name__ == "__main__":
    main()
