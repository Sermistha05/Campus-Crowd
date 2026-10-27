"""Evaluation module for visual crowd counting accuracy.

This module evaluates the pretrained CSRNet model against manually verified
or annotated ground truth crowd counts across a set of test images.

Usage:
    # 1. Run evaluation with ground truth CSV:
    python src/vision/evaluate_counting.py --labels data/raw/visual/evaluation/ground_truth.csv

    # 2. Generate a blank ground truth template by scanning an image directory:
    python src/vision/evaluate_counting.py --scan-dir data/raw/visual/evaluation --create-template data/raw/visual/evaluation/ground_truth.csv

CSV Format:
    The input CSV must contain at least two columns:
    - `image_path`: Path to image file (relative to project root or absolute)
    - `actual_count`: Manually verified crowd count (integer or float; blank if unverified)

    Example:
        image_path,actual_count
        data/raw/visual/evaluation/images 1.jpg,
        data/raw/visual/evaluation/images 2.jpg,
"""

import argparse
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Ensure repository root is on sys.path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vision.estimator import VisualCrowdEstimator


EVAL_GROUND_TRUTH_PATH = ROOT / "data" / "raw" / "visual" / "evaluation" / "ground_truth.csv"
SAMPLE_GROUND_TRUTH_PATH = ROOT / "data" / "raw" / "visual" / "crowd_ground_truth_sample.csv"
DEFAULT_LABELS_PATH = EVAL_GROUND_TRUTH_PATH if EVAL_GROUND_TRUTH_PATH.is_file() else SAMPLE_GROUND_TRUTH_PATH
DEFAULT_OUTPUT_PATH = ROOT / "reports" / "results" / "crowd_count_evaluation.csv"


def natural_sort_key(path_or_str: Union[str, Path]) -> List[Union[int, str]]:
    """Generate key for natural numerical sorting (e.g., 'images 2.jpg' before 'images 10.jpg')."""
    s = str(path_or_str)
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", s)]


def create_template_labels_csv(
    output_path: Union[str, Path],
    scan_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Create a ground truth CSV template for manual image annotations.

    If scan_dir is provided, scans the directory for image files (.jpg, .jpeg, .png)
    and populates image_path with relative paths, leaving actual_count blank.

    Args:
        output_path: Destination path for the CSV template.
        scan_dir: Optional directory containing images to scan.

    Returns:
        Path object pointing to the written CSV file.
    """
    out_file = Path(output_path)
    if not out_file.is_absolute():
        out_file = ROOT / out_file
    out_file.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    if scan_dir is not None:
        s_dir = Path(scan_dir)
        if not s_dir.is_absolute():
            s_dir = ROOT / s_dir

        if s_dir.is_dir():
            image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            found_images = [
                f for f in s_dir.iterdir()
                if f.is_file() and f.suffix.lower() in image_extensions
            ]
            found_images = sorted(found_images, key=natural_sort_key)

            for img in found_images:
                try:
                    rel_path = img.relative_to(ROOT).as_posix()
                except ValueError:
                    rel_path = img.as_posix()
                rows.append({
                    "image_path": rel_path,
                    "actual_count": "",
                })

    if not rows:
        # Fallback default template if no scan directory provided or no images found
        rows = [
            {"image_path": "data/raw/visual/sample_corridor.jpg", "actual_count": 4.0},
            {"image_path": "data/raw/visual/images.jpg", "actual_count": 5.0},
        ]

    template_df = pd.DataFrame(rows)
    template_df.to_csv(out_file, index=False)
    return out_file


def load_ground_truth(labels_source: Union[str, Path, pd.DataFrame]) -> pd.DataFrame:
    """Load and validate ground truth image labels from a CSV path or DataFrame.

    Allows blank/empty actual_count entries for images pending manual annotation.

    Args:
        labels_source: Path to CSV file or existing DataFrame.

    Returns:
        Validated DataFrame with standardized 'image_path' and 'actual_count' columns.

    Raises:
        FileNotFoundError: If CSV file does not exist.
        ValueError: If required columns are missing or non-numeric non-blank values occur.
    """
    if isinstance(labels_source, pd.DataFrame):
        df = labels_source.copy()
    else:
        path = Path(labels_source)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            raise FileNotFoundError(
                f"Ground truth labels file not found: {path}.\n"
                f"Create a template with: python src/vision/evaluate_counting.py --create-template {path}"
            )
        df = pd.read_csv(path)

    # Standardize column naming
    col_map = {}
    for col in df.columns:
        norm = col.strip().lower()
        if norm in ["image", "image_path", "filepath", "path", "filename"]:
            col_map[col] = "image_path"
        elif norm in ["count", "actual_count", "ground_truth", "gt_count", "actual"]:
            col_map[col] = "actual_count"

    df = df.rename(columns=col_map)

    required = ["image_path", "actual_count"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Ground truth dataset is missing required column(s): {missing}. "
            f"Expected at least: 'image_path' and 'actual_count'. Found: {list(df.columns)}"
        )

    # Parse numeric actual_count, permitting empty/blank strings and NaN as missing
    orig_not_na = df["actual_count"].notna()
    numeric_actual = pd.to_numeric(df["actual_count"], errors="coerce")
    str_actual = df["actual_count"].astype(str).str.strip()

    # Detect values that were non-empty and non-null, yet failed numeric parsing
    invalid_mask = (
        orig_not_na &
        (str_actual != "") &
        (str_actual.str.lower() != "nan") &
        (str_actual.str.lower() != "none") &
        numeric_actual.isna()
    )
    if invalid_mask.any():
        invalid_rows = df[invalid_mask]
        raise ValueError(
            f"Found invalid non-numeric values in 'actual_count' at rows: {invalid_rows.index.tolist()}"
        )

    df["actual_count"] = numeric_actual
    return df


def evaluate_counting(
    labels: Union[str, Path, pd.DataFrame],
    weights_path: Optional[Union[str, Path]] = None,
    device: str = "cpu",
    use_mock_if_missing: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluate crowd counting accuracy against verified actual counts.

    Predicts crowd counts for every image whose file exists. Calculates error metrics
    only for rows that contain verified ground truth actual counts.

    Args:
        labels: Path to labels CSV or a DataFrame with ['image_path', 'actual_count'].
        weights_path: Optional path to serialized CSRNet weights (.pth).
        device: Computing device ('cpu' or 'cuda').
        use_mock_if_missing: If True, allows fallback if PyTorch/weights are missing.

    Returns:
        Tuple of:
            - results_df: Detailed per-image DataFrame with actual, predicted, and errors.
            - metrics: Summary dictionary containing MAE, RMSE, image counts, and error breakdowns.
    """
    df = load_ground_truth(labels)

    estimator = VisualCrowdEstimator(
        weights_path=weights_path,
        device=device,
        use_mock_if_missing=use_mock_if_missing,
    )

    records = []

    for _, row in df.iterrows():
        raw_path = Path(str(row["image_path"]).strip())
        img_file = raw_path if raw_path.is_absolute() else (ROOT / raw_path)

        actual_val = row["actual_count"]
        has_actual = not pd.isna(actual_val)
        actual = float(actual_val) if has_actual else np.nan

        # Check file existence
        if not img_file.is_file():
            records.append({
                "image_path": str(row["image_path"]),
                "actual_count": actual,
                "predicted_count": np.nan,
                "predicted_integer": np.nan,
                "absolute_error": np.nan,
                "squared_error": np.nan,
                "percentage_error": np.nan,
                "model_name": estimator.model_name,
                "status": "file_not_found",
            })
            continue

        try:
            pred = estimator.estimate(img_file, return_density_map=False)
            predicted = float(pred.estimated_count)

            if has_actual:
                abs_err = abs(actual - predicted)
                sq_err = (actual - predicted) ** 2
                pct_err = (abs_err / actual * 100.0) if actual > 0 else np.nan
                status_label = pred.status
            else:
                abs_err = np.nan
                sq_err = np.nan
                pct_err = np.nan
                status_label = "missing_actual_count"

            records.append({
                "image_path": str(row["image_path"]),
                "actual_count": actual,
                "predicted_count": round(predicted, 2),
                "predicted_integer": pred.integer_count,
                "absolute_error": round(abs_err, 3) if not np.isnan(abs_err) else np.nan,
                "squared_error": round(sq_err, 3) if not np.isnan(sq_err) else np.nan,
                "percentage_error": round(pct_err, 1) if not np.isnan(pct_err) else np.nan,
                "model_name": pred.model_name,
                "status": status_label,
            })
        except Exception as err:
            records.append({
                "image_path": str(row["image_path"]),
                "actual_count": actual,
                "predicted_count": np.nan,
                "predicted_integer": np.nan,
                "absolute_error": np.nan,
                "squared_error": np.nan,
                "percentage_error": np.nan,
                "model_name": estimator.model_name,
                "status": f"error: {err}",
            })

    results_df = pd.DataFrame(records)

    # Segregate valid predictions and ground-truth verified pairs
    valid_pred_df = results_df.dropna(subset=["predicted_count"])
    valid_gt_df = results_df.dropna(subset=["actual_count", "predicted_count"])

    missing_gt_count = int(results_df["actual_count"].isna().sum())
    missing_file_count = int((results_df["status"] == "file_not_found").sum())

    if len(valid_gt_df) > 0:
        mae = float(valid_gt_df["absolute_error"].mean())
        rmse = float(np.sqrt(valid_gt_df["squared_error"].mean()))
        mean_actual = float(valid_gt_df["actual_count"].mean())
        mean_pred = float(valid_gt_df["predicted_count"].mean())

        # Identify best cases (lowest absolute error) and largest errors
        sorted_gt = valid_gt_df.sort_values("absolute_error")
        best_cases = sorted_gt.head(3)[["image_path", "actual_count", "predicted_count", "absolute_error"]].to_dict("records")
        worst_cases = sorted_gt.tail(3).iloc[::-1][["image_path", "actual_count", "predicted_count", "absolute_error"]].to_dict("records")
    else:
        mae = float("nan")
        rmse = float("nan")
        mean_actual = float("nan")
        mean_pred = float(valid_pred_df["predicted_count"].mean()) if len(valid_pred_df) > 0 else float("nan")
        best_cases = []
        worst_cases = []

    metrics = {
        "total_images": len(results_df),
        "images_with_predictions": len(valid_pred_df),
        "evaluated_with_ground_truth": len(valid_gt_df),
        "missing_ground_truth_count": missing_gt_count,
        "missing_files_count": missing_file_count,
        "MAE": round(mae, 3) if not np.isnan(mae) else float("nan"),
        "RMSE": round(rmse, 3) if not np.isnan(rmse) else float("nan"),
        "mean_actual": round(mean_actual, 3) if not np.isnan(mean_actual) else float("nan"),
        "mean_predicted": round(mean_pred, 3) if not np.isnan(mean_pred) else float("nan"),
        "best_cases": best_cases,
        "worst_cases": worst_cases,
    }

    return results_df, metrics


def print_evaluation_summary(results_df: pd.DataFrame, metrics: Dict[str, Any]) -> None:
    """Format and display evaluation results to stdout."""
    print("\n" + "=" * 78)
    print("VISUAL CROWD COUNTING EVALUATION SUMMARY (CSRNet)")
    print("=" * 78)

    # Format table for clean display
    display_df = results_df.copy()
    display_df["actual_count"] = display_df["actual_count"].apply(
        lambda v: f"{v:.1f}" if not pd.isna(v) else "(blank)"
    )
    display_df["predicted_count"] = display_df["predicted_count"].apply(
        lambda v: f"{v:.2f}" if not pd.isna(v) else "N/A"
    )
    display_df["absolute_error"] = display_df["absolute_error"].apply(
        lambda v: f"{v:.2f}" if not pd.isna(v) else "N/A"
    )

    display_cols = [
        "image_path",
        "actual_count",
        "predicted_count",
        "absolute_error",
        "status",
    ]
    print(display_df[display_cols].to_string(index=False))

    print("-" * 78)
    print(f"Total Test Images Specified   : {metrics['total_images']}")
    print(f"Images Successfully Predicted : {metrics['images_with_predictions']} / {metrics['total_images']}")
    print(f"Images with Actual Counts     : {metrics['evaluated_with_ground_truth']} / {metrics['total_images']}")

    if metrics["missing_files_count"] > 0:
        print(f"⚠️  Missing Image Files        : {metrics['missing_files_count']} file(s) not found on disk")

    if metrics["evaluated_with_ground_truth"] == 0:
        print("\n" + "!" * 78)
        print("NOTICE: ACTUAL COUNTS ARE MISSING — ACCURACY METRICS WITHHELD")
        print("!" * 78)
        print(f"All {metrics['missing_ground_truth_count']} actual count entries in the CSV are currently blank.")
        print("To avoid calculating misleading accuracy numbers (such as zero error or false MAE),")
        print("evaluation metrics will be computed once you manually enter verified counts.")
        print("\nHow to complete the evaluation:")
        print("  1. Open the CSV file: data/raw/visual/evaluation/ground_truth.csv")
        print("  2. In the 'actual_count' column, enter the verified number of people for each image.")
        print("  3. Save the file and re-run:")
        print("     python src/vision/evaluate_counting.py --labels data/raw/visual/evaluation/ground_truth.csv")
        print("=" * 78 + "\n")
        return

    # If ground-truth counts are available, report accuracy metrics
    print(f"Mean Actual Ground Truth      : {metrics['mean_actual']:.2f} people")
    print(f"Mean Predicted Count          : {metrics['mean_predicted']:.2f} people")
    print(f"Overall MAE (Mean Abs Error)  : {metrics['MAE']:.3f} people")
    print(f"Overall RMSE (Root Mean Sq)   : {metrics['RMSE']:.3f} people")

    if metrics["missing_ground_truth_count"] > 0:
        print(f"ℹ️  Pending Verification       : {metrics['missing_ground_truth_count']} image(s) missing actual counts")

    # Best-performing cases
    if metrics["best_cases"]:
        print("\n--- Best-Performing Predictions (Lowest Error) ---")
        for item in metrics["best_cases"]:
            print(
                f"  • {item['image_path']}: actual={item['actual_count']}, "
                f"predicted={item['predicted_count']:.2f} (Error: {item['absolute_error']:.2f})"
            )

    # Largest error cases
    if metrics["worst_cases"]:
        print("\n--- Largest Discrepancies (Highest Error) ---")
        for item in metrics["worst_cases"]:
            print(
                f"  • {item['image_path']}: actual={item['actual_count']}, "
                f"predicted={item['predicted_count']:.2f} (Error: {item['absolute_error']:.2f})"
            )

    print("=" * 78 + "\n")


def main():
    """Command-line interface for visual crowd evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate CSRNet visual crowd estimation against manually verified counts."
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=str(DEFAULT_LABELS_PATH),
        help="Path to CSV containing image_path and actual_count columns.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional path to CSRNet weights (.pth). Defaults to configs/config.yaml.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_PATH),
        help="Path to save evaluation results CSV.",
    )
    parser.add_argument(
        "--create-template",
        type=str,
        default=None,
        help="Generate a blank ground truth CSV template at the specified path and exit.",
    )
    parser.add_argument(
        "--scan-dir",
        type=str,
        default=None,
        help="Optional image directory to scan when generating a template.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Compute device for neural inference.",
    )

    args = parser.parse_args()

    # Handle template generation
    if args.create_template:
        out = create_template_labels_csv(args.create_template, scan_dir=args.scan_dir)
        print(f"Created ground truth template at: {out}")
        return

    # Check if labels file exists
    labels_path = Path(args.labels)
    if not labels_path.is_absolute():
        labels_path = ROOT / labels_path

    if not labels_path.is_file():
        print(f"Labels file not found at '{labels_path}'.")
        scan_target = ROOT / "data" / "raw" / "visual" / "evaluation"
        print(f"Creating ground truth template by scanning: {scan_target}...")
        labels_path = create_template_labels_csv(labels_path, scan_dir=scan_target)
        print(f"Ground truth template created at: {labels_path}")

    # Run evaluation
    results_df, metrics = evaluate_counting(
        labels=labels_path,
        weights_path=args.weights,
        device=args.device,
        use_mock_if_missing=True,
    )

    # Display results
    print_evaluation_summary(results_df, metrics)

    # Save detailed CSV
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_path, index=False)
    print(f"Saved detailed evaluation records to: {out_path}\n")


if __name__ == "__main__":
    main()
