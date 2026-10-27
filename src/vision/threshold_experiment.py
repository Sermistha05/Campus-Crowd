"""Offline density-map threshold sensitivity experiment.

This module conducts an offline sensitivity study across candidate density-map
filtering thresholds (e.g. 0.001, 0.002, 0.003, 0.004) on the 13-image evaluation benchmark.

PURPOSE:
Investigate whether suppressing low-magnitude positive diffuse background noise
and negative residuals improves overall crowd counting accuracy (MAE/RMSE) and
alleviates false-positive accumulation in sparse scenes (such as images 9.jpg)
without excessively truncating head densities in dense scenes (images 11.jpg and 12.jpg).

NOTE:
This is an isolated offline research experiment. It does NOT modify model weights,
alter the production estimator, or change the baseline evaluation CSV.
"""

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch

# Ensure repository root is on sys.path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vision.estimator import VisualCrowdEstimator
from src.vision.evaluate_counting import load_ground_truth
from src.vision.density_map import density_map_to_count, unpad_density_map
from src.vision.preprocess import preprocess_image_for_model


DEFAULT_LABELS_PATH = ROOT / "data" / "raw" / "visual" / "evaluation" / "ground_truth.csv"
DEFAULT_OUTPUT_CSV = ROOT / "reports" / "results" / "threshold_sensitivity_experiment.csv"
DEFAULT_SUMMARY_CSV = ROOT / "reports" / "results" / "threshold_sensitivity_summary.csv"
DEFAULT_THRESHOLDS = [0.001, 0.002, 0.003, 0.004]


def apply_density_threshold(
    density_map: Optional[np.ndarray],
    threshold: float,
) -> np.ndarray:
    """Apply a hard threshold to a 2D density map, suppressing values below threshold to 0.0.

    Handling of Negative Values:
        CSRNet outputs unconstrained linear real values where background noise fluctuates
        symmetrically around zero. When threshold > 0 (e.g. 0.001 to 0.004), all negative
        residuals (D < 0) are strictly below the threshold, so they are cleanly suppressed
        to 0.0 along with diffuse positive background noise.

    Args:
        density_map: 2D NumPy array of spatial density values.
        threshold: Minimum density cutoff. Values < threshold are set to 0.0.

    Returns:
        Filtered density map with low-magnitude noise and negative values set to 0.0.
    """
    if density_map is None:
        return np.array([], dtype=np.float32)

    # Values >= threshold are preserved; values < threshold (including negative) become 0.0
    return np.where(density_map >= threshold, density_map, 0.0).astype(np.float32)


def thresholded_density_to_count(
    density_map: Optional[np.ndarray],
    threshold: float = 0.0,
) -> float:
    """Calculate predicted crowd count after applying threshold suppression.

    Args:
        density_map: 2D NumPy array of raw density values.
        threshold: Cutoff value below which density is suppressed. If 0.0,
                   matches the standard raw spatial integral (clamped at 0.0).

    Returns:
        Predicted crowd count (float).
    """
    if density_map is None or density_map.size == 0:
        return 0.0

    if threshold <= 0.0:
        return density_map_to_count(density_map)

    filtered_dmap = apply_density_threshold(density_map, threshold)
    return float(np.sum(filtered_dmap))


def run_threshold_experiment(
    labels_path: Union[str, Path] = DEFAULT_LABELS_PATH,
    thresholds: List[float] = DEFAULT_THRESHOLDS,
    weights_path: Optional[Union[str, Path]] = None,
    device: str = "cpu",
    output_csv: Optional[Union[str, Path]] = DEFAULT_OUTPUT_CSV,
    summary_csv: Optional[Union[str, Path]] = DEFAULT_SUMMARY_CSV,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Execute threshold sensitivity experiment on all labeled images.

    Args:
        labels_path: Path to ground_truth.csv.
        thresholds: List of candidate cutoff thresholds.
        weights_path: Optional weights file path.
        device: 'cpu' or 'cuda'.
        output_csv: Path to save per-image predictions CSV.
        summary_csv: Path to save summary metrics CSV.

    Returns:
        Tuple of (per_image_df, summary_metrics_df).
    """
    df = load_ground_truth(labels_path)
    estimator = VisualCrowdEstimator(weights_path=weights_path, device=device)

    all_thresholds = [0.0] + list(thresholds)  # 0.0 represents untouched baseline

    # Precompute raw density maps for each image to ensure fair and fast comparison
    image_data = []
    for _, row in df.iterrows():
        raw_p = Path(str(row["image_path"]).strip())
        img_p = raw_p if raw_p.is_absolute() else (ROOT / raw_p)
        actual = float(row["actual_count"])

        if not img_p.is_file():
            continue

        tensor, _, pad_info = preprocess_image_for_model(img_p, multiple=8)
        input_tensor = torch.from_numpy(tensor).unsqueeze(0).to(device)

        with torch.no_grad():
            raw_out = estimator.model(input_tensor).squeeze().cpu().numpy()
            dmap = unpad_density_map(raw_out, pad_info, downsample_factor=8)

        image_data.append({
            "image_path": str(row["image_path"]),
            "actual_count": actual,
            "raw_dmap": dmap,
        })

    # 1. Compute per-image counts and errors across all thresholds
    records = []
    for item in image_data:
        dmap = item["raw_dmap"]
        actual = item["actual_count"]

        row_record = {
            "image_path": item["image_path"],
            "actual_count": actual,
        }

        for th in all_thresholds:
            col_tag = "baseline" if th == 0.0 else f"th_{th:.3f}"
            pred_count = thresholded_density_to_count(dmap, threshold=th)
            abs_err = abs(actual - pred_count)

            row_record[f"pred_{col_tag}"] = round(pred_count, 2)
            row_record[f"err_{col_tag}"] = round(abs_err, 3)

        records.append(row_record)

    per_image_df = pd.DataFrame(records)

    # 2. Compute summary metrics for each threshold
    summary_rows = []
    for th in all_thresholds:
        col_tag = "baseline" if th == 0.0 else f"th_{th:.3f}"
        preds = per_image_df[f"pred_{col_tag}"]
        errors = per_image_df[f"err_{col_tag}"]
        actuals = per_image_df["actual_count"]

        mae = float(errors.mean())
        rmse = float(np.sqrt(((actuals - preds) ** 2).mean()))

        # Specific target images
        img9_row = per_image_df[per_image_df["image_path"].str.contains("images 9", na=False)]
        img11_row = per_image_df[per_image_df["image_path"].str.contains("images 11", na=False)]
        img12_row = per_image_df[per_image_df["image_path"].str.contains("images 12", na=False)]

        img9_pred = float(img9_row[f"pred_{col_tag}"].iloc[0]) if len(img9_row) > 0 else np.nan
        img9_err = float(img9_row[f"err_{col_tag}"].iloc[0]) if len(img9_row) > 0 else np.nan

        img11_pred = float(img11_row[f"pred_{col_tag}"].iloc[0]) if len(img11_row) > 0 else np.nan
        img11_err = float(img11_row[f"err_{col_tag}"].iloc[0]) if len(img11_row) > 0 else np.nan

        img12_pred = float(img12_row[f"pred_{col_tag}"].iloc[0]) if len(img12_row) > 0 else np.nan
        img12_err = float(img12_row[f"err_{col_tag}"].iloc[0]) if len(img12_row) > 0 else np.nan

        summary_rows.append({
            "threshold": "Baseline (None)" if th == 0.0 else f"{th:.3f}",
            "cutoff_value": th,
            "overall_MAE": round(mae, 3),
            "overall_RMSE": round(rmse, 3),
            "mae_delta_vs_baseline": round(mae - summary_rows[0]["overall_MAE"], 3) if summary_rows else 0.0,
            "img9_pred (Actual: 5)": img9_pred,
            "img9_error": img9_err,
            "img11_pred (Actual: 27)": img11_pred,
            "img11_error": img11_err,
            "img12_pred (Actual: 20)": img12_pred,
            "img12_error": img12_err,
        })

    summary_df = pd.DataFrame(summary_rows)

    # Save to CSV files
    if output_csv:
        out_p = Path(output_csv)
        if not out_p.is_absolute():
            out_p = ROOT / out_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        per_image_df.to_csv(out_p, index=False)

    if summary_csv:
        sum_p = Path(summary_csv)
        if not sum_p.is_absolute():
            sum_p = ROOT / sum_p
        sum_p.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(sum_p, index=False)

    return per_image_df, summary_df


def print_experiment_results(summary_df: pd.DataFrame, per_image_df: pd.DataFrame) -> None:
    """Print readable terminal output of experiment findings."""
    print("\n" + "=" * 90)
    print("DENSITY-MAP THRESHOLD SENSITIVITY EXPERIMENT (CSRNet)")
    print("=" * 90)
    print("Evaluation Dataset: 13 Images (data/raw/visual/evaluation/ground_truth.csv)")
    print("Handling of Negative Values: Values < threshold (including negative residuals) suppressed to 0.0")
    print("-" * 90)
    print(summary_df.to_string(index=False))
    print("=" * 90 + "\n")


def main():
    """CLI runner for threshold sensitivity experiment."""
    parser = argparse.ArgumentParser(
        description="Run offline density-map threshold sensitivity experiment."
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=str(DEFAULT_LABELS_PATH),
        help="Path to labeled evaluation ground_truth.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_CSV),
        help="Path to save per-image experiment CSV",
    )
    parser.add_argument(
        "--summary",
        type=str,
        default=str(DEFAULT_SUMMARY_CSV),
        help="Path to save summary experiment CSV",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Compute device for neural inference.",
    )

    args = parser.parse_args()

    per_image_df, summary_df = run_threshold_experiment(
        labels_path=args.labels,
        thresholds=DEFAULT_THRESHOLDS,
        device=args.device,
        output_csv=args.output,
        summary_csv=args.summary,
    )

    print_experiment_results(summary_df, per_image_df)
    print(f"Per-image results saved to: {args.output}")
    print(f"Summary results saved to:   {args.summary}\n")


if __name__ == "__main__":
    main()
