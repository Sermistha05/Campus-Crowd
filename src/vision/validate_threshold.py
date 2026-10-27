"""Validation workflow for candidate density-map threshold (tau = 0.002) on unseen images.

This module validates the candidate density-map cutoff threshold (tau = 0.002)
against raw CSRNet predictions on a separate validation dataset of unseen images.

PURPOSE:
Confirm whether suppressing diffuse background noise below tau = 0.002 generalizes
to new, unseen camera views without overfitting to the initial 13-image evaluation set.

WORKFLOW:
1. Ingests unseen test images and ground truth from data/raw/visual/validation/ground_truth_validation.csv.
2. Compares raw CSRNet density integration against thresholded integration (tau = 0.002).
3. Evaluates accuracy metrics (MAE, RMSE, per-image errors) overall and stratified
   by scene category (sparse vs. dense).
4. Withholds misleading accuracy metrics if actual ground-truth counts are blank/missing.
5. Saves all results to separate validation reports under reports/results/.
"""

import argparse
from pathlib import Path
import re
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
from src.vision.density_map import unpad_density_map
from src.vision.preprocess import preprocess_image_for_model
from src.vision.threshold_experiment import (
    apply_density_threshold,
    thresholded_density_to_count,
)

CANDIDATE_THRESHOLD = 0.002
DEFAULT_VALIDATION_DIR = ROOT / "data" / "raw" / "visual" / "validation"
DEFAULT_LABELS_PATH = DEFAULT_VALIDATION_DIR / "ground_truth_validation.csv"
DEFAULT_OUTPUT_RESULTS = ROOT / "reports" / "results" / "threshold_validation_results.csv"
DEFAULT_OUTPUT_SUMMARY = ROOT / "reports" / "results" / "threshold_validation_summary.csv"


def natural_sort_key(path_or_str: Union[str, Path]) -> List[Union[int, str]]:
    """Natural alphanumeric sort key (e.g. 'val_2.jpg' before 'val_10.jpg')."""
    s = str(path_or_str)
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", s)]


def create_validation_template(
    output_path: Union[str, Path] = DEFAULT_LABELS_PATH,
    scan_dir: Optional[Union[str, Path]] = DEFAULT_VALIDATION_DIR,
) -> Path:
    """Create a ground_truth_validation.csv template for unseen validation images.

    Args:
        output_path: Destination path for the CSV template.
        scan_dir: Directory containing unseen validation images to discover.

    Returns:
        Path object pointing to the written CSV.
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
                    rel_p = img.relative_to(ROOT).as_posix()
                except ValueError:
                    rel_p = img.as_posix()
                rows.append({
                    "image_path": rel_p,
                    "actual_count": "",
                    "scene_type": "",  # "sparse" or "dense"
                    "notes": "Unseen validation image",
                })

    if not rows:
        # Default starter row with the independent corridor sample
        rows = [
            {
                "image_path": "data/raw/visual/sample_corridor.jpg",
                "actual_count": 4.0,
                "scene_type": "sparse",
                "notes": "Corridor walkway benchmark sample",
            }
        ]

    template_df = pd.DataFrame(rows)
    template_df.to_csv(out_file, index=False)
    return out_file


def categorize_scene(actual_count: Optional[float], user_scene_type: Optional[str] = None) -> str:
    """Classify an image into 'sparse' vs 'dense' based on actual count or user label."""
    if user_scene_type and str(user_scene_type).strip().lower() in ["sparse", "dense", "medium"]:
        return str(user_scene_type).strip().lower()
    if pd.isna(actual_count):
        return "unspecified"
    return "sparse" if float(actual_count) <= 10.0 else "dense"


def validate_candidate_threshold(
    labels: Union[str, Path, pd.DataFrame],
    threshold: float = CANDIDATE_THRESHOLD,
    weights_path: Optional[Union[str, Path]] = None,
    device: str = "cpu",
    use_mock_if_missing: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate candidate threshold against raw CSRNet on unseen images.

    Args:
        labels: Path to ground_truth_validation.csv or a DataFrame.
        threshold: Candidate cutoff threshold to validate (default: 0.002).
        weights_path: Optional path to CSRNet model weights.
        device: Computing device ('cpu' or 'cuda').
        use_mock_if_missing: Fall back if PyTorch or weights are missing.

    Returns:
        Tuple of (per_image_results_df, summary_metrics_dict).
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

        user_scene = str(row["scene_type"]).strip() if "scene_type" in row and not pd.isna(row["scene_type"]) else None
        scene_type = categorize_scene(actual, user_scene)

        # Check if file exists on disk
        if not img_file.is_file():
            records.append({
                "image_path": str(row["image_path"]),
                "scene_type": scene_type,
                "actual_count": actual,
                "raw_pred": np.nan,
                "thresholded_pred": np.nan,
                "raw_abs_error": np.nan,
                "thresholded_abs_error": np.nan,
                "error_delta": np.nan,
                "threshold_helped": False,
                "status": "file_not_found",
            })
            continue

        try:
            tensor, _, pad_info = preprocess_image_for_model(img_file, multiple=8)
            input_tensor = torch.from_numpy(tensor).unsqueeze(0).to(device)

            with torch.no_grad():
                raw_out = estimator.model(input_tensor).squeeze().cpu().numpy()
                dmap = unpad_density_map(raw_out, pad_info, downsample_factor=8)

            raw_count = thresholded_density_to_count(dmap, threshold=0.0)
            th_count = thresholded_density_to_count(dmap, threshold=threshold)

            if has_actual:
                raw_err = abs(actual - raw_count)
                th_err = abs(actual - th_count)
                err_delta = th_err - raw_err  # Negative indicates threshold improved accuracy
                helped = bool(th_err < raw_err)
                status_label = "success"
            else:
                raw_err = np.nan
                th_err = np.nan
                err_delta = np.nan
                helped = False
                status_label = "missing_actual_count"

            records.append({
                "image_path": str(row["image_path"]),
                "scene_type": scene_type,
                "actual_count": actual,
                "raw_pred": round(raw_count, 2),
                "thresholded_pred": round(th_count, 2),
                "raw_abs_error": round(raw_err, 3) if not np.isnan(raw_err) else np.nan,
                "thresholded_abs_error": round(th_err, 3) if not np.isnan(th_err) else np.nan,
                "error_delta": round(err_delta, 3) if not np.isnan(err_delta) else np.nan,
                "threshold_helped": helped,
                "status": status_label,
            })

        except Exception as err:
            records.append({
                "image_path": str(row["image_path"]),
                "scene_type": scene_type,
                "actual_count": actual,
                "raw_pred": np.nan,
                "thresholded_pred": np.nan,
                "raw_abs_error": np.nan,
                "thresholded_abs_error": np.nan,
                "error_delta": np.nan,
                "threshold_helped": False,
                "status": f"error: {err}",
            })

    results_df = pd.DataFrame(records)

    # Compute overall and stratified metrics
    valid_gt = results_df.dropna(subset=["actual_count", "raw_pred"])
    missing_gt_count = int(results_df["actual_count"].isna().sum())
    missing_files_count = int((results_df["status"] == "file_not_found").sum())

    if len(valid_gt) > 0:
        actuals = valid_gt["actual_count"]
        raw_preds = valid_gt["raw_pred"]
        th_preds = valid_gt["thresholded_pred"]

        overall_raw_mae = float(valid_gt["raw_abs_error"].mean())
        overall_th_mae = float(valid_gt["thresholded_abs_error"].mean())
        overall_mae_delta = overall_th_mae - overall_raw_mae

        overall_raw_rmse = float(np.sqrt(((actuals - raw_preds) ** 2).mean()))
        overall_th_rmse = float(np.sqrt(((actuals - th_preds) ** 2).mean()))

        helped_count = int((valid_gt["thresholded_abs_error"] < valid_gt["raw_abs_error"]).sum())
        worsened_count = int((valid_gt["thresholded_abs_error"] > valid_gt["raw_abs_error"]).sum())
        tied_count = len(valid_gt) - helped_count - worsened_count

        # Stratified: Sparse vs. Dense scenes
        sparse_gt = valid_gt[valid_gt["scene_type"] == "sparse"]
        dense_gt = valid_gt[valid_gt["scene_type"] == "dense"]

        sparse_raw_mae = float(sparse_gt["raw_abs_error"].mean()) if len(sparse_gt) > 0 else np.nan
        sparse_th_mae = float(sparse_gt["thresholded_abs_error"].mean()) if len(sparse_gt) > 0 else np.nan

        dense_raw_mae = float(dense_gt["raw_abs_error"].mean()) if len(dense_gt) > 0 else np.nan
        dense_th_mae = float(dense_gt["thresholded_abs_error"].mean()) if len(dense_gt) > 0 else np.nan

    else:
        overall_raw_mae = np.nan
        overall_th_mae = np.nan
        overall_mae_delta = np.nan
        overall_raw_rmse = np.nan
        overall_th_rmse = np.nan
        helped_count = 0
        worsened_count = 0
        tied_count = 0
        sparse_raw_mae = np.nan
        sparse_th_mae = np.nan
        dense_raw_mae = np.nan
        dense_th_mae = np.nan

    metrics = {
        "candidate_threshold": threshold,
        "total_validation_images": len(results_df),
        "evaluated_with_ground_truth": len(valid_gt),
        "missing_ground_truth_count": missing_gt_count,
        "missing_files_count": missing_files_count,
        "overall_raw_mae": round(overall_raw_mae, 3) if not np.isnan(overall_raw_mae) else np.nan,
        "overall_thresholded_mae": round(overall_th_mae, 3) if not np.isnan(overall_th_mae) else np.nan,
        "overall_mae_delta": round(overall_mae_delta, 3) if not np.isnan(overall_mae_delta) else np.nan,
        "overall_raw_rmse": round(overall_raw_rmse, 3) if not np.isnan(overall_raw_rmse) else np.nan,
        "overall_thresholded_rmse": round(overall_th_rmse, 3) if not np.isnan(overall_th_rmse) else np.nan,
        "sparse_count": len(valid_gt[valid_gt["scene_type"] == "sparse"]),
        "sparse_raw_mae": round(sparse_raw_mae, 3) if not np.isnan(sparse_raw_mae) else np.nan,
        "sparse_thresholded_mae": round(sparse_th_mae, 3) if not np.isnan(sparse_th_mae) else np.nan,
        "dense_count": len(valid_gt[valid_gt["scene_type"] == "dense"]),
        "dense_raw_mae": round(dense_raw_mae, 3) if not np.isnan(dense_raw_mae) else np.nan,
        "dense_thresholded_mae": round(dense_th_mae, 3) if not np.isnan(dense_th_mae) else np.nan,
        "images_helped_by_threshold": helped_count,
        "images_worsened_by_threshold": worsened_count,
        "images_neutral": tied_count,
    }

    return results_df, metrics


def print_validation_report(results_df: pd.DataFrame, metrics: Dict[str, Any]) -> None:
    """Format and display validation report to stdout."""
    print("\n" + "=" * 90)
    print(f"CSRNet THRESHOLD CANDIDATE (tau = {metrics['candidate_threshold']}) VALIDATION REPORT")
    print("=" * 90)

    display_df = results_df.copy()
    display_df["actual_count"] = display_df["actual_count"].apply(
        lambda v: f"{v:.1f}" if not pd.isna(v) else "(blank)"
    )
    display_df["raw_pred"] = display_df["raw_pred"].apply(
        lambda v: f"{v:.2f}" if not pd.isna(v) else "N/A"
    )
    display_df["thresholded_pred"] = display_df["thresholded_pred"].apply(
        lambda v: f"{v:.2f}" if not pd.isna(v) else "N/A"
    )
    display_df["raw_abs_error"] = display_df["raw_abs_error"].apply(
        lambda v: f"{v:.2f}" if not pd.isna(v) else "N/A"
    )
    display_df["thresholded_abs_error"] = display_df["thresholded_abs_error"].apply(
        lambda v: f"{v:.2f}" if not pd.isna(v) else "N/A"
    )

    display_cols = [
        "image_path",
        "scene_type",
        "actual_count",
        "raw_pred",
        "thresholded_pred",
        "raw_abs_error",
        "thresholded_abs_error",
        "status",
    ]
    print(display_df[display_cols].to_string(index=False))

    print("-" * 90)
    print(f"Validation Images Evaluated   : {metrics['evaluated_with_ground_truth']} / {metrics['total_validation_images']}")

    if metrics["missing_files_count"] > 0:
        print(f"⚠️  Missing Image Files        : {metrics['missing_files_count']} file(s) not found on disk")

    if metrics["evaluated_with_ground_truth"] == 0:
        print("\n" + "!" * 90)
        print("ACTION REQUIRED: UNSEEN VALIDATION IMAGES & COUNTS PENDING")
        print("!" * 90)
        print("The validation workflow is ready, but no verified ground-truth counts were found.")
        print("To complete validation on unseen images:")
        print("  1. Copy 5–15 new test photos into: data/raw/visual/validation/")
        print("  2. Open the CSV file: data/raw/visual/validation/ground_truth_validation.csv")
        print("  3. Enter image paths, actual crowd counts, and scene_type ('sparse' or 'dense').")
        print("  4. Re-run: python src/vision/validate_threshold.py")
        print("=" * 90 + "\n")
        return

    # Accuracy comparison
    print(f"\n--- Overall Performance Comparison (tau = {metrics['candidate_threshold']}) ---")
    print(f"  Raw Baseline MAE            : {metrics['overall_raw_mae']:.3f} people")
    print(f"  Thresholded (tau={metrics['candidate_threshold']}) MAE : {metrics['overall_thresholded_mae']:.3f} people")
    delta_symbol = "↓ (Improved)" if metrics["overall_mae_delta"] < 0 else "↑ (Worsened)"
    print(f"  MAE Delta                   : {metrics['overall_mae_delta']:+.3f} people {delta_symbol}")
    print(f"  Raw Baseline RMSE           : {metrics['overall_raw_rmse']:.3f} people")
    print(f"  Thresholded RMSE            : {metrics['overall_thresholded_rmse']:.3f} people")
    print(f"  Images Improved vs Worsened : {metrics['images_helped_by_threshold']} helped, {metrics['images_worsened_by_threshold']} worsened, {metrics['images_neutral']} tied")

    # Stratified breakdown
    print("\n--- Stratified Scene Breakdown ---")
    if metrics["sparse_count"] > 0:
        print(f"  Sparse Scenes (<=10 people, N={metrics['sparse_count']}):")
        print(f"    Raw MAE: {metrics['sparse_raw_mae']:.3f}  -->  Thresholded MAE: {metrics['sparse_thresholded_mae']:.3f}")
    if metrics["dense_count"] > 0:
        print(f"  Dense Scenes (>10 people, N={metrics['dense_count']}):")
        print(f"    Raw MAE: {metrics['dense_raw_mae']:.3f}  -->  Thresholded MAE: {metrics['dense_thresholded_mae']:.3f}")

    print("=" * 90 + "\n")


def main():
    """CLI runner for candidate threshold validation."""
    parser = argparse.ArgumentParser(
        description="Validate CSRNet candidate threshold (tau = 0.002) on unseen images."
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=str(DEFAULT_LABELS_PATH),
        help="Path to validation ground_truth_validation.csv",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=CANDIDATE_THRESHOLD,
        help="Candidate cutoff threshold to validate (default: 0.002).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional path to CSRNet model weights (.pth).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_RESULTS),
        help="Path to save detailed per-image validation CSV.",
    )
    parser.add_argument(
        "--summary",
        type=str,
        default=str(DEFAULT_OUTPUT_SUMMARY),
        help="Path to save validation summary metrics CSV.",
    )
    parser.add_argument(
        "--scan-dir",
        type=str,
        default=None,
        help="Optional directory containing new images to scan into the template.",
    )
    parser.add_argument(
        "--create-template",
        action="store_true",
        help="Create/refresh ground_truth_validation.csv template and exit.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Compute device for neural inference.",
    )

    args = parser.parse_args()

    labels_p = Path(args.labels)
    if not labels_p.is_absolute():
        labels_p = ROOT / labels_p

    if args.create_template or not labels_p.is_file():
        scan_target = args.scan_dir or DEFAULT_VALIDATION_DIR
        out_tpl = create_validation_template(labels_p, scan_dir=scan_target)
        print(f"Prepared validation template at: {out_tpl}")
        if args.create_template:
            return

    results_df, metrics = validate_candidate_threshold(
        labels=labels_p,
        threshold=args.threshold,
        weights_path=args.weights,
        device=args.device,
        use_mock_if_missing=True,
    )

    print_validation_report(results_df, metrics)

    # Save to separate reports/results/ files
    out_results = Path(args.output)
    if not out_results.is_absolute():
        out_results = ROOT / out_results
    out_results.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_results, index=False)

    out_summary = Path(args.summary)
    if not out_summary.is_absolute():
        out_summary = ROOT / out_summary
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame([metrics])
    summary_df.to_csv(out_summary, index=False)

    print(f"Per-image validation results saved to: {out_results}")
    print(f"Validation summary metrics saved to:  {out_summary}\n")


if __name__ == "__main__":
    main()
