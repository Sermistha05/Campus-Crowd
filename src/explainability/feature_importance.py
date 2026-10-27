"""Explainability and Feature Importance Analysis for Crowd Density Models.

This module evaluates which temporal features (lags and rolling statistics)
drive the Random Forest regressor's predictions, providing transparency into
why the simpler 1-step persistence baseline remains competitive.

Metric Definitions:
- MAE (Mean Absolute Error): Average absolute difference between predicted and actual
  crowd counts in units of people. It provides an intuitive, robust measure of typical error:
      MAE = (1 / N) * sum(|y_i - y_hat_i|)
- RMSE (Root Mean Squared Error): Square root of mean squared errors. Because errors
  are squared, RMSE penalizes large forecast errors more heavily than MAE:
      RMSE = sqrt((1 / N) * sum((y_i - y_hat_i)^2))
"""

from pathlib import Path
from typing import Dict, List, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "stadium_2023_validated.csv"
RESULTS_DIR = ROOT / "reports" / "results"
FIGURES_DIR = ROOT / "reports" / "figures"

LAGS = [1, 2, 3, 5, 10]


def build_lag_features(series: pd.Series) -> pd.DataFrame:
    """Construct chronological lag and rolling features without future leakage.

    Args:
        series: Time-ordered crowd count series.

    Returns:
        DataFrame containing target and strictly preceding features.
    """
    counts = series.astype(float)
    data = pd.DataFrame({"target": counts})

    for lag in LAGS:
        data[f"lag_{lag}"] = counts.shift(lag)

    # Shift by 1 before computing rolling statistics to strictly avoid future leakage
    data["rolling_mean_5"] = counts.shift(1).rolling(5).mean()
    data["rolling_mean_10"] = counts.shift(1).rolling(10).mean()

    return data.dropna().reset_index(drop=True)


def compute_feature_importance(
    data_path: Optional[Path] = None,
    save_outputs: bool = True,
) -> pd.DataFrame:
    """Train Random Forest across each location and extract feature importances.

    Chronological splitting preserves the temporal order:
    - 70% Train, 15% Validation (used to train the final explanatory model).
    - Features are strictly backward-looking.

    Args:
        data_path: Path to validated crowd observations dataset.
        save_outputs: If True, saves CSV and figure to reports/ directory.

    Returns:
        DataFrame containing mean importance and per-location importance for each feature.
    """
    path = data_path or DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)
    location_importances: List[Dict[str, float]] = []

    for par_id, group in df.groupby("PAR_id"):
        group_sorted = group.sort_values("timestamp").reset_index(drop=True)
        cam_name = str(group_sorted["cam_name"].iloc[0])

        feature_df = build_lag_features(group_sorted["num_people"])
        feature_cols = [c for c in feature_df.columns if c != "target"]

        # 70% train + 15% val used for fitting explanatory model
        n = len(feature_df)
        train_val_end = int(n * 0.85)
        train_val = feature_df.iloc[:train_val_end]

        X = train_val[feature_cols]
        y = train_val["target"]

        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X, y)

        imp_dict = {
            "PAR_id": int(par_id),
            "camera": cam_name,
        }
        for col, imp in zip(feature_cols, rf.feature_importances_):
            imp_dict[col] = float(imp)

        location_importances.append(imp_dict)

    loc_df = pd.DataFrame(location_importances)
    feature_cols = [c for c in loc_df.columns if c not in ["PAR_id", "camera"]]

    # Calculate summary statistics across all locations
    summary_rows = []
    for col in feature_cols:
        mean_imp = loc_df[col].mean()
        std_imp = loc_df[col].std()
        summary_rows.append({
            "feature": col,
            "mean_importance": mean_imp,
            "std_importance": std_imp,
            "description": _describe_feature(col),
        })

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values("mean_importance", ascending=False)
        .reset_index(drop=True)
    )

    if save_outputs:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

        # Save CSV outputs
        loc_df.to_csv(RESULTS_DIR / "rf_feature_importance_by_location.csv", index=False)
        summary_df.to_csv(RESULTS_DIR / "rf_feature_importance.csv", index=False)

        # Plot feature importance bar chart
        plt.figure(figsize=(9, 5))
        plt.barh(
            summary_df["feature"][::-1],
            summary_df["mean_importance"][::-1],
            xerr=summary_df["std_importance"][::-1],
            color="#2b5c8f",
            edgecolor="#16385c",
            alpha=0.85,
            capsize=4,
        )
        plt.xlabel("Mean Impurity Decrease (MDI Feature Importance)")
        plt.title("Random Forest Feature Importance (Mean Across All 6 Tunnels)")
        plt.grid(axis="x", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "rf_feature_importance.png", dpi=150)
        plt.close()

    return summary_df


def _describe_feature(col: str) -> str:
    """Return human-readable feature description."""
    if col.startswith("lag_"):
        lag_num = col.replace("lag_", "")
        return f"Crowd count {lag_num} timestep(s) prior"
    elif col == "rolling_mean_5":
        return "5-step historical rolling average count"
    elif col == "rolling_mean_10":
        return "10-step historical rolling average count"
    return col


def main():
    print("Computing Random Forest feature importance across all 6 locations...")
    summary = compute_feature_importance(save_outputs=True)
    print("\nFeature Importance Summary (Mean across 6 locations):")
    print(summary.to_string(index=False))
    print(
        "\nExplainability takeaway:\n"
        "In this 1 fps high-frequency crowd flow dataset, lag_1 captures the overwhelming\n"
        "majority of predictive signal. This explains why the 1-step persistence baseline\n"
        "(y_hat_{t+1} = y_t) achieves lower test MAE/RMSE than the tree-based model."
    )


if __name__ == "__main__":
    main()
