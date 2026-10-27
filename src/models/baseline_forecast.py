
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "stadium_2023_validated.csv"
OUTPUT_DIR = ROOT / "reports" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
results = []

# Evaluate each location independently in chronological order.
for par_id, group in df.groupby("PAR_id"):
    group = group.sort_values("timestamp").reset_index(drop=True)
    counts = group["num_people"].to_numpy(dtype=float)

    # 70% train, 15% validation, 15% test.
    n = len(counts)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train = counts[:train_end]
    test = counts[val_end:]

    # One-step-ahead predictions using the previous observed count.
    persistence_pred = counts[val_end - 1 : -1]

    # Predict the training-period mean for every test observation.
    mean_pred = np.full(len(test), train.mean())

    # Align actual values and predictions.
    actual = test

    for model_name, pred in [
        ("Persistence", persistence_pred),
        ("Training Mean", mean_pred),
    ]:
        results.append({
            "PAR_id": par_id,
            "camera": group["cam_name"].iloc[0],
            "model": model_name,
            "test_observations": len(actual),
            "MAE": mean_absolute_error(actual, pred),
            "RMSE": np.sqrt(mean_squared_error(actual, pred)),
        })

results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_DIR / "baseline_results.csv", index=False)

print("\nBaseline results by location:")
print(results_df.round(3).to_string(index=False))

print("\nOverall results:")
overall = (
    results_df.groupby("model")[["MAE", "RMSE"]]
    .mean()
    .sort_values("MAE")
)
print(overall.round(3).to_string())

print(f"\nResults saved to: {OUTPUT_DIR / 'baseline_results.csv'}")
