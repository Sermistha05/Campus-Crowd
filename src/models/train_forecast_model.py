
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "stadium_2023_validated.csv"
OUTPUT_DIR = ROOT / "reports" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LAGS = [1, 2, 3, 5, 10]
all_results = []

df = pd.read_csv(DATA_PATH)

for par_id, group in df.groupby("PAR_id"):
    group = group.sort_values("timestamp").copy()
    counts = group["num_people"].astype(float)

    features = pd.DataFrame(index=group.index)

    for lag in LAGS:
        features[f"lag_{lag}"] = counts.shift(lag)

    features["rolling_mean_5"] = counts.shift(1).rolling(5).mean()
    features["rolling_mean_10"] = counts.shift(1).rolling(10).mean()

    data = features.copy()
    data["target"] = counts
    data["timestamp"] = group["timestamp"]
    data = data.dropna().reset_index(drop=True)

    n = len(data)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train = data.iloc[:train_end]
    test = data.iloc[val_end:]

    feature_cols = [
        c for c in data.columns
        if c not in ["target", "timestamp"]
    ]

    X_train = train[feature_cols]
    y_train = train["target"]
    X_test = test[feature_cols]
    y_test = test["target"]

    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    rf_pred = model.predict(X_test)

    # Baselines use the same test rows.
    persistence_pred = test["lag_1"].to_numpy()
    mean_pred = np.full(len(test), y_train.mean())

    for name, pred in [
        ("Persistence", persistence_pred),
        ("Training Mean", mean_pred),
        ("Random Forest", rf_pred),
    ]:
        all_results.append({
            "PAR_id": par_id,
            "camera": group["cam_name"].iloc[0],
            "model": name,
            "test_observations": len(y_test),
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        })

results = pd.DataFrame(all_results)
results.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

print("\nResults by location:")
print(results.round(3).to_string(index=False))

print("\nAverage metrics across locations:")
summary = results.groupby("model")[["MAE", "RMSE"]].mean()
print(summary.sort_values("MAE").round(3).to_string())

print(f"\nSaved to: {OUTPUT_DIR / 'model_comparison.csv'}")
