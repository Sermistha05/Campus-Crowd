
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = (
    Path(__file__).resolve().parents[2]
    / "external"
    / "Campus-Crowd-master"
    / "Campus-Crowd-master"
    / "campuscrowd"
    / "data_processed"
)

FILES = [
    "flow_df_SEQ_1fps.csv",
    "flow_df_stadium_2023_1fps.csv",
]


def inspect_csv(filename):
    path = DATA_DIR / filename

    print("\n" + "=" * 60)
    print(f"DATASET: {filename}")
    print("=" * 60)

    df = pd.read_csv(path)

    print(f"\nShape: {df.shape}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    print("\nColumn names and data types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nUnique cameras:")
    print(df["cam_name"].nunique())
    print(df["cam_name"].value_counts().head(10))

    print("\nUnique PAR IDs:")
    print(df["PAR_id"].nunique())

    print("\nTimestamp range:")
    print(df["timestamp"].min(), "to", df["timestamp"].max())

    print("\nNumeric summary:")
    print(df.describe().T)

    if "speed" in df.columns:
        speed = pd.to_numeric(df["speed"], errors="coerce")
        print("\nSpeed quality checks:")
        print("Infinite values:", np.isinf(speed).sum())
        print("Negative values:", (speed < 0).sum())

    if "num_people" in df.columns:
        print("\nPeople-count quality checks:")
        print("Unique values:", df["num_people"].nunique())
        print("Minimum:", df["num_people"].min())
        print("Maximum:", df["num_people"].max())

    print("\nFirst five rows:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    for filename in FILES:
        inspect_csv(filename)
