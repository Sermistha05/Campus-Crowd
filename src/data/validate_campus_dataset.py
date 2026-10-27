
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = (
    ROOT / "external" / "Campus-Crowd-master"
    / "Campus-Crowd-master" / "campuscrowd" / "data_processed"
)

FILES = [
    "flow_df_SEQ_1fps.csv",
    "flow_df_stadium_2023_1fps.csv",
]

REQUIRED = {
    "timestamp", "num_people", "cam_name", "PAR_id"
}


def validate_file(filename):
    path = DATA_DIR / filename
    df = pd.read_csv(path)

    print(f"\n{'=' * 60}")
    print(f"FILE: {filename}")
    print(f"Shape: {df.shape}")

    missing_cols = REQUIRED - set(df.columns)
    if missing_cols:
        print("Missing required columns:", sorted(missing_cols))
        return

    for col in ["timestamp", "num_people", "PAR_id"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print("\nMissing values:")
    print(df.isna().sum().to_string())

    print("\nInvalid values:")
    print("Negative crowd counts:", int((df["num_people"] < 0).sum()))
    print("Zero crowd counts:", int((df["num_people"] == 0).sum()))
    print("Infinite crowd counts:",
          int(np.isinf(df["num_people"]).sum()))
    print("Negative timestamps:", int((df["timestamp"] < 0).sum()))

    print("\nCamera / PAR mapping:")
    print(df.groupby("PAR_id")["cam_name"].nunique().to_string())

    print("\nRows per PAR ID:")
    print(df.groupby("PAR_id").size().to_string())

    duplicate_keys = df.duplicated(
        ["PAR_id", "timestamp"], keep=False
    )
    print("\nRows with duplicate PAR ID + timestamp:",
          int(duplicate_keys.sum()))

    print("\nTimestamp intervals (per PAR ID):")
    for par_id, group in df.groupby("PAR_id"):
        times = np.sort(group["timestamp"].dropna().unique())
        gaps = np.diff(times)
        print(
            f"PAR {par_id}: unique timestamps={len(times)}, "
            f"minimum gap={gaps.min() if len(gaps) else 'N/A'}, "
            f"maximum gap={gaps.max() if len(gaps) else 'N/A'}"
        )

    print("\nCrowd count summary:")
    print(df["num_people"].describe().to_string())


if __name__ == "__main__":
    for filename in FILES:
        validate_file(filename)
