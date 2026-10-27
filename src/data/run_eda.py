
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "external" / "Campus-Crowd-master"
    / "Campus-Crowd-master" / "campuscrowd"
    / "data_processed" / "flow_df_stadium_2023_1fps.csv"
)

OUTPUT = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SOURCE)

# Keep all original columns and rows; do not impute missing speed.
df.to_csv(OUTPUT / "stadium_2023_validated.csv", index=False)

# 1. Distribution of recorded crowd counts
plt.figure(figsize=(8, 5))
df["num_people"].hist(bins=25, edgecolor="black")
plt.title("Stadium Dataset: Crowd Count Distribution")
plt.xlabel("Recorded number of people")
plt.ylabel("Number of observations")
plt.tight_layout()
plt.savefig(FIGURES / "stadium_crowd_distribution.png", dpi=150)
plt.close()

# 2. Compare crowd counts across PAR IDs
plt.figure(figsize=(9, 5))
df.boxplot(column="num_people", by="PAR_id")
plt.title("Crowd Counts by PAR ID")
plt.suptitle("")
plt.xlabel("PAR ID")
plt.ylabel("Recorded number of people")
plt.tight_layout()
plt.savefig(FIGURES / "stadium_counts_by_par.png", dpi=150)
plt.close()

# 3. Crowd counts over time, one line per PAR ID
plt.figure(figsize=(12, 5))
for par_id, group in df.groupby("PAR_id"):
    group = group.sort_values("timestamp")
    plt.plot(
        group["timestamp"],
        group["num_people"],
        label=f"PAR {par_id}",
        linewidth=0.8,
    )

plt.title("Stadium Crowd Counts Over Recorded Time")
plt.xlabel("Timestamp (original units)")
plt.ylabel("Recorded number of people")
plt.legend(ncol=3)
plt.tight_layout()
plt.savefig(FIGURES / "stadium_counts_over_time.png", dpi=150)
plt.close()

# 4. Summarize data coverage and camera-level counts
summary = df.groupby("PAR_id").agg(
    camera=("cam_name", "first"),
    observations=("num_people", "size"),
    start_time=("timestamp", "min"),
    end_time=("timestamp", "max"),
    mean_count=("num_people", "mean"),
    max_count=("num_people", "max"),
)

print("\nPAR-level summary:")
print(summary.round(2).to_string())

print("\nShared timestamp interval:")
print(
    "Start:",
    df.groupby("PAR_id")["timestamp"].min().max(),
)
print(
    "End:",
    df.groupby("PAR_id")["timestamp"].max().min(),
)

print("\nSaved dataset:")
print(OUTPUT / "stadium_2023_validated.csv")

print("\nSaved figures:")
for name in [
    "stadium_crowd_distribution.png",
    "stadium_counts_by_par.png",
    "stadium_counts_over_time.png",
]:
    print(FIGURES / name)
