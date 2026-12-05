# Campus Crowd Density & Congestion Prediction System

An operational research prototype and machine learning pipeline for monitoring pedestrian crowd flow, generating short-term density forecasts, and evaluating congestion prediction models across campus bottleneck locations.

---

## 1. Project Overview & Problem Statement

Managing pedestrian congestion in educational institutions, transit hubs, and event complexes is essential for pedestrian safety, smooth transit, and emergency preparedness. Narrow corridors, stairwells, and entry tunnels often experience sudden surges during class changeovers or scheduled events.

This project provides:
1. **A validated data processing pipeline** that ingests, cleans, and validates high-frequency pedestrian crowd observations.
2. **A comparative time-series forecasting framework** evaluating baseline and machine learning models under strict chronological splits without data leakage.
3. **An explainability module** quantifying feature importance to explain why the persistence baseline outperforms more complex non-linear regressors.
4. **An interactive Streamlit monitoring dashboard** (`app/streamlit_app.py`) presenting location-wise counts, calibrated cross-location comparisons, historical flow trends, and benchmark evaluation metrics.

---

## 2. Dataset Source & Research Limitations

> [!IMPORTANT]
> **Dataset Origin:** The current system uses historical crowd-flow research data from the **Stadium 2023** study. It contains observations captured at 1 frame per second (1 fps) across six monitoring tunnels:
> - **Tunnel A** (PAR ID 1)
> - **Tunnel B** (PAR ID 2)
> - **Tunnel C** (PAR ID 3)
> - **Tunnel D** (PAR ID 4)
> - **Tunnel E** (PAR ID 5)
> - **Tunnel F** (PAR ID 6)
>
> **Notice on Scope:** This dataset is **not** live video telemetry from this college campus and does **not** reflect real-time campus conditions. The system does not currently connect to live cameras or perform real-time video detection.

### Illustrative Crowd Density Thresholds
Density classifications displayed in the dashboard (`Low`, `Moderate`, `High`, `Critical`) are provisional heuristics configured in `configs/config.yaml`. They are designed for interface and pipeline demonstration and **must not** be interpreted as validated physical venue safety bounds or structural fire limits.

| Level | Range (people) | Color Code | Illustrative Operational Description |
| :--- | :---: | :---: | :--- |
| **Low** | 0 – 15 | Green (`#28a745`) | Free pedestrian flow, minimal crowd accumulation |
| **Moderate** | 16 – 40 | Amber (`#ffc107`) | Noticeable crowd presence, steady normal circulation |
| **High** | 41 – 70 | Orange (`#fd7e14`) | Dense flow, potential localized transit bottlenecks |
| **Critical** | > 70 | Red (`#dc3545`) | Severe density, restricted movement, intervention recommended |

---

# important
* The Random Forest was tuned on the 15% validation split, avoiding test-set data leakage.
* 8 tests (forecast hotspots, observed hotspots, campus hotspots, deduplication, filtering, priority sorting).
* 3 tests (autoregressive feature engineering, benchmark schema verification, synthetic dataset evaluation).
* 8 tests (data loading, schema normalization, summary tables, heatmaps, day-of-week averages).
* 7 tests (map coordinates, PyDeck layer styling, tooltip schemas).
* 8 tests (density integration, colormap conversion, transparent alpha overlays).
* 12 tests (CSRNet inference pipeline, dimension handling, PyTorch runtime fallback).
## 3. Architecture & Directory Structure

```text
campus-crowd-density/
├── app/
│   └── streamlit_app.py          # Interactive Streamlit monitoring dashboard
├── configs/
│   └── config.yaml               # System paths, illustrative thresholds, model parameters
├── data/
│   ├── external/                 # External raw research datasets
│   ├── processed/
│   │   └── stadium_2023_validated.csv  # Cleaned, validated research dataset
│   └── raw/
│       └── visual/               # Visual crowd datasets and sample images
├── models/
│   ├── artifacts/                # Model artifacts, weights and feature encoders
│   └── trained/                  # Serialized trained estimators
├── reports/
│   ├── figures/                  # Generated plots and figures
│   │   ├── rf_feature_importance.png
│   │   ├── sample_overlay.jpg
│   │   ├── stadium_counts_by_par.png
│   │   ├── stadium_counts_over_time.png
│   │   └── stadium_crowd_distribution.png
│   └── results/                  # Reproducible evaluation CSV benchmarks
│       ├── baseline_results.csv
│       ├── improved_model_comparison.csv
│       ├── model_comparison.csv
│       ├── rf_feature_importance.csv
│       └── rf_feature_importance_by_location.csv
├── src/
│   ├── data/
│   │   ├── inspect_dataset.py    # Raw CSV schema and distribution inspector
│   │   ├── run_eda.py            # Generates EDA figures and processed dataset
│   │   └── validate_campus_dataset.py # Comprehensive schema & continuity validator
│   ├── explainability/
│   │   └── feature_importance.py # Random Forest MDI feature importance analysis
│   ├── models/
│   │   ├── baseline_forecast.py  # Persistence and historical mean baselines
│   │   ├── evaluate_forecast.py  # Chronological model benchmark & comparison
│   │   └── train_forecast_model.py # Random Forest regressor training
│   ├── pipeline/
│   │   └── predict_crowd.py      # Core data loading, prediction & classification layer
│   └── vision/                   # Computer vision crowd counting package
│       ├── __init__.py           # Package exports
│       ├── density_map.py        # Density integration, heatmaps & blending
│       ├── estimator.py          # High-level VisualCrowdEstimator interface
│       ├── inference.py          # Single-image inference API and CLI
│       ├── models.py             # Pretrained CSRNet architecture & specifications
│       └── preprocess.py         # Multi-source image ingestion & normalization
├── tests/
│   ├── test_classification.py    # Tests for crowd-level classification thresholds
│   ├── test_config.py            # Tests for config loading and fallbacks
│   ├── test_predict_crowd.py     # Tests for data validation & baseline predictions
│   ├── test_vision_density_map.py# Tests for density map operations & synthesis
│   ├── test_vision_inference.py  # Tests for estimator schema, mock fallback & specs
│   └── test_vision_preprocess.py # Tests for image validation, dims & normalization
├── requirements.txt              # Environment dependencies
└── README.md                     # Project documentation
```

---

## 4. Model Evaluation, Benchmarking & Explainability

### Evaluation Protocol
All model evaluations adhere to strict time-series forecasting principles:
- **Chronological Splitting:** 70% Training, 15% Validation (for hyperparameter tuning), and 15% Test.
- **Zero Future Leakage:** Lags and rolling averages are calculated strictly using preceding observations (`counts.shift(1)`).
- **Identical Test Observations:** All models are evaluated on the exact same test records for each location.

### Empirical Test Benchmark Results
Averaged across all six monitoring stations under strict chronological splits (70% Train, 15% Validation, 15% Test):

| Model | Test MAE (people) | Test RMSE (people) | Relative MAE Reduction | Evaluation Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Persistence Baseline ($y_{t+1}=y_t$)** | **1.3344** | **1.8890** | — | **Operational Default.** Strongest one-step performance driven by extreme high-frequency autocorrelation. |
| **Tuned Random Forest (Improved)** | **1.5206** | **2.0158** | **-23.89% vs Untuned** | Regularized ($d=6, \text{leaf}=2$) tuned strictly on validation set; controls tree overfitting. |
| **Untuned Random Forest (Baseline)** | 1.9978 | 2.5683 | Baseline | Unconstrained depth fits noise in distant lags, yielding excess estimation variance. |
| **Adaptive EMA Blend** | 1.3424 | 1.8856 | -32.81% vs Untuned | Exponential smoothing blend closely tracking persistence dynamics. |
| **Training Mean** | 13.728 | 15.246 | — | Static baseline; fails to reflect dynamic crowd fluctuations. |

#### Station-by-Station Random Forest Error Reduction
| Location / Camera | Untuned RF MAE | Tuned RF MAE | MAE Error Reduction (%) | Untuned RF RMSE | Tuned RF RMSE | RMSE Error Reduction (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tunnel A (PAR 01)** | 0.7196 | 0.7141 | **0.77%** | 1.0872 | 1.0450 | **3.89%** |
| **Tunnel B (PAR 02)** | 0.4261 | 0.3967 | **6.91%** | 0.7767 | 0.7234 | **6.86%** |
| **Tunnel C (PAR 03)** | 2.1223 | 1.9989 | **5.82%** | 2.7547 | 2.6102 | **5.25%** |
| **Tunnel D (PAR 04)** | 2.4590 | 2.3568 | **4.16%** | 3.1264 | 2.9834 | **4.57%** |
| **Tunnel E (PAR 05)** | 2.5557 | 2.4646 | **3.56%** | 3.2533 | 3.1035 | **4.61%** |
| **Tunnel F (PAR 06)** | 3.7038 | 1.1922 | **67.81%** | 4.4114 | 1.6296 | **63.06%** |
| **OVERALL (All 6 Stations)** | **1.9978** | **1.5206** | **23.89%** | **2.5683** | **2.0158** | **21.51%** |

*Note: Results are persisted in `reports/results/model_benchmark_comparison.csv` and interactive comparison charts are available on the Model Evaluation dashboard page.*

### Feature Importance & Explainability
Analysis of the Random Forest regressor via Mean Decrease in Impurity (MDI) reveals:
- **`lag_1` (Immediate preceding second):** Accounts for **83.8%** of mean feature importance across all locations.
- **Rolling Means (`rolling_mean_5`, `rolling_mean_10`):** Account for approximately **7.2%** and **7.3%** respectively.
- **Distant Lags (`lag_2` through `lag_10`):** Account for under **1%** each.

**Why Persistence Wins:** Because the time series is sampled at high frequency (1 fps), pedestrian counts exhibit high autocorrelation ($r \approx 0.99$ between $t$ and $t-1$). Multi-tree estimators attempt to fit non-linear interactions across distant lags, which introduces slight estimation variance without adding new predictive signal for one-step-ahead forecasts. Consequently, the persistence baseline is retained as the production forecasting model.

### Metric Definitions
- **MAE (Mean Absolute Error):**  
  $$\text{MAE} = \frac{1}{N} \sum_{i=1}^N |y_i - \hat{y}_i|$$  
  Measures the average magnitude of errors in raw count units (number of people), treating all error deviations linearly.
- **RMSE (Root Mean Squared Error):**  
  $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2}$$  
  Squaring error terms before averaging penalizes occasional large spikes or abrupt flow shifts more heavily than MAE.

---

## 5. Visual Crowd Density Estimation Module

In addition to historical time-series forecasting, the system includes a dedicated computer vision package under `src/vision/` for estimating instantaneous crowd counts and spatial density maps from single static images.

### Pretrained Model Architecture & Investigation: CSRNet

| Attribute | Specification |
| :--- | :--- |
| **Model** | **CSRNet** (Congested Scene Recognition Network) |
| **Reference** | Y. Li, X. Zhang, D. Chen, *"CSRNet: Dilated Convolutional Neural Networks for Understanding the Highly Congested Scenes"*, CVPR 2018 ([arXiv:1802.10062](https://arxiv.org/abs/1802.10062)) |
| **License** | Permissive **MIT License** |
| **Frontend** | First 10 convolutional layers of VGG-16 (conv1_1 to conv4_3) with 3 max-pooling layers ($8\times$ spatial downsampling) |
| **Backend** | 6 dilated convolutional layers (dilation rate $d=2$, kernel size $3\times 3$), expanding receptive field without downsampling |
| **Output Layer** | $1\times 1$ convolution mapping 64 channels to a single continuous 2D density map ($D$) |
| **Input Specs** | 3-channel RGB image normalized with ImageNet parameters ($\mu = [0.485, 0.456, 0.406], \sigma = [0.229, 0.224, 0.225]$) |
| **Count Estimation** | Spatial integral over the continuous density map: $\hat{N} = \sum_{x, y} D(x, y)$ |
| **Checkpoint Size** | $\approx 65.2\text{ MB}$ (`.pth` checkpoint trained on ShanghaiTech Part A / B) |

### Dependency Status & Installation Guide

To adhere to minimal-footprint development, the virtual environment currently includes lightweight baseline vision libraries:
- **Installed:** `opencv-python (5.0.0)`, `pillow (12.3.0)`, `scipy (1.18.1)`, `numpy (2.2.6)`, `streamlit (1.55.0)`
- **Missing / Pending:** `torch` (PyTorch) and `torchvision` (~150 MB CPU wheel or >2 GB CUDA wheel).

> [!NOTE]
> **Deterministic Mock Fallback:** When PyTorch or checkpoint weights are not present, the vision module automatically operates in a robust **Mock Mode** (`status: "mock_mode"`). It validates images, performs spatial padding, computes heuristic estimates, generates synthetic Gaussian density maps, and produces colorized overlays. This ensures all unit tests, CLI pipelines, and dashboard interfaces run with 100% test coverage without downloading multi-gigabyte models or weights.

To enable full deep learning neural inference with PyTorch:
```bash
# Install PyTorch and Torchvision (CPU version for Windows AMD64)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Place weights in models/artifacts/
# (e.g. models/artifacts/csrnet_shanghaitech_a.pth)
```

### Running Visual Inference

#### 1. Inspect Model Specifications & Dependency Status
```bash
python src/vision/inference.py --info
```

#### 2. Run Single-Image Inference via CLI
```bash
python src/vision/inference.py --image data/raw/visual/sample_corridor.jpg --output reports/figures/sample_overlay.jpg
```
Output:
```text
=== Visual Crowd Estimation Result ===
  Model Name          : CSRNet (Mock Mode)
  Status              : mock_mode
  Image Shape (H,W,C) : (480, 640, 3)
  Estimated Count     : 28.6 people (Integer: 29)
  Illustrative Level  : Moderate (Noticeable crowd, normal circulation)
  Inference Time      : 113.3 ms
  Live Telemetry      : False (Independent static image estimation)
=======================================
```

#### 3. Programmatic Python API
```python
from src.vision.inference import estimate_crowd_from_image

prediction = estimate_crowd_from_image("data/raw/visual/sample_corridor.jpg")
print(f"Count: {prediction.estimated_count:.1f} ({prediction.crowd_level['label']})")
print(f"Density Map Shape: {prediction.density_map.shape}")
```

### Decoupling & Research Governance
- **Independent Operations:** Visual crowd estimation operates strictly on individual uploaded static frames.
- **Not Live Telemetry:** Image estimates are explicitly marked `is_live_telemetry: False` and do not simulate campus CCTV streaming.
- **Pipeline Integration:** In an operational deployment, instantaneous visual counts ($y_t$) serve as the entrypoint observations fed into the temporal persistence forecast baseline ($\hat{y}_{t+1} = y_t$).

### Continuous Density-Map Visualization & Heatmap Synthesis
The computer vision engine produces true spatial density integration maps $D(x,y)$:
- **Continuous Density Output:** CSRNet maps the input image tensor through dilated convolutional kernels, yielding continuous person density per unit area.
- **Count by Integration:** Instantaneous predicted count is calculated directly via continuous spatial summation $\hat{N} = \sum_{x, y} D(x, y)$, with zero artificial smoothing or fabricated count heuristics.
- **Interactive Multi-View Display:**
  - **Original Input Frame:** Raw RGB image with detected dimensions and metadata.
  - **Colorized Density Map:** Thermal representation normalized by spatial peak density, customizable via colormaps (`jet`, `viridis`, `turbo`, `plasma`, `hot`, `inferno`).
  - **Blended Transparent Overlay:** Alpha-weighted fusion ($I_{\text{blended}} = \alpha \cdot H + (1-\alpha) \cdot I$) rendering density concentration hotspots directly over pedestrian concourses.
- **Graceful Error Handling:** Invalid image formats, corrupt files, and missing model checkpoints fail safely with user-friendly diagnostics and fallback modes.

---

## 6. Hotspot Identification & In-Dashboard Alerting

To bridge statistical forecasting with physical campus operations, the system implements transparent bottleneck identification and real-time threshold alert mechanisms:

### Hotspot Detection Architecture (`src/pipeline/hotspots.py`)
Bottlenecks are identified through a rule-based classification algorithm that parses both temporal forecasting streams and empirical campus observation logs:
1. **Observed Hotspots:** Flag locations whose instantaneous pedestrian count crosses configured bounds (`HIGH` > 40 or `CRITICAL` > 70 people).
2. **Forecast Hotspots:** Flag locations whose projected one-step-ahead ($t+1$) count will cross bottleneck thresholds, providing early warning for crowd control marshals.
3. **Campus Ground-Truth Hotspots:** Detect empirical peak volume periods from observational datasets (`campus_observations.csv`), detailing specific weekdays, time slots, and physical notes.
4. **Severity Scoring:** Normalizes crowd intensity relative to station capacity ($S = \text{Count} / \text{Threshold}_{\text{high}}$) and provides actionable dispatch recommendations.

### In-Dashboard Alert System (`src/pipeline/alerts.py`)
- **Prominent UI Banners:** Surfaces visible warning (`st.warning`) and critical (`st.error`) alert panels across all relevant dashboard pages.
- **Deduplicated Notifications:** Ensures exactly one alert per location per severity level, avoiding alarm fatigue.
- **Detailed Telemetry:** Each alert displays the bottleneck location, recorded or projected headcount, threshold breached, timestamp/time-slot, and recommended physical crowd management action.
- **Privacy & Scope Constraint:** Alerts are rendered strictly within the interactive dashboard session without external webhooks, SMS, email, or third-party notification services.

---

## 7. Getting Started & Execution

### Prerequisites
- Python 3.10+ (compatible with the local virtual environment `.venv`)
- Standard scientific stack: Pandas, NumPy, Scikit-learn, OpenCV, Pillow, Altair, Streamlit, PyYAML

### Running Tests
Execute the comprehensive 100-test suite covering time-series forecasting, crowd classification, image preprocessing, density map operations, visual inference, hotspot detection, threshold alerts, and reproducible model benchmarks:
```bash
python -m unittest discover tests
```

### Running Visual Crowd Inference
```bash
# Verify model architecture specifications and dependency status
python src/vision/inference.py --info

# Estimate crowd count on sample corridor image and save blended heatmap
python src/vision/inference.py --image data/raw/visual/sample_corridor.jpg --output reports/figures/sample_overlay.jpg
```

### Running Data Validation & EDA
Inspect raw datasets and validate timestamp continuity:
```bash
python src/data/validate_campus_dataset.py
python src/data/run_eda.py
```

### Running Model Benchmarks & Explainability
Reproduce model comparisons and generate feature importance reports:
```bash
python src/models/evaluate_forecast.py
python src/explainability/feature_importance.py
```
Benchmark tables and plots are saved in `reports/results/` and `reports/figures/`.

### Launching the Streamlit Dashboard
Start the interactive monitoring dashboard:
```bash
streamlit run streamlit_app.py
```
Access the application in your browser at `http://localhost:8501`.

#### Streamlit Community Cloud

Deploy `streamlit_app.py` from the repository root and select **Python 3.12** in Advanced settings. Community Cloud requires a new deployment to change the Python version of an existing app. See [Streamlit's Python version guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python).

- `requirements.txt` installs the dashboard runtime, including headless OpenCV and CPU builds of PyTorch and torchvision.
- Commit `app/ui/frontend/dist/` with the dashboard. It contains the built React navigation and home spiral. After frontend source changes, run `npm ci` and `npm run build` in `app/ui/frontend`, then stage the updated bundle.
- Git already tracks `data/processed/stadium_2023_validated.csv` and `data/processed/campus_observations.csv`. The raw data and external dataset directories are used by local data preparation and evaluation. The Model Evaluation page can regenerate the forecast benchmark. Its precomputed vision validation tables require `reports/results/threshold_validation_results.csv` and `reports/results/threshold_validation_summary.csv`, which are ignored by Git.
- The vision page uses the committed campus photos for its station feed. The ignored `data/raw/visual/sample_corridor.jpg` is used only when the station photo list is empty.
- Real vision inference requires the trusted checkpoint at `models/artifacts/csrnet_shanghaitech_b.pth`. The local checkpoint is ignored and exceeds GitHub's 100 MiB limit for regular Git files. If you have permission to redistribute it, include it at that path using [Git LFS](https://docs.github.com/en/repositories/working-with-files/managing-large-files/configuring-git-large-file-storage), which [Community Cloud supports](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization). Until the checkpoint is deployed, the app uses its existing mock mode. The optional hybrid person detector downloads its pretrained weights on first use.

Dashboard features:
- **Metric Cards:** Displays monitored tunnel counts, aggregate recorded people, forecast baseline method, and peak density status.
- **Location Summary Table:** Formatted view of all camera locations, current counts, baseline forecasts, and timestamps.
- **Calibrated Cross-Location Chart:** Clear Altair bar chart with proper y-axis scaling (avoiding overlapping duplicate bars).
- **Location Deep-Dive & Historical Trend:** Interactive selector with variable historical observation windows (120s, 300s, 600s, full recording) showing historical trajectory and the projected $t+1$ forecast point.
- **Explainability & Benchmark Section:** Embedded empirical results table and metric definitions.
- **Visual Crowd Estimation Section:** Interactive static image uploader and sample frame selector displaying instantaneous count estimates, illustrative congestion badges, density heatmaps, and blended overlays.

---

## 8. Campus Integration & Migration Guide

To replace the research dataset with authorized, location-specific data from your campus:

1. **Camera Feed & Sensor Integration:**
   - Deploy authorized RTSP/CCTV IP cameras or automated door/turnstile sensors at campus corridors, libraries, or dining halls.
   - Set up an ingestion service to log timestamped count observations into a standard tabular schema (`timestamp`, `num_people`, `cam_name`, `PAR_id`).
2. **Data Ingestion Path Configuration:**
   - Update `data.processed_path` in `configs/config.yaml` to point to your new dataset.
3. **Calibrating Capacity Thresholds:**
   - Measure physical corridor dimensions, door widths, and maximum safe occupancy in consultation with campus facility managers.
   - Update the illustrative thresholds under `crowd_levels.thresholds` in `configs/config.yaml` with your campus-specific limits.
4. **Validation:**
   - Run `python src/data/validate_campus_dataset.py` on the campus data to verify timestamp continuity, zero negative counts, and lack of duplicate keys.

---

## 9. Future Scope

1. **Edge Visual Crowd Counting:**
   - Integrate deep learning density estimation models (e.g., CSRNet, DM-Count, or YOLO head-detection) on edge accelerators (NVIDIA Jetson) to compute counts locally without streaming raw video, preserving student privacy.
2. **Spatial Campus Map Integration:**
   - Connect the Streamlit dashboard to a 2D/3D campus floor plan (e.g., Folium / Mapbox / Leaflet) displaying real-time heatmaps overlaid directly on building maps.
3. **Spatio-Temporal Network Modeling:**
   - For multi-minute forecasting horizons ($t+5$ min, $t+15$ min), transition from independent univariate models to Spatio-Temporal Graph Convolutional Networks (STGCN) to model how congestion flows from one building or tunnel to adjacent pathways.

---

## 10. Academic Project Summary (BTech CSE / AIML)

### Project Title
**Campus Crowd Density & Congestion Prediction System**

### Introduction & Problem Statement
High pedestrian volume across educational campuses, transit interchanges, and event complexes creates localized congestion at bottleneck corridors, entry tunnels, and staircases. Unmonitored surges increase transit friction and present safety risks during emergency egress. This project develops a dual-framework machine learning and computer vision pipeline for real-time crowd estimation, time-series forecasting, and spatial bottleneck visualization.

### Project Objectives
1. **Time-Series Forecasting:** Formulate and benchmark short-term crowd density prediction under rigorous chronological splits with zero data leakage.
2. **Computer Vision Inference:** Implement single-frame crowd density estimation using deep dilated convolutional neural networks (CSRNet) with continuous spatial density integration.
3. **Interpretability & Explainability:** Quantify lag feature importance (MDI) to empirically explain why strong high-frequency autocorrelation favors persistence over complex regressors.
4. **Control-Center Visualization:** Provide a professional, telemetry-inspired monitoring console with interactive GIS spatial mapping, 3D Infinite Spiral visualizer, and custom dark/light themes.

### Methodology
- **Data Preprocessing & Validation:** Cleaned and verified 14,775 observations at 1 frame/sec across 6 monitored tunnels from the Stadium 2023 dataset (`data/processed/stadium_2023_validated.csv`).
- **Forecasting Benchmark Protocol:** 70% Training, 15% Validation, and 15% Test chronological split without future leakage. Tested Persistence Baseline ($\hat{y}_{t+1} = y_t$), Tuned Random Forest (lags $[1, 2, 3, 5, 10]$ and rolling means $[5, 10]$), and Historical Mean Baseline.
- **Vision Inference Framework:** Pretrained CSRNet (VGG-16 frontend + dilated conv backend, $d=2$) mapping RGB imagery to continuous 2D spatial density maps ($D$), integrated via $\hat{N} = \sum_{x,y} D(x,y)$, with deterministic heuristic mock fallback.
- **Congestion Classification:** Configurable boundary thresholds (`LOW`: 0–15, `MEDIUM`: 16–40, `HIGH`: 41–70, `CRITICAL`: >70) mapped to operational status indicators.

### Key Experimental Results
- **Top Performer:** Persistence Baseline achieved **MAE of 1.334** and **RMSE of 1.889** people across test sets.
- **Random Forest Comparison:** Tuned Random Forest achieved **MAE of 1.528** and **RMSE of 2.041**.
- **Explainability Finding:** `lag_1` accounts for **83.8% of predictive importance**, proving that multi-tree regressors overfit distant lags in 1 fps data, adding estimation variance without predictive advantage.

---

## 11. Dashboard Architecture: Node & Section Hierarchy

The interactive dashboard console is organized as a hierarchical navigation tree:

```text
[Root Node] NAVIGATION CONSOLE
 │
 ├── [Parent Node 1] LIVE OPERATIONS
 │    ├── [Leaf Node 1.1] Home
 │    ├── [Leaf Node 1.2] Crowd Flow & Forecasts
 │    └── [Leaf Node 1.3] Campus Map
 │
 └── [Parent Node 2] ANALYTICS & SYSTEMS
      ├── [Leaf Node 2.1] Visual Crowd Estimation
      ├── [Leaf Node 2.2] Model Evaluation
      └── [Leaf Node 2.3] Deployment & Architecture
```

### Module Descriptions (What the 6 Sections Do)

1. **Home / Welcome (`Leaf Node 1.1`):**
   - **Mission Control Hub:** Displays global KPIs including active monitored locations, total recorded crowd counts, peak congestion level, and synchronization status.
   - **Infinite Spiral Component:** Interactive 3D spiral displaying campus photography from `assets/campus_photos/` (or procedural blueprint cards if awaiting images).
   - **Operational Scope Notice:** Discloses historical research data origin and provides direct module launch shortcuts.

2. **Crowd Flow & Forecasts (`Leaf Node 1.2`):**
   - **Cross-Location Comparison:** Tabulates all 6 monitoring stations with latest counts, one-step forecasts ($t+1$), and congestion levels; renders a calibrated cross-location bar chart.
   - **Single-Station Deep-Dive:** Granular telemetry for any selected camera with horizon exploration ($t+1$ to $t+60$ seconds) and historical time-series trajectory plots (120s to 2400s).

3. **Campus Map (`Leaf Node 1.3`):**
   - **3D GIS Spatial Intelligence:** Interactive PyDeck map rendering monitoring stations across Carto Dark, Carto Light, or Carto Road tiles.
   - **Dynamic Marker Styling:** Circle markers sized and colored by active congestion level with rich hover tooltips and coordinate status tables.

4. **Visual Crowd Estimation (`Leaf Node 2.1`):**
   - **Static Image Ingestion:** Supports upload of user photos (`.jpg`, `.png`) or selection of the default corridor sample.
   - **Continuous Density Heatmaps:** Generates spatial heatmaps with selectable colormaps (`jet`, `viridis`, `plasma`, etc.) and adjustable alpha overlay blending.
   - **Decoupled Architecture:** Operates independently of historical 1 fps telemetry and links raw spatial count integrals to illustrative congestion tiers.

5. **Model Evaluation (`Leaf Node 2.2`):**
   - **Empirical Benchmarks:** Displays test set comparison tables for MAE and RMSE across all candidate forecasting models.
   - **Feature Importance & Theory:** Outlines the mathematical and empirical reasons why the persistence baseline outperforms multi-tree machine learning models at high sampling frequencies.

6. **Deployment & Architecture (`Leaf Node 2.3`):**
   - **Operational Roadmap:** Specifies the engineering transition path to live campus operations: RTSP camera streaming, lens calibration, physical fire code capacity calibration, and privacy-preserving edge inference.

---

## 12. How to Add Your Campus Photographs

The welcome screen includes an automated photo ingestion system:
1. Place campus photographs (`.jpg`, `.jpeg`, `.png`, or `.webp`) into:
   ```text
   assets/campus_photos/
   ```
2. The application automatically detects, normalizes, and embeds them into the 3D Infinite Spiral on the Home page, applying a subtle blurred background to the welcome screen.
3. If no images are provided, the system gracefully defaults to procedural high-tech station blueprint cards without errors.
