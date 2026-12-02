"""Computer vision crowd density estimation package.

Provides image preprocessing, neural network inference (CSRNet), density map
integration and visualization, and illustrative congestion classification.
"""

import sys
from pathlib import Path

# Ensure local virtual environment site-packages are accessible across execution contexts
_ROOT = Path(__file__).resolve().parents[2]
_venv_site = _ROOT / ".venv" / "Lib" / "site-packages"
if _venv_site.is_dir() and str(_venv_site) not in sys.path:
    sys.path.insert(0, str(_venv_site))

from src.vision.density_map import (
    colorize_density_map,
    density_map_to_count,
    generate_synthetic_density_map,
    overlay_density_map,
    round_half_up,
    unpad_density_map,
)
from src.vision.estimator import VisionPrediction, VisualCrowdEstimator
from src.vision.inference import estimate_crowd_from_image
from src.vision.models import (
    CSRNet,
    get_csrnet_specs,
    is_torch_available,
    load_csrnet_model,
)
from src.vision.preprocess import (
    load_image,
    pad_to_multiple,
    preprocess_image_for_model,
)

__all__ = [
    "load_image",
    "pad_to_multiple",
    "preprocess_image_for_model",
    "colorize_density_map",
    "overlay_density_map",
    "round_half_up",
    "density_map_to_count",
    "unpad_density_map",
    "generate_synthetic_density_map",
    "CSRNet",
    "get_csrnet_specs",
    "is_torch_available",
    "load_csrnet_model",
    "VisionPrediction",
    "VisualCrowdEstimator",
    "estimate_crowd_from_image",
]
