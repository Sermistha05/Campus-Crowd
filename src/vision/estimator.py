"""High-level visual crowd density estimation interface.

This module provides the primary estimator interface connecting image inputs,
preprocessing, neural network or mock inference, density map visualization,
and illustrative crowd-level classification.

IMPORTANT DISCLAIMER:
Visual crowd estimation computes instantaneous counts from uploaded static imagery
via spatial density integration. It operates independently of the 1 fps historical
tunnel persistence forecasting baseline and is strictly NOT live telemetry from
campus monitoring cameras.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple, Union

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

from src.pipeline.predict_crowd import classify_crowd_level, load_config
from src.vision.density_map import (
    colorize_density_map,
    density_map_to_count,
    generate_synthetic_density_map,
    overlay_density_map,
    round_half_up,
    unpad_density_map,
)
from src.vision.models import (
    TORCH_AVAILABLE,
    get_csrnet_specs,
    is_torch_available,
    load_csrnet_model,
)
from src.vision.preprocess import preprocess_image_for_model


@dataclass
class VisionPrediction:
    """Structured output container for visual crowd density inference."""

    estimated_count: float
    integer_count: int
    model_name: str
    status: str  # "success", "mock_mode", "dependency_missing", "error"
    status_message: str
    image_shape: Tuple[int, int, int]  # (H, W, C)
    density_map: Optional[np.ndarray]
    density_map_visualization: Optional[np.ndarray]  # (H, W, 3) RGB heatmap
    overlay_visualization: Optional[np.ndarray]  # (H, W, 3) RGB blended image
    crowd_level: Dict[str, Any]  # Illustrative classification
    is_live_telemetry: bool = False
    is_historical_baseline: bool = False
    method_description: str = "Spatial density map integration"
    inference_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert prediction to dictionary, omitting large raw arrays for light serialization."""
        return {
            "estimated_count": self.estimated_count,
            "integer_count": self.integer_count,
            "model_name": self.model_name,
            "status": self.status,
            "status_message": self.status_message,
            "image_shape": self.image_shape,
            "crowd_level": self.crowd_level.get("label", "Unknown"),
            "crowd_level_color": self.crowd_level.get("color", "#6c757d"),
            "crowd_level_description": self.crowd_level.get("description", ""),
            "is_live_telemetry": self.is_live_telemetry,
            "is_historical_baseline": self.is_historical_baseline,
            "method_description": self.method_description,
            "inference_time_ms": round(self.inference_time_ms, 2),
            "has_density_map": self.density_map is not None,
        }


def _build_detection_density_map(
    boxes: np.ndarray,
    orig_h: int,
    orig_w: int,
    downsample_factor: int = 8,
) -> np.ndarray:
    """Build a normalized 2D Gaussian density map centered on each detected person.

    Each detected bounding box contributes an exact unit integral (1.0), so the
    spatial sum of the returned density map matches the detected person count.
    """
    map_h = max(1, orig_h // downsample_factor)
    map_w = max(1, orig_w // downsample_factor)
    dmap = np.zeros((map_h, map_w), dtype=np.float32)

    if len(boxes) == 0:
        return dmap

    yy, xx = np.mgrid[0:map_h, 0:map_w].astype(np.float32)
    for box in boxes:
        x1, y1, x2, y2 = [float(v) for v in box]
        bw = max(1.0, (x2 - x1) / downsample_factor)
        bh = max(1.0, (y2 - y1) / downsample_factor)
        cx = ((x1 + x2) * 0.5) / downsample_factor
        # Anchor density peak over upper torso / head region
        cy = (y1 + 0.28 * (y2 - y1)) / downsample_factor
        sigma_x = max(1.5, bw * 0.22)
        sigma_y = max(1.5, bh * 0.18)

        kernel = np.exp(
            -0.5 * (((xx - cx) / sigma_x) ** 2 + ((yy - cy) / sigma_y) ** 2)
        ).astype(np.float32)
        k_sum = float(kernel.sum())
        if k_sum > 1e-8:
            dmap += kernel / k_sum

    return dmap


class VisualCrowdEstimator:
    """Estimator class coordinating image preprocessing, inference, and density visualization."""

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        device: str = "cpu",
        config: Optional[Dict[str, Any]] = None,
        use_mock_if_missing: bool = True,
        enable_hybrid_detection: bool = True,
    ):
        """Initialize the visual crowd estimator.

        Args:
            weights_path: Path to serialized CSRNet weights (.pth). If None, checks config.yaml.
            device: Computing device ('cpu' or 'cuda').
            config: Optional system configuration dictionary.
            use_mock_if_missing: If True, falls back to deterministic mock density generation
                                 when PyTorch or weights are unavailable, allowing end-to-end
                                 testing and UI verification without external downloads.
            enable_hybrid_detection: If True, augments CSRNet with a COCO-pretrained
                                     Faster R-CNN MobileNetV3-Large-FPN person detector on
                                     sparse / close-up scenes (< 20 people) where density
                                     regressors lose accuracy on large foreground subjects.
        """
        self.config = config or load_config()
        self.device = device
        self.use_mock_if_missing = use_mock_if_missing
        self.enable_hybrid_detection = enable_hybrid_detection
        self._detector = None
        self._detector_load_attempted = False

        vision_cfg = self.config.get("vision", {})
        self.model_name = vision_cfg.get("model_name", "CSRNet")

        # Resolve weights path
        configured_weights = vision_cfg.get("weights_path")
        candidate_weights = weights_path or configured_weights
        if candidate_weights is not None:
            w_path = Path(candidate_weights)
            if not w_path.is_file() and (ROOT / w_path).is_file():
                self.weights_path = ROOT / w_path
            else:
                self.weights_path = w_path
        else:
            self.weights_path = None

        self.model = None
        self.is_mock_mode = False
        self.status = "initialized"
        self.status_message = "Initialized"

        # Check PyTorch availability
        if not is_torch_available():
            if not self.use_mock_if_missing:
                raise ImportError(
                    "PyTorch is not installed. Install PyTorch or set use_mock_if_missing=True."
                )
            self.is_mock_mode = True
            self.status = "mock_mode"
            self.status_message = (
                "PyTorch is not installed in the active environment. Operating in mock mode. "
                "To enable deep learning inference, install PyTorch: "
                "pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu"
            )
        else:
            # PyTorch is available, attempt to load weights if present
            if self.weights_path and Path(self.weights_path).is_file():
                try:
                    self.model = load_csrnet_model(self.weights_path, device=self.device, strict=True)
                    self.status = "success"
                    self.is_mock_mode = False
                    self.status_message = f"CSRNet loaded successfully with weights from {self.weights_path}"
                except Exception as err:
                    # Incompatible or corrupted weights file!
                    # Do NOT silently fall back to mock mode if weights exist but are invalid!
                    self.status = "error"
                    self.is_mock_mode = False
                    self.model = None
                    self.status_message = f"Incompatible checkpoint at '{self.weights_path}': {err}"
                    if not self.use_mock_if_missing:
                        raise
            else:
                if not self.use_mock_if_missing:
                    raise FileNotFoundError(
                        f"CSRNet weights not found at {self.weights_path}. Download weights or enable mock mode."
                    )
                self.is_mock_mode = True
                self.status = "mock_mode"
                self.status_message = (
                    f"Model weights not found at '{self.weights_path}'. Operating in mock mode for pipeline verification."
                )

    def _get_person_detector(self):
        """Lazily load COCO-pretrained Faster R-CNN MobileNetV3-Large-FPN person detector."""
        if self._detector is not None or self._detector_load_attempted:
            return self._detector
        self._detector_load_attempted = True
        try:
            import torchvision
            detector = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
                weights="DEFAULT"
            )
            detector.to(self.device)
            detector.eval()
            self._detector = detector
        except Exception:
            self._detector = None
        return self._detector

    def _detect_persons(
        self,
        original_rgb: np.ndarray,
        score_threshold: float = 0.58,
    ) -> Tuple[int, np.ndarray]:
        """Run Faster R-CNN person detection (COCO label 1) on an RGB numpy image."""
        detector = self._get_person_detector()
        if detector is None:
            return 0, np.empty((0, 4), dtype=np.float32)

        import torch

        img_tensor = (
            torch.from_numpy(original_rgb)
            .permute(2, 0, 1)
            .float()
            .div(255.0)
            .to(self.device)
        )
        with torch.no_grad():
            outputs = detector([img_tensor])[0]

        labels = outputs["labels"].cpu().numpy()
        scores = outputs["scores"].cpu().numpy()
        boxes = outputs["boxes"].cpu().numpy()

        mask = (labels == 1) & (scores >= score_threshold)
        valid_boxes = boxes[mask]
        return int(len(valid_boxes)), valid_boxes

    def estimate(
        self,
        image_input: Any,
        return_density_map: bool = True,
        colormap: str = "jet",
        overlay_alpha: float = 0.45,
    ) -> VisionPrediction:
        """Estimate crowd count and generate density map from an image input.

        Args:
            image_input: Image file path, raw bytes, PIL Image, or NumPy array.
            return_density_map: Whether to compute and return density map and overlay visuals.
            colormap: Colormap name for density visualization ('jet', 'viridis', etc.).
            overlay_alpha: Blend weight for the heatmap overlay (0.0 to 1.0).

        Returns:
            VisionPrediction containing estimated counts, status, and visualization arrays.
        """
        start_time = time.perf_counter()

        # Step 1: Preprocess and validate image
        tensor, original_rgb, pad_info = preprocess_image_for_model(image_input, multiple=8)
        orig_h, orig_w = original_rgb.shape[:2]

        # Handle explicit checkpoint validation failure
        if self.status == "error":
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return VisionPrediction(
                estimated_count=0.0,
                integer_count=0,
                model_name=f"{self.model_name} (Checkpoint Error)",
                status="error",
                status_message=self.status_message,
                image_shape=original_rgb.shape,
                density_map=None,
                density_map_visualization=None,
                overlay_visualization=None,
                crowd_level={"label": "Error", "level": "UNKNOWN", "color": "#dc3545", "description": self.status_message},
                is_live_telemetry=False,
                is_historical_baseline=False,
                method_description="Inference aborted due to incompatible checkpoint",
                inference_time_ms=elapsed_ms,
            )

        density_map = None
        vis_heatmap = None
        vis_overlay = None
        est_count = 0.0

        # Step 2: Model inference or mock mode execution
        if self.is_mock_mode or self.model is None:
            # Deterministic mock estimation for testing & pipeline demonstration
            # Heuristic estimate based on image brightness/edges for realistic non-zero mock output
            grayscale = (0.299 * original_rgb[:, :, 0] + 0.587 * original_rgb[:, :, 1] + 0.114 * original_rgb[:, :, 2])
            # Derive deterministic pseudo-count between 5 and 45 based on image features
            variance_factor = float(np.std(grayscale))
            pseudo_count = round(max(4.0, min(65.0, (variance_factor * 0.4) + 10.0)), 1)
            est_count = float(pseudo_count)

            if return_density_map:
                map_h, map_w = max(1, orig_h // 8), max(1, orig_w // 8)
                density_map = generate_synthetic_density_map(
                    (map_h, map_w),
                    target_count=est_count,
                    seed=int(est_count * 10),
                )
            status_code = "mock_mode"
            model_display_name = f"{self.model_name} (Mock Mode)"
            method_desc = "Deterministic mock mode (synthetic spatial density fallback)"

        else:
            # PyTorch deep learning inference
            import torch

            input_tensor = torch.from_numpy(tensor).unsqueeze(0).to(self.device)
            with torch.no_grad():
                pred_tensor = self.model(input_tensor)
                raw_dmap = pred_tensor.squeeze().cpu().numpy()

            # Crop spatial padding applied during preprocessing
            dmap_cropped = unpad_density_map(raw_dmap, pad_info, downsample_factor=8)
            # Calculate crowd count from raw spatial integral (matching CSRNet reference implementation)
            csr_count = density_map_to_count(dmap_cropped)
            est_count = csr_count
            # Non-negative density map is strictly for visualization and heatmap generation
            density_map = np.maximum(dmap_cropped, 0.0)
            status_code = "success"
            model_display_name = f"{self.model_name} (Pretrained)"
            method_desc = "Spatial density map integration (sum over D(x, y))"

            # Hybrid sparse/close-up refinement: CSRNet is calibrated on distant surveillance heads
            # and can under-count close-up portraits or small groups (< 20 people).
            # In that sparse regime, augment with COCO-pretrained Faster R-CNN MobileNetV3-FPN for
            # exact person counts and detection-anchored Gaussian density heatmaps.
            if self.enable_hybrid_detection and csr_count < 20.0:
                det_count, det_boxes = self._detect_persons(original_rgb, score_threshold=0.58)
                if det_count >= 1:
                    img_area = float(max(1, orig_h * orig_w))
                    box_areas = (det_boxes[:, 2] - det_boxes[:, 0]) * (det_boxes[:, 3] - det_boxes[:, 1])
                    max_box_ratio = float(np.max(box_areas) / img_area) if len(box_areas) > 0 else 0.0
                    if max_box_ratio >= 0.05 or det_count >= csr_count * 0.35:
                        est_count = float(det_count)
                        if return_density_map:
                            density_map = _build_detection_density_map(
                                det_boxes, orig_h, orig_w, downsample_factor=8
                            )
                        model_display_name = f"{self.model_name} + Faster R-CNN (Hybrid)"
                        method_desc = (
                            f"Spatial density + Faster R-CNN hybrid "
                            f"(Detected: {det_count} people | CSRNet raw: {csr_count:.1f})"
                        )

        # Step 3: Density map visualization postprocessing
        if return_density_map and density_map is not None:
            # Resize density map to original image resolution for standalone visual display
            resized_dmap = cv2.resize(density_map, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
            resized_dmap = np.maximum(resized_dmap, 0.0)
            vis_heatmap = colorize_density_map(resized_dmap, colormap=colormap)
            vis_overlay = overlay_density_map(
                original_rgb,
                density_map,
                alpha=overlay_alpha,
                colormap=colormap,
            )

        rounded_est = round(est_count, 1)
        # Explicit round-half-up policy: 12.5 -> 13, avoiding banker's rounding (round-half-to-even)
        integer_count = round_half_up(rounded_est)

        # Step 4: Illustrative crowd density classification
        crowd_level_info = classify_crowd_level(integer_count, self.config)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return VisionPrediction(
            estimated_count=rounded_est,
            integer_count=integer_count,
            model_name=model_display_name,
            status=status_code,
            status_message=self.status_message,
            image_shape=original_rgb.shape,
            density_map=density_map,
            density_map_visualization=vis_heatmap,
            overlay_visualization=vis_overlay,
            crowd_level=crowd_level_info,
            is_live_telemetry=False,
            is_historical_baseline=False,
            method_description=method_desc,
            inference_time_ms=elapsed_ms,
        )
