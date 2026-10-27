"""Inference entrypoint and CLI for visual crowd density estimation.

Usage:
    python src/vision/inference.py --image data/raw/visual/sample_corridor.jpg
    python src/vision/inference.py --image path/to/image.jpg --output output_overlay.jpg
"""

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Union
import cv2

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vision.estimator import VisionPrediction, VisualCrowdEstimator
from src.vision.models import get_csrnet_specs, is_torch_available


def estimate_crowd_from_image(
    image_input: Any,
    weights_path: Optional[Union[str, Path]] = None,
    device: str = "cpu",
    return_density_map: bool = True,
    colormap: str = "jet",
    overlay_alpha: float = 0.45,
    use_mock_if_missing: bool = True,
) -> VisionPrediction:
    """Convenience function to estimate crowd count from an image.

    Args:
        image_input: Path, bytes, PIL Image, or NumPy array.
        weights_path: Optional path to CSRNet .pth model weights.
        device: 'cpu' or 'cuda'.
        return_density_map: Whether to return 2D density map and colored overlays.
        colormap: Name of colormap ('jet', 'viridis', etc.).
        overlay_alpha: Blending weight for density overlay (0.0 to 1.0).
        use_mock_if_missing: Fall back to deterministic mock if weights/torch are missing.

    Returns:
        VisionPrediction object.
    """
    estimator = VisualCrowdEstimator(
        weights_path=weights_path,
        device=device,
        use_mock_if_missing=use_mock_if_missing,
    )
    return estimator.estimate(
        image_input=image_input,
        return_density_map=return_density_map,
        colormap=colormap,
        overlay_alpha=overlay_alpha,
    )


def main():
    """Command-line interface for running visual crowd inference."""
    parser = argparse.ArgumentParser(
        description="Estimate crowd count and generate density map from an image."
    )
    parser.add_argument(
        "--image",
        type=str,
        default="data/raw/visual/sample_corridor.jpg",
        help="Path to input image file (e.g. data/raw/visual/sample_corridor.jpg)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional path to CSRNet weights (.pth).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to save density overlay image (e.g. reports/figures/sample_overlay.jpg)",
    )
    parser.add_argument(
        "--colormap",
        type=str,
        default="jet",
        choices=["jet", "viridis", "inferno", "plasma", "hot"],
        help="Colormap for density heatmap.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Inference compute device.",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Display model specifications and dependency status.",
    )

    args = parser.parse_args()

    if args.info:
        specs = get_csrnet_specs()
        print("\n=== CSRNet Architecture & Dependency Specifications ===")
        for k, v in specs.items():
            print(f"  {k:24}: {v}")
        print()
        return

    image_path = Path(args.image)
    if not image_path.is_file():
        print(f"Error: Specified image file not found at '{image_path}'.", file=sys.stderr)
        sys.exit(1)

    print(f"\nProcessing image: {image_path}")
    print(f"PyTorch installed: {is_torch_available()}")

    try:
        pred = estimate_crowd_from_image(
            image_input=image_path,
            weights_path=args.weights,
            device=args.device,
            colormap=args.colormap,
            use_mock_if_missing=True,
        )

        print("\n=== Visual Crowd Estimation Result ===")
        print(f"  Model Name          : {pred.model_name}")
        print(f"  Status              : {pred.status}")
        print(f"  Status Note         : {pred.status_message}")
        print(f"  Image Shape (H,W,C) : {pred.image_shape}")
        print(f"  Estimated Count     : {pred.estimated_count:.1f} people (Integer: {pred.integer_count})")
        print(f"  Illustrative Level  : {pred.crowd_level['label']} ({pred.crowd_level.get('description', '')})")
        print(f"  Inference Time      : {pred.inference_time_ms:.1f} ms")
        print(f"  Live Telemetry      : {pred.is_live_telemetry} (Independent static image estimation)")
        print("=======================================\n")

        if args.output and pred.overlay_visualization is not None:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            # OpenCV write expects BGR
            bgr = cv2.cvtColor(pred.overlay_visualization, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_p), bgr)
            print(f"Saved visualization overlay to: {out_p}")

    except Exception as err:
        print(f"Error during visual crowd inference: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
