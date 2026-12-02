"""Density map postprocessing, integration, and visualization.

In visual crowd counting models (such as CSRNet), the network outputs a continuous
2D spatial density map D(x, y). The estimated crowd count is the spatial integral
(sum) over all pixels in the density map:
    N = sum_{x, y} D(x, y)

This module provides tools for:
- Integrating density maps to compute estimated counts.
- Converting density maps into high-contrast colormapped heatmaps.
- Overlaying semi-transparent heatmaps onto the original image.
- Generating deterministic synthetic density maps for unit testing and mock execution.
"""

from typing import Optional, Tuple, Union
import cv2
import numpy as np


# Supported OpenCV colormaps
COLORMAP_DICT = {
    "jet": cv2.COLORMAP_JET,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "inferno": cv2.COLORMAP_INFERNO,
    "plasma": cv2.COLORMAP_PLASMA,
    "hot": cv2.COLORMAP_HOT,
}


def round_half_up(val: float) -> int:
    """Round float to nearest integer with explicit round-half-up policy.

    Ensures .5 values round up to the nearest integer (e.g., 12.5 -> 13, 14.5 -> 15),
    avoiding Python's default banker's rounding (round-half-to-even) where 12.5 -> 12.

    Args:
        val: Numeric float value.

    Returns:
        Nearest integer under round-half-up convention.
    """
    if val >= 0:
        return int(np.floor(val + 0.5))
    return int(np.ceil(val - 0.5))


def density_map_to_count(density_map: np.ndarray) -> float:
    """Calculate the estimated crowd count by summing pixel values across the density map.

    Args:
        density_map: 2D NumPy array of shape (H_d, W_d).

    Returns:
        Estimated crowd count as a non-negative float.
    """
    if density_map is None or density_map.size == 0:
        return 0.0

    count = float(np.sum(density_map))
    return max(0.0, count)


def unpad_density_map(
    density_map: np.ndarray,
    pad_info: Tuple[int, int, int, int],
    downsample_factor: int = 8,
) -> np.ndarray:
    """Crop padding from a density map that was produced from a padded input image.

    Args:
        density_map: 2D array of shape (H_padded // factor, W_padded // factor).
        pad_info: Tuple of (pad_top, pad_bottom, pad_left, pad_right) applied to original image.
        downsample_factor: Network spatial downsampling factor (typically 8 for CSRNet).

    Returns:
        Cropped density map matching original image aspect ratio.
    """
    pad_top, pad_bottom, pad_left, pad_right = pad_info
    if pad_top == 0 and pad_bottom == 0 and pad_left == 0 and pad_right == 0:
        return density_map

    d_top = pad_top // downsample_factor
    d_left = pad_left // downsample_factor
    h, w = density_map.shape[:2]

    # Calculate end indices
    d_bottom = h - (pad_bottom // downsample_factor) if pad_bottom > 0 else h
    d_right = w - (pad_right // downsample_factor) if pad_right > 0 else w

    d_bottom = max(d_top + 1, d_bottom)
    d_right = max(d_left + 1, d_right)

    return density_map[d_top:d_bottom, d_left:d_right]


def colorize_density_map(
    density_map: np.ndarray,
    colormap: str = "jet",
) -> np.ndarray:
    """Convert a 2D density map into an RGB heatmap image.

    Args:
        density_map: 2D array of float density values.
        colormap: Colormap name ('jet', 'viridis', 'inferno', 'plasma', 'hot').

    Returns:
        RGB image array of shape (H, W, 3) with dtype uint8.
    """
    if density_map is None or density_map.size == 0:
        raise ValueError("Density map is empty or None.")

    # Flatten if 3D with singleton channel (1, H, W) or (H, W, 1)
    d_map = np.squeeze(density_map)
    if d_map.ndim != 2:
        raise ValueError(f"Density map must be 2D after squeezing, got shape {d_map.shape}.")

    # Normalize to [0, 255]
    min_val = float(d_map.min())
    max_val = float(d_map.max())

    if max_val > min_val:
        norm_map = ((d_map - min_val) / (max_val - min_val) * 255.0).astype(np.uint8)
    else:
        norm_map = np.zeros_like(d_map, dtype=np.uint8)

    cmap_code = COLORMAP_DICT.get(colormap.lower(), cv2.COLORMAP_JET)
    bgr_heatmap = cv2.applyColorMap(norm_map, cmap_code)
    rgb_heatmap = cv2.cvtColor(bgr_heatmap, cv2.COLOR_BGR2RGB)

    return rgb_heatmap


def overlay_density_map(
    original_image: np.ndarray,
    density_map: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> np.ndarray:
    """Overlay a density heatmap on the original image with alpha blending.

    Args:
        original_image: RGB array of shape (H, W, 3) uint8.
        density_map: 2D array of shape (H_d, W_d).
        alpha: Blend weight for the heatmap overlay (0.0 to 1.0).
        colormap: Colormap name (default 'jet').

    Returns:
        Blended RGB image array of shape (H, W, 3) uint8.
    """
    if original_image is None or original_image.size == 0:
        raise ValueError("Original image is empty or None.")
    if original_image.ndim != 3 or original_image.shape[2] != 3:
        raise ValueError(f"Original image must be (H, W, 3) RGB, got {original_image.shape}.")

    h, w = original_image.shape[:2]
    d_map = np.squeeze(density_map)
    if d_map.ndim != 2:
        raise ValueError(f"Density map must be 2D, got shape {d_map.shape}.")

    # Resize density map to original image resolution using bicubic interpolation
    resized_dmap = cv2.resize(d_map, (w, h), interpolation=cv2.INTER_CUBIC)
    resized_dmap = np.maximum(resized_dmap, 0.0)

    # Colorize resized density map
    rgb_heatmap = colorize_density_map(resized_dmap, colormap=colormap)

    # Alpha blending: (1 - alpha) * original + alpha * heatmap
    alpha_clamped = max(0.0, min(1.0, float(alpha)))
    blended = cv2.addWeighted(
        original_image.astype(np.uint8),
        1.0 - alpha_clamped,
        rgb_heatmap,
        alpha_clamped,
        0,
    )
    return blended


def generate_synthetic_density_map(
    spatial_shape: Tuple[int, int],
    target_count: float = 20.0,
    seed: Optional[int] = 42,
) -> np.ndarray:
    """Generate a realistic synthetic 2D Gaussian mixture density map.

    Used for unit testing, CI pipelines, and mock inference modes when model weights
    have not yet been downloaded. The sum of the density map is calibrated to match
    the target crowd count.

    Args:
        spatial_shape: (height, width) of the density map.
        target_count: Target total crowd count.
        seed: Random seed for deterministic reproducibility.

    Returns:
        2D NumPy array with shape spatial_shape and sum equal to target_count.
    """
    h, w = spatial_shape
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid spatial shape ({h}, {w}). Must be positive.")

    if target_count <= 0:
        return np.zeros((h, w), dtype=np.float32)

    rng = np.random.default_rng(seed)
    num_peaks = max(1, int(round(target_count)))
    density = np.zeros((h, w), dtype=np.float32)

    # Generate Gaussian distributions around randomly placed points
    y_coords, x_coords = np.mgrid[0:h, 0:w]

    for _ in range(num_peaks):
        center_x = rng.uniform(w * 0.1, w * 0.9)
        center_y = rng.uniform(h * 0.1, h * 0.9)
        sigma = rng.uniform(2.0, max(3.0, min(h, w) * 0.08))

        gaussian = np.exp(-((x_coords - center_x) ** 2 + (y_coords - center_y) ** 2) / (2 * sigma ** 2))
        density += gaussian.astype(np.float32)

    # Normalize total sum exactly to target_count
    current_sum = float(density.sum())
    if current_sum > 0:
        density = (density / current_sum) * float(target_count)

    return density.astype(np.float32)
