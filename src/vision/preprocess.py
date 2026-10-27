"""Image preprocessing and input validation for visual crowd counting.

This module provides robust image ingestion from multiple sources (file paths,
raw byte streams, PIL Images, or NumPy arrays), validates input dimensions and
data integrity, and prepares normalized tensors/arrays for density estimation models.
"""

from io import BytesIO
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np
from PIL import Image

# Standard ImageNet normalization parameters (used by VGG-16 / CSRNet)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def load_image(
    image_input: Union[str, Path, bytes, BytesIO, Image.Image, np.ndarray],
) -> np.ndarray:
    """Load and validate an image into a standard RGB NumPy array (H, W, 3) uint8.

    Args:
        image_input: File path (str/Path), raw bytes/BytesIO, PIL Image, or NumPy array.

    Returns:
        NumPy array of shape (H, W, 3) with dtype uint8 (RGB format).

    Raises:
        FileNotFoundError: If a given file path does not exist.
        ValueError: If image input is empty, corrupted, has invalid dimensions, or invalid type.
    """
    if image_input is None:
        raise ValueError("Image input cannot be None.")

    # 1. Handle file path
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.is_file():
            raise FileNotFoundError(f"Image file does not exist: {path}")
        try:
            with Image.open(path) as img:
                pil_img = img.convert("RGB")
                arr = np.array(pil_img, dtype=np.uint8)
        except Exception as err:
            raise ValueError(f"Failed to read image from file '{path}': {err}") from err

    # 2. Handle raw bytes / BytesIO
    elif isinstance(image_input, (bytes, BytesIO)):
        bio = image_input if isinstance(image_input, BytesIO) else BytesIO(image_input)
        if bio.getbuffer().nbytes == 0:
            raise ValueError("Provided image byte buffer is empty.")
        try:
            with Image.open(bio) as img:
                pil_img = img.convert("RGB")
                arr = np.array(pil_img, dtype=np.uint8)
        except Exception as err:
            raise ValueError(f"Failed to decode image from bytes: {err}") from err

    # 3. Handle PIL Image
    elif isinstance(image_input, Image.Image):
        try:
            pil_img = image_input.convert("RGB")
            arr = np.array(pil_img, dtype=np.uint8)
        except Exception as err:
            raise ValueError(f"Failed to convert PIL Image to RGB array: {err}") from err

    # 4. Handle NumPy array
    elif isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.size == 0:
            raise ValueError("Input NumPy array is empty.")

        # Ensure numeric type
        if not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"NumPy array must be numeric, got dtype {arr.dtype}.")

        # Convert float in [0, 1] to uint8 [0, 255] if applicable
        if np.issubdtype(arr.dtype, np.floating):
            if arr.max() <= 1.0 and arr.min() >= 0.0:
                arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
            else:
                arr = arr.clip(0, 255).astype(np.uint8)
        else:
            arr = arr.clip(0, 255).astype(np.uint8)

        # Handle 2D (grayscale) -> (H, W, 3)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.ndim == 3:
            if arr.shape[2] == 1:
                arr = np.concatenate([arr] * 3, axis=-1)
            elif arr.shape[2] == 4:
                # RGBA -> RGB
                arr = arr[:, :, :3]
            elif arr.shape[2] != 3:
                raise ValueError(
                    f"Expected 3 channels (RGB) or 1 channel (grayscale), but array has shape {arr.shape}."
                )
        else:
            raise ValueError(
                f"Image array must be 2D or 3D, got {arr.ndim}D array with shape {arr.shape}."
            )

    else:
        raise ValueError(
            f"Unsupported image input type: {type(image_input).__name__}. "
            "Expected str, Path, bytes, BytesIO, PIL.Image, or np.ndarray."
        )

    # Final dimension & sanity checks
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Image array must have shape (H, W, 3), got {arr.shape}.")
    if arr.shape[0] < 8 or arr.shape[1] < 8:
        raise ValueError(
            f"Image dimensions too small ({arr.shape[0]}x{arr.shape[1]}). Minimum supported is 8x8."
        )

    return arr


def pad_to_multiple(
    image: np.ndarray,
    multiple: int = 8,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Pad spatial dimensions (H, W) so that both height and width are divisible by `multiple`.

    CNN backbones with pooling (like VGG-16 with 3 pooling stages) downsample
    the spatial dimensions by 8x. Padding guarantees integer feature map dimensions.

    Args:
        image: RGB array of shape (H, W, 3).
        multiple: Integer factor the dimensions must be divisible by (default 8).

    Returns:
        Tuple of (padded_image, (pad_top, pad_bottom, pad_left, pad_right)).
    """
    h, w = image.shape[:2]
    rem_h = h % multiple
    rem_w = w % multiple

    pad_h = (multiple - rem_h) % multiple
    pad_w = (multiple - rem_w) % multiple

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    if pad_h == 0 and pad_w == 0:
        return image, (0, 0, 0, 0)

    # Pad with edge replication to avoid introducing artificial border artifacts
    padded = np.pad(
        image,
        ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
        mode="edge",
    )
    return padded, (pad_top, pad_bottom, pad_left, pad_right)


def preprocess_image_for_model(
    image_input: Union[str, Path, bytes, BytesIO, Image.Image, np.ndarray],
    multiple: int = 8,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    """Preprocess image for CNN crowd counting model inference.

    Steps:
    1. Loads and validates input to RGB uint8 (H, W, 3).
    2. Pads spatial dimensions to be divisible by `multiple`.
    3. Normalizes pixel values into standard ImageNet normalized float32 tensor (3, H_pad, W_pad).

    Args:
        image_input: Any supported image input.
        multiple: Spatial divisibility requirement (default: 8).

    Returns:
        Tuple of:
            - normalized_tensor: shape (3, H_pad, W_pad), float32 normalized.
            - original_image: shape (H, W, 3), uint8 RGB.
            - padding_info: (pad_top, pad_bottom, pad_left, pad_right).
    """
    rgb_img = load_image(image_input)
    padded_img, pad_info = pad_to_multiple(rgb_img, multiple=multiple)

    # Transpose (H, W, 3) -> (3, H, W) and scale to [0, 1]
    tensor = padded_img.transpose(2, 0, 1).astype(np.float32) / 255.0

    # Apply ImageNet normalization: (x - mean) / std
    tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD

    return tensor, rgb_img, pad_info
