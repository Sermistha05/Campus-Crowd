"""Unit tests for image loading, validation, and preprocessing in src/vision/preprocess.py."""

from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from src.vision.preprocess import (
    load_image,
    pad_to_multiple,
    preprocess_image_for_model,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMG_PATH = ROOT / "data" / "raw" / "visual" / "sample_corridor.jpg"


class TestVisionPreprocess(unittest.TestCase):
    """Test suite for image loading, validation, and tensor normalization."""

    def test_load_image_from_valid_path(self):
        """Verify loading image from an existing file path returns RGB (H, W, 3) uint8 array."""
        self.assertTrue(SAMPLE_IMG_PATH.is_file(), f"Sample image missing at {SAMPLE_IMG_PATH}")
        img_arr = load_image(SAMPLE_IMG_PATH)
        self.assertIsInstance(img_arr, np.ndarray)
        self.assertEqual(img_arr.ndim, 3)
        self.assertEqual(img_arr.shape[2], 3)
        self.assertEqual(img_arr.dtype, np.uint8)

    def test_load_image_from_pil(self):
        """Verify converting PIL Image instance to RGB NumPy array."""
        pil_img = Image.new("RGB", (100, 80), color=(128, 64, 32))
        arr = load_image(pil_img)
        self.assertEqual(arr.shape, (80, 100, 3))
        self.assertEqual(arr.dtype, np.uint8)
        self.assertEqual(tuple(arr[0, 0]), (128, 64, 32))

    def test_load_image_from_bytes(self):
        """Verify decoding an in-memory encoded image byte stream."""
        pil_img = Image.new("RGB", (64, 48), color=(20, 40, 60))
        bio = BytesIO()
        pil_img.save(bio, format="PNG")
        bio.seek(0)

        arr = load_image(bio.getvalue())
        self.assertEqual(arr.shape, (48, 64, 3))
        self.assertEqual(arr.dtype, np.uint8)

    def test_load_image_from_numpy_arrays(self):
        """Verify handling 2D grayscale, 3D RGB, and 4D RGBA NumPy arrays."""
        # 2D Grayscale -> (H, W, 3)
        gray = np.full((50, 60), 100, dtype=np.uint8)
        arr_gray = load_image(gray)
        self.assertEqual(arr_gray.shape, (50, 60, 3))

        # 3D RGBA -> (H, W, 3)
        rgba = np.full((50, 60, 4), 200, dtype=np.uint8)
        arr_rgba = load_image(rgba)
        self.assertEqual(arr_rgba.shape, (50, 60, 3))

        # Float array in [0.0, 1.0] -> [0, 255] uint8
        float_arr = np.ones((40, 40, 3), dtype=np.float32)
        arr_float = load_image(float_arr)
        self.assertEqual(arr_float.dtype, np.uint8)
        self.assertEqual(arr_float[0, 0, 0], 255)

    def test_load_image_non_existent_file(self):
        """Verify FileNotFoundError is raised when file path does not exist."""
        with self.assertRaises(FileNotFoundError):
            load_image(ROOT / "data" / "raw" / "visual" / "does_not_exist.jpg")

    def test_load_image_empty_and_none(self):
        """Verify ValueError is raised for None or empty inputs."""
        with self.assertRaises(ValueError):
            load_image(None)

        with self.assertRaises(ValueError):
            load_image(b"")

        with self.assertRaises(ValueError):
            load_image(np.array([]))

    def test_load_image_corrupted_file(self):
        """Verify ValueError is raised for corrupted non-image file content."""
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(b"NOT_A_VALID_IMAGE_HEADER_123456789")
            tmp_path = Path(tmp.name)

        try:
            with self.assertRaises(ValueError):
                load_image(tmp_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def test_load_image_invalid_types(self):
        """Verify ValueError on invalid input types like integer, float, or list."""
        for invalid in [123, 45.67, ["not", "an", "image"], {"a": 1}]:
            with self.assertRaises(ValueError):
                load_image(invalid)

    def test_load_image_invalid_dimensions(self):
        """Verify ValueError on 1D or 4D arrays or tiny images (<8x8)."""
        # 1D array
        with self.assertRaises(ValueError):
            load_image(np.zeros((100,), dtype=np.uint8))

        # 4D array
        with self.assertRaises(ValueError):
            load_image(np.zeros((2, 50, 50, 3), dtype=np.uint8))

        # Array smaller than 8x8
        with self.assertRaises(ValueError):
            load_image(np.zeros((4, 4, 3), dtype=np.uint8))

    def test_pad_to_multiple(self):
        """Verify spatial dimensions are padded to be divisible by target multiple."""
        test_img = np.zeros((47, 53, 3), dtype=np.uint8)
        padded, pad_info = pad_to_multiple(test_img, multiple=8)

        pad_top, pad_bottom, pad_left, pad_right = pad_info
        self.assertEqual(padded.shape[0] % 8, 0)
        self.assertEqual(padded.shape[1] % 8, 0)
        self.assertEqual(padded.shape[0], 47 + pad_top + pad_bottom)
        self.assertEqual(padded.shape[1], 53 + pad_left + pad_right)

    def test_preprocess_image_for_model(self):
        """Verify full preprocessing pipeline returns normalized tensor (3, H, W) and original RGB."""
        tensor, original_rgb, pad_info = preprocess_image_for_model(SAMPLE_IMG_PATH, multiple=8)

        self.assertIsInstance(tensor, np.ndarray)
        self.assertEqual(tensor.dtype, np.float32)
        self.assertEqual(tensor.ndim, 3)
        self.assertEqual(tensor.shape[0], 3)  # Channel-first format

        # Height and width must be divisible by 8
        self.assertEqual(tensor.shape[1] % 8, 0)
        self.assertEqual(tensor.shape[2] % 8, 0)

        # Original RGB must be uint8 (H, W, 3)
        self.assertIsInstance(original_rgb, np.ndarray)
        self.assertEqual(original_rgb.dtype, np.uint8)
        self.assertEqual(original_rgb.shape[2], 3)

    def test_imagenet_normalization_exact_formula(self):
        """Regression test: verify ImageNet normalization mathematically matches (x/255 - mean)/std."""
        # Solid pure red patch [255, 0, 0]
        solid_red = np.zeros((16, 16, 3), dtype=np.uint8)
        solid_red[:, :, 0] = 255
        tensor, orig, pad = preprocess_image_for_model(solid_red, multiple=8)

        # Expected normalized red channel: (1.0 - 0.485) / 0.229
        expected_r = (1.0 - 0.485) / 0.229
        # Expected normalized green channel: (0.0 - 0.456) / 0.224
        expected_g = (0.0 - 0.456) / 0.224
        # Expected normalized blue channel: (0.0 - 0.406) / 0.225
        expected_b = (0.0 - 0.406) / 0.225

        np.testing.assert_allclose(tensor[0, 0, 0], expected_r, rtol=1e-5)
        np.testing.assert_allclose(tensor[1, 0, 0], expected_g, rtol=1e-5)
        np.testing.assert_allclose(tensor[2, 0, 0], expected_b, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
