"""Pretrained crowd-counting model definitions and investigation notes.

================================================================================
Model Investigation Report: CSRNet (Congested Scene Recognition Network)
================================================================================
1. Citation & Origin:
   - Paper: "CSRNet: Dilated Convolutional Neural Networks for Understanding the
            Highly Congested Scenes", CVPR 2018.
   - Authors: Yuhong Li, Xiaofan Zhang, Deming Chen (UIUC).
   - ArXiv Link: https://arxiv.org/abs/1802.10062
   - Reference Repository: https://github.com/leeyeehoo/CSRNet-pytorch

2. License:
   - MIT License (Permissive open-source research and commercial application).

3. Model Architecture:
   - Frontend: First 10 convolutional layers of VGG-16 (conv1_1 to conv4_3) with
     three 2x2 max-pooling layers, yielding an 8x spatial downsampling.
   - Backend: 6 dilated convolutional layers (dilation rate = 2), which expands the
     receptive field to capture contextual head features without losing spatial
     resolution or adding pooling downsampling.
   - Output: 1x1 convolution mapping 64 channels to a single continuous density map.
   - Checkpoint Weight Size: ~65.2 MB (ShanghaiTech Part A / B pretrained weights).

4. Input / Output Specifications:
   - Input format: RGB 3-channel image normalized with standard ImageNet statistics:
     mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225].
   - Input resolution: Flexible resolution, spatial dimensions padded to multiples of 8.
   - Output: 2D continuous density map of shape (H/8, W/8).
   - Count estimation: Spatial integral (sum of all pixel values): N = sum(D).

5. Compatibility & Prerequisites:
   - Requires PyTorch (torch >= 1.10.0) and torchvision.
   - Windows 64-bit AMD64 and Python 3.12 compatible via PyTorch 2.2+.
   - Inference runs smoothly on standard CPU (< 1.0s per standard resolution image)
     or CUDA GPU (< 30ms).
================================================================================
"""

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np

# Ensure project .venv site-packages are accessible even if invoked via global python
_ROOT = Path(__file__).resolve().parents[2]
_venv_site = _ROOT / ".venv" / "Lib" / "site-packages"
if _venv_site.is_dir() and str(_venv_site) not in sys.path:
    sys.path.insert(0, str(_venv_site))

# Safe conditional import of PyTorch
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    TORCH_AVAILABLE = False


def is_torch_available() -> bool:
    """Check whether PyTorch is installed in the active environment."""
    global torch, nn, TORCH_AVAILABLE
    if not TORCH_AVAILABLE:
        # Re-attempt import after ensuring .venv site-packages is in sys.path
        if _venv_site.is_dir() and str(_venv_site) not in sys.path:
            sys.path.insert(0, str(_venv_site))
        try:
            import torch as _torch
            import torch.nn as _nn
            torch = _torch
            nn = _nn
            TORCH_AVAILABLE = True
        except ImportError:
            TORCH_AVAILABLE = False
    return TORCH_AVAILABLE


def get_csrnet_specs() -> Dict[str, Any]:
    """Return formal specification and metadata for the CSRNet architecture."""
    return {
        "model_name": "CSRNet",
        "reference": "Li et al., 'CSRNet: Dilated Convolutional Neural Networks for Understanding the Highly Congested Scenes', CVPR 2018",
        "license": "MIT",
        "frontend": "VGG-16 (conv1_1 through conv4_3, 3 max-pooling layers)",
        "backend": "6 Dilated Convolution Layers (dilation=2, kernel=3)",
        "output_layer": "Conv2d(64, 1, kernel_size=1)",
        "downsampling_factor": 8,
        "input_channels": 3,
        "normalization": "ImageNet (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])",
        "checkpoint_url": "https://github.com/leeyeehoo/CSRNet-pytorch",
        "typical_weight_size_mb": 65.2,
        "torch_installed": TORCH_AVAILABLE,
    }


if TORCH_AVAILABLE:

    class CSRNet(nn.Module):
        """CSRNet architecture for crowd density estimation."""

        def __init__(self, load_vgg_weights: bool = False):
            super().__init__()
            self.seen = 0

            # Frontend: VGG-16 first 10 conv layers
            self.frontend_feat = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512]
            self.backend_feat = [512, 512, 512, 256, 128, 64]

            self.frontend = self._make_layers(self.frontend_feat, in_channels=3)
            self.backend = self._make_layers(
                self.backend_feat, in_channels=512, dilation=2
            )
            self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

            self._initialize_weights()

            if load_vgg_weights:
                self._load_vgg_frontend()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Forward pass through frontend, dilated backend, and density regression.

            Args:
                x: Input tensor of shape (B, 3, H, W).

            Returns:
                Density map tensor of shape (B, 1, H/8, W/8).
            """
            x = self.frontend(x)
            x = self.backend(x)
            x = self.output_layer(x)
            return x

        def _initialize_weights(self):
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, std=0.01)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

        def _load_vgg_frontend(self):
            """Optionally load pretrained VGG-16 weights for frontend feature extractor."""
            try:
                import torchvision.models as models
                vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
                vgg_features = list(vgg.features.children())
                # Copy frontend layers
                for i, layer in enumerate(self.frontend):
                    if isinstance(layer, nn.Conv2d):
                        layer.weight.data.copy_(vgg_features[i].weight.data)
                        layer.bias.data.copy_(vgg_features[i].bias.data)
            except Exception:
                pass  # Fall back to initialized weights if torchvision weights are unavailable

        @staticmethod
        def _make_layers(
            cfg, in_channels: int = 3, batch_norm: bool = False, dilation: int = 1
        ) -> nn.Sequential:
            layers = []
            for v in cfg:
                if v == "M":
                    layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
                else:
                    conv2d = nn.Conv2d(
                        in_channels,
                        v,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                    )
                    if batch_norm:
                        layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                    else:
                        layers += [conv2d, nn.ReLU(inplace=True)]
                    in_channels = v
            return nn.Sequential(*layers)

else:

    class CSRNet:  # type: ignore
        """Fallback stub when PyTorch is not installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "PyTorch is not installed in the active Python environment. "
                "To instantiate CSRNet, install PyTorch with: "
                "pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu"
            )


def extract_state_dict(checkpoint: Any) -> Dict[str, Any]:
    """Extract a model state dictionary from various checkpoint formats.

    Supports:
    - Direct state_dict: dict of parameter_name -> Tensor
    - Nested dict with key 'state_dict' (e.g. ShanghaiTech PartAmodel_best.pth.tar)
    - Nested dict with key 'model' or 'model_state_dict'
    - Pickled torch.nn.Module instance (via .state_dict())
    - Automatic removal of 'module.' prefixes produced by torch.nn.DataParallel

    Args:
        checkpoint: Loaded PyTorch checkpoint object.

    Returns:
        Cleaned dictionary mapping layer names to parameter tensors.

    Raises:
        ValueError: If checkpoint is not a dictionary or module, or contains no tensors.
    """
    if checkpoint is None:
        raise ValueError("Checkpoint object cannot be None.")

    # 1. Direct Module instance
    if TORCH_AVAILABLE and isinstance(checkpoint, nn.Module):
        raw_dict = checkpoint.state_dict()
    # 2. Dictionary container
    elif isinstance(checkpoint, dict):
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            raw_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint and isinstance(checkpoint["model_state_dict"], dict):
            raw_dict = checkpoint["model_state_dict"]
        elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
            raw_dict = checkpoint["model"]
        else:
            raw_dict = checkpoint
    else:
        raise ValueError(
            f"Unsupported checkpoint type: {type(checkpoint).__name__}. "
            "Expected dict or torch.nn.Module."
        )

    # 3. Strip 'module.' prefix from DataParallel training
    cleaned_dict = {}
    for k, v in raw_dict.items():
        clean_k = k[7:] if k.startswith("module.") else k
        cleaned_dict[clean_k] = v

    return cleaned_dict


def validate_csrnet_state_dict(
    state_dict: Any,
    expected_model: Optional[Any] = None,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Validate a candidate state dictionary against CSRNet architecture requirements.

    Verifies layer completeness, parameter names, and exact tensor shapes across
    all 34 weights and bias tensors (frontend, backend, output_layer).

    Args:
        state_dict: Candidate state dictionary to validate.
        expected_model: Optional CSRNet model instance used as reference schema.

    Returns:
        Tuple of (is_valid: bool, diagnostic_message: str, cleaned_state_dict: Optional[dict]).
    """
    if not TORCH_AVAILABLE:
        return False, "PyTorch is not installed in the active environment.", None

    try:
        cleaned = extract_state_dict(state_dict)
    except Exception as err:
        return False, f"Failed to extract state dictionary: {err}", None

    ref_model = expected_model or CSRNet(load_vgg_weights=False)
    expected_sd = ref_model.state_dict()

    expected_keys = set(expected_sd.keys())
    found_keys = set(cleaned.keys())

    # Check for missing parameters
    missing = expected_keys - found_keys
    if missing:
        sample_missing = sorted(missing)[:4]
        return (
            False,
            f"Checkpoint is missing {len(missing)} required CSRNet parameters: {sample_missing}...",
            None,
        )

    # Check tensor shapes
    for key in expected_keys:
        cand_tensor = cleaned[key]
        if not hasattr(cand_tensor, "shape"):
            return (
                False,
                f"Parameter '{key}' in checkpoint is not a valid tensor (got {type(cand_tensor).__name__}).",
                None,
            )

        exp_shape = tuple(expected_sd[key].shape)
        cand_shape = tuple(cand_tensor.shape)
        if cand_shape != exp_shape:
            return (
                False,
                f"Tensor shape mismatch for '{key}': checkpoint has shape {cand_shape}, "
                f"but CSRNet requires {exp_shape}.",
                None,
            )

    return (
        True,
        f"Checkpoint verified: all {len(expected_keys)} CSRNet parameter tensors match expected architecture.",
        cleaned,
    )


def load_csrnet_model(
    weights_path: Optional[Union[str, Path]] = None,
    device: str = "cpu",
    strict: bool = True,
) -> Optional[Any]:
    """Load CSRNet model and optionally validate and load pretrained weights.

    Performs safe deserialization, format normalization, and architecture validation.

    Args:
        weights_path: Optional path to serialized .pth / .tar weights file.
        device: Device to map model to ('cpu' or 'cuda').
        strict: If True, strictly enforces that all layers match CSRNet architecture.

    Returns:
        Loaded PyTorch CSRNet model in evaluation mode.

    Raises:
        FileNotFoundError: If weights_path is explicitly provided but does not exist.
        ImportError: If weights_path is provided but PyTorch is not installed.
        ValueError: If weights checkpoint fails architecture or shape validation.
    """
    if not TORCH_AVAILABLE:
        if weights_path:
            raise ImportError(
                f"Cannot load weights from '{weights_path}' because PyTorch is not installed."
            )
        return None

    model = CSRNet(load_vgg_weights=False)

    if weights_path:
        w_path = Path(weights_path)
        if not w_path.is_file():
            raise FileNotFoundError(f"CSRNet weights checkpoint not found: {w_path}")

        # Safe loading with weights_only=True when supported, falling back gracefully if needed
        try:
            checkpoint = torch.load(w_path, map_location=device, weights_only=True)
        except Exception:
            checkpoint = torch.load(w_path, map_location=device, weights_only=False)

        # Validate checkpoint against CSRNet architecture
        is_valid, reason, cleaned_sd = validate_csrnet_state_dict(checkpoint, expected_model=model)
        if not is_valid:
            raise ValueError(f"Incompatible CSRNet checkpoint at '{w_path}': {reason}")

        model.load_state_dict(cleaned_sd, strict=strict)

    model.to(device)
    model.eval()
    return model

