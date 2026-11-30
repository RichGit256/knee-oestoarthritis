"""Domain-specific preprocessing functions for knee radiograph images."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def _to_uint8_array(image: np.ndarray | Image.Image) -> np.ndarray:
    """Convert a PIL Image or NumPy array into a uint8 NumPy array."""
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return arr
    if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0 and arr.min() >= 0.0:
        return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def crop_knee_joint_region(
    image: np.ndarray | Image.Image,
    top_margin: float = 0.15,
    bottom_margin: float = 0.15,
    left_margin: float = 0.08,
    right_margin: float = 0.08,
    target_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Crop peripheral femur/tibia shaft padding and outer soft-tissue borders.

    Standardised AP knee radiographs in the OAI benchmark centre the tibiofemoral
    joint space. Removing vertical shaft margins (``top_margin``, ``bottom_margin``)
    and lateral/medial soft-tissue borders (``left_margin``, ``right_margin``)
    retains the femoral condyles, tibial plateau, and joint space where early KL
    Grade 1 osteophytes and narrowing appear.

    Parameters
    ----------
    image:
        Input radiograph as a 2D grayscale ``(H, W)`` or 3D ``(H, W, C)`` array,
        or a ``PIL.Image.Image``.
    top_margin, bottom_margin, left_margin, right_margin:
        Fractional margins in ``[0.0, 0.49)`` trimmed from each image edge.
    target_size:
        Optional ``(width, height)`` to resize the cropped region back to.
        If ``None``, returns the cropped ROI at its native cropped dimensions.
    """
    for name, val in (
        ("top_margin", top_margin),
        ("bottom_margin", bottom_margin),
        ("left_margin", left_margin),
        ("right_margin", right_margin),
    ):
        if not 0.0 <= val < 0.5:
            raise ValueError(f"{name} must be in [0.0, 0.5), got {val}.")
    if top_margin + bottom_margin >= 1.0:
        raise ValueError("top_margin + bottom_margin must be < 1.0.")
    if left_margin + right_margin >= 1.0:
        raise ValueError("left_margin + right_margin must be < 1.0.")

    arr = _to_uint8_array(image)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}.")

    height, width = arr.shape[:2]
    y_start = int(round(height * top_margin))
    y_end = int(round(height * (1.0 - bottom_margin)))
    x_start = int(round(width * left_margin))
    x_end = int(round(width * (1.0 - right_margin)))

    if y_end <= y_start or x_end <= x_start:
        raise ValueError(
            f"Invalid crop bounds ({y_start}:{y_end}, {x_start}:{x_end}) "
            f"for image shape {arr.shape}."
        )

    cropped = arr[y_start:y_end, x_start:x_end].copy()

    if target_size is not None:
        tgt_w, tgt_h = target_size
        interp = (
            cv2.INTER_AREA
            if (tgt_w < cropped.shape[1] or tgt_h < cropped.shape[0])
            else cv2.INTER_CUBIC
        )
        cropped = cv2.resize(cropped, (tgt_w, tgt_h), interpolation=interp)

    return cropped


def apply_clahe_luminance(
    image: np.ndarray | Image.Image,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    preserve_channels: bool = True,
) -> np.ndarray:
    """Apply CLAHE to the grayscale luminance channel to enhance bone/osteophyte contrast.

    Parameters
    ----------
    image:
        Input radiograph as a 2D grayscale ``(H, W)`` array, 3D RGB ``(H, W, 3)``
        array, or ``PIL.Image.Image``.
    clip_limit:
        Contrast limiting threshold passed to ``cv2.createCLAHE`` to prevent noise
        over-amplification in homogeneous soft-tissue regions.
    tile_grid_size:
        Grid dimensions ``(cols, rows)`` for local histogram equalisation.
    preserve_channels:
        When ``True`` and given a 3-channel RGB image, converts RGB -> CIE LAB,
        applies CLAHE strictly to the ``L`` luminance channel, and converts back
        to RGB. When ``False``, returns the single-channel enhanced luminance plane.
    """
    if clip_limit <= 0:
        raise ValueError(f"clip_limit must be positive, got {clip_limit}.")

    arr = _to_uint8_array(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    if arr.ndim == 2:
        return clahe.apply(arr)

    if arr.ndim == 3 and arr.shape[2] == 1:
        enhanced = clahe.apply(arr[:, :, 0])
        return enhanced[:, :, None] if preserve_channels else enhanced

    if arr.ndim == 3 and arr.shape[2] == 3:
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        if preserve_channels:
            return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return lab[:, :, 0]

    raise ValueError(f"Unsupported image shape for CLAHE: {arr.shape}.")


def preprocess_radiograph(
    image: np.ndarray | Image.Image,
    apply_crop: bool = True,
    apply_clahe: bool = True,
    top_margin: float = 0.15,
    bottom_margin: float = 0.15,
    left_margin: float = 0.08,
    right_margin: float = 0.08,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    target_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Run configurable joint-region cropping and CLAHE luminance enhancement."""
    out = _to_uint8_array(image)
    if apply_crop:
        out = crop_knee_joint_region(
            out,
            top_margin=top_margin,
            bottom_margin=bottom_margin,
            left_margin=left_margin,
            right_margin=right_margin,
            target_size=None,
        )
    if apply_clahe:
        out = apply_clahe_luminance(
            out,
            clip_limit=clip_limit,
            tile_grid_size=tile_grid_size,
            preserve_channels=True,
        )
    if target_size is not None:
        tgt_w, tgt_h = target_size
        interp = (
            cv2.INTER_AREA
            if (tgt_w < out.shape[1] or tgt_h < out.shape[0])
            else cv2.INTER_CUBIC
        )
        out = cv2.resize(out, (tgt_w, tgt_h), interpolation=interp)
    return out


class KOAPreprocessingTransform:
    """PyTorch/torchvision-compatible PIL transform for KOA domain preprocessing."""

    def __init__(
        self,
        apply_crop: bool = True,
        apply_clahe: bool = True,
        top_margin: float = 0.15,
        bottom_margin: float = 0.15,
        left_margin: float = 0.08,
        right_margin: float = 0.08,
        clip_limit: float = 2.0,
        tile_grid_size: tuple[int, int] = (8, 8),
        target_size: tuple[int, int] | None = (224, 224),
    ) -> None:
        self.apply_crop = apply_crop
        self.apply_clahe = apply_clahe
        self.top_margin = top_margin
        self.bottom_margin = bottom_margin
        self.left_margin = left_margin
        self.right_margin = right_margin
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.target_size = target_size

    def __call__(self, image: Image.Image) -> Image.Image:
        processed = preprocess_radiograph(
            image=image,
            apply_crop=self.apply_crop,
            apply_clahe=self.apply_clahe,
            top_margin=self.top_margin,
            bottom_margin=self.bottom_margin,
            left_margin=self.left_margin,
            right_margin=self.right_margin,
            clip_limit=self.clip_limit,
            tile_grid_size=self.tile_grid_size,
            target_size=self.target_size,
        )
        return Image.fromarray(processed)
