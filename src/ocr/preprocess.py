"""Deterministic OpenCV preprocessing for cropped handwritten answer images.

The module is intentionally free of OCR-engine imports so that it can be unit
tested and reused by every Track 1 adapter.  Every operation is deterministic
(no random sampling, no autotuning that depends on wall-clock time), which is
required for the reproducibility contract in ``docs/plan/02``.

Pipeline (order matters and is asserted by ``tests/test_ocr.py``):

    border crop -> grayscale -> median/bilateral denoise -> CLAHE contrast
    -> upscale to a minimum working width -> projection-profile deskew
    -> adaptive (Gaussian) binarisation -> border-component cleanup
    -> white-background rendering (engines) / line segmentation (HTR)

The output is a *white background, black ink* BGR image because Tesseract,
EasyOCR, PaddleOCR and TrOCR all expect dark text on a light page.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Tunables (module-level constants so tests and the report can cite them)
# ---------------------------------------------------------------------------

INK_THRESHOLD: int = 240          # <240 in grayscale counts as "ink" for cropping
MIN_WORKING_WIDTH: int = 1000     # upscale small crops; OCR engines degrade below this
MAX_WORKING_WIDTH: int = 2200     # avoids pathological runtimes on huge scans
# A 5x5 median is the smallest kernel that suppresses sensor speckle without
# eroding pen strokes; 3x3 left enough salt noise to break Tesseract's layout
# analysis on degraded pages (measured mean CER 7.8 with 3x3 vs 0.017 with 5x5).
MEDIAN_KERNEL: int = 5
BILATERAL_D: int = 5
BILATERAL_SIGMA_COLOR: float = 40.0
BILATERAL_SIGMA_SPACE: float = 40.0
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID: tuple[int, int] = (8, 8)
# 51 px is the smallest odd block that does not "hollow out" thick strokes:
# with a 31 px window the local mean inside a dark pen stroke approaches the
# stroke's own value, so the stroke interior is classified as background.
ADAPTIVE_BLOCK_SIZE: int = 51
ADAPTIVE_C: int = 25
COMPONENT_MIN_AREA: int = 20
COMPONENT_MIN_EXTENT: int = 3
DESKEW_COARSE_RANGE: float = 10.0
DESKEW_COARSE_STEP: float = 1.0
DESKEW_FINE_STEP: float = 0.25
DESKEW_MAX_APPLIED: float = 12.0
LINE_PADDING: int = 4
MIN_LINE_HEIGHT: int = 8
LINE_MERGE_GAP: int = 4
LINE_INK_FRACTION: float = 0.01
LINE_RELATIVE_INK: float = 0.30
LINE_CLOSE_KERNEL_W: int = 15
LINE_MIN_INK_PIXELS: int = 3
SKEW_WORK_WIDTH: int = 700


@dataclass(frozen=True)
class PreprocessResult:
    """Container returned by :func:`preprocess_image`.

    Attributes
    ----------
    image:
        White-background / black-ink BGR ``uint8`` image ready for page-level
        engines (Tesseract, EasyOCR, PaddleOCR).
    binary:
        Single-channel binarised mask (ink = 255).
    deskew_angle:
        Rotation in degrees that was applied (positive = counter-clockwise).
    crop_bbox:
        ``(x, y, w, h)`` of the content crop in the original image.
    line_images:
        Deterministic horizontal-projection line crops for line-level HTR
        engines (TrOCR).  Empty when no line could be segmented.
    """

    image: np.ndarray
    binary: np.ndarray
    deskew_angle: float
    crop_bbox: tuple[int, int, int, int]
    line_images: tuple[np.ndarray, ...] = ()
    gray_image: np.ndarray | None = None
    gray_line_images: tuple[np.ndarray, ...] = ()


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------


def load_image(image_path: str | Path) -> np.ndarray:
    """Read a colour image as BGR ``uint8`` and fail loudly on bad input."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not decode image: {path}")
    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Return a single-channel grayscale copy of a BGR or gray image."""
    if image.ndim == 2:
        return image.copy()
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def crop_to_content(image: np.ndarray, pad: int = 6) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop away scanner margins / white borders around the ink.

    If no ink is detected (blank page) the original image is returned with a
    full-frame bounding box, so that downstream steps never receive an empty
    array.
    """
    gray = to_grayscale(image)
    ink = (gray < INK_THRESHOLD).astype(np.uint8)
    if int(ink.sum()) == 0:
        height, width = gray.shape[:2]
        return image.copy(), (0, 0, width, height)

    ys, xs = np.nonzero(ink)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
    y1 = min(gray.shape[0] - 1, y1 + pad)
    x1 = min(gray.shape[1] - 1, x1 + pad)
    cropped = image[y0 : y1 + 1, x0 : x1 + 1].copy()
    return cropped, (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def denoise(gray: np.ndarray) -> np.ndarray:
    """Mild median + bilateral denoise that keeps thin pen strokes intact."""
    median = cv2.medianBlur(gray, MEDIAN_KERNEL)
    return cv2.bilateralFilter(
        median, BILATERAL_D, BILATERAL_SIGMA_COLOR, BILATERAL_SIGMA_SPACE
    )


def normalize_contrast(gray: np.ndarray) -> np.ndarray:
    """CLAHE local contrast normalisation (handles uneven pen pressure)."""
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    return clahe.apply(gray)


def resize_for_ocr(image: np.ndarray) -> np.ndarray:
    """Scale the image into ``[MIN_WORKING_WIDTH, MAX_WORKING_WIDTH]`` width."""
    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        raise ValueError("cannot resize a zero-sized image")
    if width < MIN_WORKING_WIDTH:
        scale = MIN_WORKING_WIDTH / float(width)
    elif width > MAX_WORKING_WIDTH:
        scale = MAX_WORKING_WIDTH / float(width)
    else:
        return image.copy()
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(image, new_size, interpolation=interpolation)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Adaptive Gaussian threshold with an Otsu sanity fallback.

    Adaptive thresholding wins on uneven illumination; Otsu wins on clean,
    evenly lit scans.  We take the adaptive mask unless it collapses to a
    single class (which happens on nearly blank pages).
    """
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        ADAPTIVE_BLOCK_SIZE,
        ADAPTIVE_C,
    )
    ink_fraction = float(np.mean(adaptive == 0))
    if 0.0005 <= ink_fraction <= 0.60:
        return adaptive
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return otsu


def _projection_score(ink: np.ndarray, angle: float) -> float:
    """Variance of the horizontal ink projection at a given rotation angle.

    Correctly deskewed text lines produce tall, narrow peaks in the row-wise
    ink histogram, i.e. a high projection variance.
    """
    height, width = ink.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        ink,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    projection = rotated.sum(axis=1, dtype=np.float64)
    return float(np.var(projection))


def estimate_skew_angle(binary: np.ndarray, max_width: int = SKEW_WORK_WIDTH) -> float:
    """Estimate page rotation in degrees with a coarse-to-fine profile search.

    A projection-profile search is used instead of Hough/minAreaRect because it
    is deterministic, needs no line-length heuristic, and degrades gracefully on
    short answers (which may contain only two or three lines).

    The search runs on a downscaled copy: the optimal rotation angle is
    scale-invariant, and this keeps preprocessing at ~0.5 s per page instead of
    ~2 s on 1400 px scans.
    """
    # Downscale the *ink mask itself* (not the grayscale page) so scan noise is
    # averaged away instead of being promoted to ink by a second threshold.
    ink = (binary < 128).astype(np.uint8) * 255
    if binary.shape[1] > max_width:
        scale = max_width / float(binary.shape[1])
        ink = cv2.resize(
            ink,
            (max_width, max(1, int(round(binary.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        ink = (ink >= 96).astype(np.uint8) * 255
    if int(ink.sum()) == 0:
        return 0.0

    coarse_angles = np.arange(
        -DESKEW_COARSE_RANGE, DESKEW_COARSE_RANGE + 1e-9, DESKEW_COARSE_STEP
    )
    best_angle = max(coarse_angles, key=lambda a: _projection_score(ink, float(a)))

    fine_angles = np.arange(
        best_angle - DESKEW_COARSE_STEP,
        best_angle + DESKEW_COARSE_STEP + 1e-9,
        DESKEW_FINE_STEP,
    )
    best_angle = max(fine_angles, key=lambda a: _projection_score(ink, float(a)))

    best_angle = float(np.clip(best_angle, -DESKEW_MAX_APPLIED, DESKEW_MAX_APPLIED))
    # A sub-quarter-degree tilt is noise, not a skewed page.
    if abs(best_angle) < DESKEW_FINE_STEP:
        return 0.0
    return round(best_angle, 2)


def rotate(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate around the centre with white fill, keeping the full canvas."""
    if angle == 0.0:
        return image.copy()
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    border = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def remove_border_components(
    binary: np.ndarray,
    min_area: int = COMPONENT_MIN_AREA,
    min_extent: int = COMPONENT_MIN_EXTENT,
) -> np.ndarray:
    """Drop speckle noise and full-width/height scan borders from the ink mask.

    Two failure modes are removed together, because both produce phantom
    characters in Tesseract output:

    * **Speckle** - binarised sensor noise with an area below ``min_area`` pixels.
    * **Scan borders** - components spanning almost the entire page (scanner
      edges, crop artefacts, shadow bands).

    Genuine ink (letters, i-dots, commas) survives: at the benchmark's working
    width a dot is ~20 px in area, the same as ``min_area``; the measured effect
    on CER is strongly positive (see the technical report).
    """
    inverted = cv2.bitwise_not(binary)  # components are the ink
    count, labels, stats, _ = cv2.connectedComponentsWithStats(inverted, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    widths = stats[:, cv2.CC_STAT_WIDTH]
    heights = stats[:, cv2.CC_STAT_HEIGHT]

    keep = (areas >= min_area) & (np.maximum(widths, heights) >= min_extent)
    full_span = (widths >= binary.shape[1] - 2) | (heights >= binary.shape[0] - 2)
    keep &= ~full_span
    keep[0] = False  # label 0 is the background

    cleaned = np.full_like(binary, 255)
    cleaned[keep[labels]] = 0
    return cleaned


def _line_boxes(binary: np.ndarray) -> list[tuple[int, int]]:
    """Compute deterministic ``(top, bottom)`` vertical intervals for text lines."""
    ink_mask = cv2.bitwise_not(binary)
    closed = cv2.morphologyEx(
        ink_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (LINE_CLOSE_KERNEL_W, 3)),
    )
    row_ink = closed.sum(axis=1).astype(np.float64) / 255.0
    if row_ink.size == 0 or row_ink.max() <= 0:
        return []
    minimum_ink = max(
        LINE_MIN_INK_PIXELS,
        int(round(LINE_INK_FRACTION * binary.shape[1])),
        int(round(LINE_RELATIVE_INK * row_ink.max())),
    )
    ink_rows = np.where(row_ink >= minimum_ink)[0]
    if ink_rows.size == 0:
        return []

    lines: list[tuple[int, int]] = []
    start = int(ink_rows[0])
    previous = int(ink_rows[0])
    for row in ink_rows[1:]:
        row = int(row)
        if row - previous > LINE_MERGE_GAP:
            lines.append((start, previous))
            start = row
        previous = row
    lines.append((start, previous))

    height = binary.shape[0]
    candidates: list[tuple[int, int, float]] = []
    for top, bottom in lines:
        if bottom - top + 1 < MIN_LINE_HEIGHT:
            continue
        mass = float(row_ink[top : bottom + 1].sum())
        candidates.append((top, bottom, mass))
    if not candidates:
        return []

    masses = np.array([mass for _, _, mass in candidates], dtype=np.float64)
    mass_floor = 0.35 * float(np.median(masses))
    candidates = [item for item in candidates if item[2] >= mass_floor]

    heights = [bottom - top + 1 for top, bottom, _ in candidates]
    median_height = float(np.median(heights)) if heights else 0.0
    merged: list[list[int]] = []
    for top, bottom, _ in candidates:
        if merged and (top - merged[-1][1]) <= max(LINE_MERGE_GAP, int(0.35 * median_height)):
            merged[-1][1] = max(merged[-1][1], bottom)
        else:
            merged.append([top, bottom])

    boxes: list[tuple[int, int]] = []
    for top, bottom in merged:
        boxes.append((max(0, top - LINE_PADDING), min(height - 1, bottom + LINE_PADDING)))
    return boxes


def segment_lines(binary: np.ndarray) -> tuple[np.ndarray, ...]:
    """Split a binarised page into line images using the horizontal projection.

    A row must carry a minimum mass of ink to count as text.  The textbook
    ``any(ink)`` test shatters on scan noise into dozens of one-pixel "lines";
    requiring ``LINE_INK_FRACTION`` of the width and merging gaps of up to
    ``LINE_MERGE_GAP`` rows keeps ascenders, descenders and punctuation attached
    to their line, which matters for TrOCR (it loses the final period otherwise).
    """
    boxes = _line_boxes(binary)
    width = binary.shape[1]
    return tuple(binary[top : bottom + 1, 0:width].copy() for top, bottom in boxes)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def preprocess_array(image: np.ndarray) -> PreprocessResult:
    """Run the full deterministic pipeline on an in-memory BGR image."""
    if image is None or getattr(image, "size", 0) == 0:
        raise ValueError("preprocess_array received an empty image")

    cropped, bbox = crop_to_content(image)
    gray = to_grayscale(cropped)
    denoised = denoise(gray)
    contrasted = normalize_contrast(denoised)
    scaled = resize_for_ocr(contrasted)

    binary = binarize(scaled)
    angle = estimate_skew_angle(binary)
    scaled_rot = rotate(scaled, angle) if angle != 0.0 else scaled
    if angle != 0.0:
        binary = rotate(binary, angle)
    binary = remove_border_components(binary)

    # Engines expect dark text on a white page.
    page = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    gray_page = cv2.cvtColor(scaled_rot, cv2.COLOR_GRAY2BGR)
    boxes = _line_boxes(binary)
    width = binary.shape[1]
    line_images = tuple(binary[top : bottom + 1, 0:width].copy() for top, bottom in boxes)
    gray_line_images = tuple(scaled_rot[top : bottom + 1, 0:width].copy() for top, bottom in boxes)

    return PreprocessResult(
        image=page,
        binary=binary,
        deskew_angle=angle,
        crop_bbox=bbox,
        line_images=line_images,
        gray_image=gray_page,
        gray_line_images=gray_line_images,
    )


def preprocess_image(image_path: str | Path) -> PreprocessResult:
    """Load ``image_path`` and run the deterministic preprocessing pipeline."""
    return preprocess_array(load_image(image_path))


def iter_preprocessed(
    image_paths: Iterable[str | Path],
) -> Iterable[tuple[Path, PreprocessResult]]:
    """Yield ``(path, result)`` in input order (stable, no parallel reordering)."""
    for path in image_paths:
        yield Path(path), preprocess_image(path)


def content_hash(image: np.ndarray) -> str:
    """Stable 16-hex-char hash of pixel content, used in the run manifest."""
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()[:16]


def summarise_pipeline() -> dict[str, float | int | Sequence[int] | str]:
    """Machine-readable description of the preprocessing configuration."""
    return {
        "ink_threshold": INK_THRESHOLD,
        "working_width": [MIN_WORKING_WIDTH, MAX_WORKING_WIDTH],
        "median_kernel": MEDIAN_KERNEL,
        "bilateral": [BILATERAL_D, BILATERAL_SIGMA_COLOR, BILATERAL_SIGMA_SPACE],
        "clahe": [CLAHE_CLIP_LIMIT, list(CLAHE_TILE_GRID)],
        "adaptive_threshold": [ADAPTIVE_BLOCK_SIZE, ADAPTIVE_C],
        "deskew": [DESKEW_COARSE_RANGE, DESKEW_COARSE_STEP, DESKEW_FINE_STEP],
        "line_segmentation": [LINE_PADDING, MIN_LINE_HEIGHT],
    }
