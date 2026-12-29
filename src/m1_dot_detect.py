"""Module 1: image cleanup, deskewing and raised Braille dot detection.

Public contract (see ``src/contracts.py``)::

    detect_dots(image_path: Path) -> DotDetectionResult

Design notes
------------
* **Coordinate space.** ``DotDetectionResult.dots`` holds ``(x, y)`` integer
  pixel centres expressed in the space of ``DotDetectionResult.debug_image``.
  ``avg_radius`` is the mean dot radius in the same pixels.  Photos larger
  than ``_MAX_WORK_DIM`` are downscaled before analysis, so the debug image
  (and therefore the coordinates) may be smaller than the source file but is
  always internally consistent.  Module 2 relies on this: it draws its cell
  annotations onto ``debug_image`` and estimates dot spacing from
  ``avg_radius`` (real Braille spacing is about 3.2 dot radii).
* **Polarity.** Depending on lighting a dot can be darker or brighter than
  the paper.  Uneven illumination (for example a strong left-to-right
  gradient) can also make one polarity vanish on the bright edge of a page,
  so both polarities are thresholded independently and their valid circular
  candidates are *merged* rather than one polarity being discarded.  Shape and
  signed local-contrast checks reject anti-aliasing halos, so merging does not
  fuse neighbouring dark dots.
* **Dome pairing.** A raised dot lit from one side often produces a bright
  highlight on the lit side and a dark shadow on the opposite side.  When the
  two candidates sit 0.5-1.5 dot diameters apart along the illumination axis
  they are paired: the reported centre is the midpoint and the radius spans
  the full dome instead of the narrow crescent.
* **Deskew.** The skew angle maximises the variance of the horizontal
  projection profile of the dot mask; the page is rotated once by that angle.
* **Failure handling.** A missing path raises :class:`FileNotFoundError` so a
  caller cannot silently treat a typo as a blank page.  A file that exists but
  is empty or cannot be decoded still yields an empty detection, keeping the
  desktop pipeline resilient to unreadable selections.
* **Ablation mode.** ``use_dipole_pairing=False`` replaces the adaptive
  dual-polarity + highlight/shadow merge with a single global Otsu-threshold
  blob baseline.  The default ``True`` path is the research mode; the flag lets
  the desktop UI and the IEEE benchmark compare the two without code changes.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from src.contracts import DotDetectionResult

__all__ = ["detect_dots"]

# Largest image dimension analysed; bigger photos are downscaled for speed.
_MAX_WORK_DIM = 1400
# Very small images are enlarged a little so tiny dots survive filtering.
_MIN_WORK_DIM = 320
# Dots are searched in a physically plausible radius range for the work image.
_MIN_RADIUS_PX = 1.5
_MAX_RADIUS_FRACTION = 0.12
# Shape filters for a round, filled Braille dot.
_MIN_CIRCULARITY = 0.50
_MIN_FILL_RATIO = 0.45
_MIN_ASPECT = 0.45
_MAX_ASPECT = 2.20
# Local contrast gate; scaled by the measured image noise.
_MIN_CONTRAST = 10.0
_MAX_CONTRAST_GATE = 20.0
# Skew search range and refinement step, in degrees.
_MAX_SKEW_DEG = 10.0
_SKEW_GAIN = 1.10
# Fewer dots than this cannot define reliable text rows, so skip deskewing.
_MIN_DOTS_FOR_SKEW = 6
# A dot lit from one side shows a highlight and a shadow.  They are paired
# when their centres are this many dot diameters apart ...
_PAIR_MIN_DIAMETERS = 0.5
_PAIR_MAX_DIAMETERS = 1.5
# ... and point in roughly the same direction on the page (the light axis).
_PAIR_ANGLE_TOL_DEG = 35.0
# Sparse or partial bright candidates are usually specular glints rather than
# full-dome highlights.  Only genuinely symmetric full-dome images (roughly
# one highlight per shadow, covering almost every shadow) use midpoint pairing.
_SPARSE_HIGHLIGHT_RATIO = 0.85
_PAIR_MIN_SHADOW_COVERAGE = 0.85
# A paired dome radius should stay close to the crescent radii it merges.  Cap
# runaway combinations of maximum pair distance and outlier lobe radius.
_PAIR_MAX_RADIUS_FACTOR = 2.25
# Post-detection border margin in dot radii: clipped edge candidates are
# unreliable, so discard centres closer than this to any image edge.
_BORDER_RADIUS_FACTOR = 1.0
# Adaptive threshold offsets (Gaussian C) for dark and bright polarity masks.
_ADAPTIVE_C_DARK = 11.25
_ADAPTIVE_C_BRIGHT = 10.0
# Tiny images use OpenCV's own GaussianBlur directly; larger photos use an
# equivalent fast fixed-point implementation (see _gaussian_blur_8u).
_FAST_BLUR_MIN_SIDE = 32
# OpenCV's 8-bit GaussianBlur quantizes kernel weights to 1/256 with error
# diffusion (ufixedpoint16, fixedShift = 8).
_GAUSSIAN_FIXED_SHIFT = 8


class _Candidate(NamedTuple):
    """One detected dot in work-image pixels."""

    x: float
    y: float
    radius: float
    quality: float  # circularity in [0, 1], used only for ranking polarities


# ---------------------------------------------------------------------------
# Image loading and normalisation
# ---------------------------------------------------------------------------


def _read_image(image_path: Path) -> np.ndarray | None:
    """Read an image file, returning ``None`` when it cannot be decoded.

    ``cv2.imread`` fails on non-ASCII paths on Windows, so the bytes are read
    through :mod:`pathlib` and decoded in memory instead.
    """

    try:
        raw = Path(image_path).read_bytes()
    except OSError:
        return None
    if not raw:
        return None

    buffer = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def _prepare_gray(bgr: np.ndarray) -> np.ndarray:
    """Convert to grayscale, resize to the work scale and denoise mildly."""

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    longest = max(height, width)
    if longest <= 0:
        return gray

    if longest > _MAX_WORK_DIM:
        scale = _MAX_WORK_DIM / float(longest)
    elif longest < _MIN_WORK_DIM:
        scale = min(3.0, _MIN_WORK_DIM / float(longest))
    else:
        scale = 1.0

    if scale != 1.0:
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        gray = cv2.resize(
            gray,
            (
                max(1, int(round(width * scale))),
                max(1, int(round(height * scale))),
            ),
            interpolation=interpolation,
        )

    # Edge-preserving smoothing: removes sensor noise without eroding dots.
    return cv2.bilateralFilter(gray, 5, 40, 40)


def _quantized_gaussian_kernel_8u(kernel_size: int, sigma: float) -> np.ndarray:
    """Reproduce OpenCV's bit-exact 8-bit GaussianBlur fixed-point kernel.

    OpenCV's 8U ``GaussianBlur`` does not use a floating-point kernel: it
    quantizes the symmetric Gaussian to 1/256 units with error diffusion and
    forces the weights to sum to 256.  For large sigmas most weights come out
    as 0/1/2.  Recreating that integer kernel lets us apply the same filter
    with OpenCV's SIMD float separable-convolution path, producing bit-exact
    identical pixels roughly 100x faster than the scalar fixed-point path.
    """

    half = kernel_size // 2
    exponent_scale = -0.125 / (sigma * sigma)
    values = [
        math.exp(((1 - kernel_size + 2 * index) ** 2) * exponent_scale)
        for index in range(half)
    ]
    normalization = 1.0 / (2.0 * sum(values) + 1.0)

    scale = float(1 << _GAUSSIAN_FIXED_SHIFT)
    weights = np.zeros(kernel_size, dtype=np.uint16)
    error = 0.0
    outer_sum = 0
    for index, value in enumerate(values):
        adjusted = value * normalization * scale + error
        quantized = int(math.floor(adjusted + 0.5))
        error = adjusted - quantized
        weights[index] = quantized
        weights[kernel_size - 1 - index] = quantized
        outer_sum += quantized
    weights[half] = int(scale) - 2 * outer_sum
    return weights


def _gaussian_blur_8u(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Bit-exact fast equivalent of ``cv2.GaussianBlur(gray, (0, 0), sigma)``.

    For an 8-bit image OpenCV chooses a ``6*sigma + 1`` kernel and applies its
    fixed-point kernel with a horizontal and vertical pass, rounding the
    Q16 result back to uint8.  Using that quantized kernel as a float32
    separable filter keeps every intermediate value an exact integer below
    2^24, then applies the same ``(sum + 32768) >> 16`` rounding.  The result
    matches ``cv2.GaussianBlur`` bit-for-bit while avoiding its very slow
    scalar loop for long kernels.
    """

    height, width = gray.shape[:2]
    if (
        gray.dtype != np.uint8
        or min(height, width) < _FAST_BLUR_MIN_SIDE
        or height == 1
        or width == 1
    ):
        return cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)

    kernel_size = int(round(sigma * 6.0 + 1.0)) | 1
    weights = _quantized_gaussian_kernel_8u(kernel_size, sigma).astype(np.float32)
    row_kernel = weights.reshape(1, kernel_size)
    column_kernel = weights.reshape(kernel_size, 1)
    identity_kernel = np.ones((1, 1), dtype=np.float32)

    horizontal = cv2.sepFilter2D(
        gray,
        cv2.CV_32F,
        row_kernel,
        identity_kernel,
        borderType=cv2.BORDER_REFLECT_101,
    )
    vertical = cv2.sepFilter2D(
        horizontal,
        cv2.CV_32F,
        identity_kernel,
        column_kernel,
        borderType=cv2.BORDER_REFLECT_101,
    )
    raw = np.rint(vertical).astype(np.uint32)
    rounded = (raw + (1 << (_GAUSSIAN_FIXED_SHIFT * 2 - 1))) >> (
        _GAUSSIAN_FIXED_SHIFT * 2
    )
    return np.minimum(rounded, 255).astype(np.uint8)


def _flatten_illumination(gray: np.ndarray) -> np.ndarray:
    """Remove uneven lighting by dividing out a heavily blurred background."""

    height, width = gray.shape[:2]
    sigma = max(5.0, min(height, width) / 6.0)
    background = _gaussian_blur_8u(gray, sigma)
    background = np.maximum(background, 1)
    flat = cv2.divide(gray, background, scale=128.0)

    # Restore local contrast after the division; this helps faint photographs.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(flat)


def _noise_sigma(flat: np.ndarray) -> float:
    """Robust estimate of the pixel noise level (0-255 grey levels)."""

    laplacian = cv2.Laplacian(flat, cv2.CV_32F)
    # Median absolute deviation of a Laplacian (kernel 0/1/-4) of white noise.
    return float(np.median(np.abs(laplacian)) / 3.016)


def _contrast_gate(flat: np.ndarray) -> float:
    """Minimum inner-vs-surround difference for a pixel blob to be a dot."""

    return min(_MAX_CONTRAST_GATE, max(_MIN_CONTRAST, 4.0 * _noise_sigma(flat)))


# ---------------------------------------------------------------------------
# Polarity masks
# ---------------------------------------------------------------------------


def _adaptive_block_size(shape: tuple[int, ...]) -> int:
    """Odd, image-scaled window large enough to span a dot but not a word."""

    short_side = max(9, min(shape[:2]))
    block = max(31, min(121, short_side // 8))
    return block if block % 2 == 1 else block + 1


def _polarity_masks(flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(dark_dots_mask, bright_dots_mask)``.

    OpenCV's ``adaptiveThreshold`` uses ``mean - C`` for both ``THRESH_BINARY``
    and ``THRESH_BINARY_INV``.  Dark blobs therefore need ``BINARY_INV`` with
    a positive ``C``, while bright blobs need ``BINARY`` and a negative ``C``.
    """

    block = _adaptive_block_size(flat.shape)
    dark = cv2.adaptiveThreshold(
        flat,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        _ADAPTIVE_C_DARK,
    )
    bright = cv2.adaptiveThreshold(
        flat,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block,
        -_ADAPTIVE_C_BRIGHT,
    )
    kernel = np.ones((2, 2), dtype=np.uint8)
    return (
        cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel),
        cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel),
    )


# ---------------------------------------------------------------------------
# Candidate extraction
# ---------------------------------------------------------------------------


def _local_contrast(
    flat: np.ndarray, x: float, y: float, radius: float
) -> float:
    """Signed intensity difference between a dot centre and the paper.

    Positive values mean the centre is brighter than its surround, negative
    values mean it is darker.
    """

    height, width = flat.shape[:2]
    reach = int(max(3, round(radius * 2.2)))
    x0 = max(0, int(round(x)) - reach)
    x1 = min(width, int(round(x)) + reach + 1)
    y0 = max(0, int(round(y)) - reach)
    y1 = min(height, int(round(y)) + reach + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return 0.0

    window = flat[y0:y1, x0:x1]
    ys, xs = np.mgrid[y0:y1, x0:x1]
    distance = np.hypot(xs - x, ys - y)

    inner = distance <= max(1.0, radius * 0.8)
    ring = (distance >= radius * 1.2) & (distance <= radius * 1.9)
    if not inner.any() or not ring.any():
        return 0.0

    return float(window[inner].mean() - window[ring].mean())


def _has_expected_polarity(difference: float, gate: float, dark: bool) -> bool:
    """Check a blob's intensity sign against the mask polarity it came from.

    Anti-aliasing creates a bright halo around a dark dot; the halo's outer
    boundary survives the bright mask, but its centroid still sits on the dark
    dot, so its contrast is negative and it is correctly rejected.
    """

    return difference <= -gate if dark else difference >= gate


def _contour_candidates(
    mask: np.ndarray, flat: np.ndarray, gate: float, dark: bool
) -> list[_Candidate]:
    """Turn one polarity mask into round-blob candidates."""

    height, width = mask.shape[:2]
    max_radius = max(_MIN_RADIUS_PX + 1.0, _MAX_RADIUS_FRACTION * min(height, width))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[_Candidate] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < 6.0:
            continue

        (enclosing_x, enclosing_y), enclosing = cv2.minEnclosingCircle(contour)
        if not (_MIN_RADIUS_PX <= enclosing <= max_radius):
            continue

        box_x, box_y, box_w, box_h = cv2.boundingRect(contour)
        if box_w <= 0 or box_h <= 0:
            continue
        aspect = box_w / float(box_h)
        if aspect < _MIN_ASPECT or aspect > _MAX_ASPECT:
            continue

        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0.0:
            continue
        circularity = 4.0 * math.pi * area / (perimeter * perimeter)
        if circularity < _MIN_CIRCULARITY:
            continue

        # A filled circle covers ~pi*r^2; merged or ring-like blobs do not.
        fill_ratio = area / (math.pi * enclosing * enclosing)
        if fill_ratio < _MIN_FILL_RATIO:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] > 0.0:
            centre_x = moments["m10"] / moments["m00"]
            centre_y = moments["m01"] / moments["m00"]
        else:
            centre_x, centre_y = enclosing_x, enclosing_y

        area_radius = float(np.sqrt(area / math.pi))
        radius = max(_MIN_RADIUS_PX, 0.5 * (enclosing + area_radius))

        difference = _local_contrast(flat, centre_x, centre_y, radius)
        if not _has_expected_polarity(difference, gate, dark):
            continue

        candidates.append(
            _Candidate(float(centre_x), float(centre_y), radius, min(circularity, 1.0))
        )

    return candidates


def _filter_by_consensus(candidates: list[_Candidate]) -> list[_Candidate]:
    """Keep the dominant dot-size cluster, discarding specks and blobs."""

    if len(candidates) < 3:
        return candidates

    radii = np.asarray([candidate.radius for candidate in candidates], dtype=np.float64)
    median_radius = float(np.median(radii))
    if median_radius <= 0.0:
        return candidates

    kept = [
        candidate
        for candidate in candidates
        if 0.55 * median_radius <= candidate.radius <= 1.90 * median_radius
    ]
    if len(kept) < 2:
        return kept

    refined_median = float(np.median([candidate.radius for candidate in kept]))
    return [
        candidate
        for candidate in kept
        if 0.70 * refined_median <= candidate.radius <= 1.45 * refined_median
    ]


def _deduplicate(candidates: list[_Candidate]) -> list[_Candidate]:
    """Greedily merge detections that describe the same physical dot.

    Candidates are visited by descending radius (stable order preserves the
    original tie-breaking).  A spatial hash grid with cell size
    ``1.5 * max_radius`` guarantees every possible duplicate lies in the
    candidate's own or one adjacent cell, making the merge O(n) instead of
    O(n^2) with identical results.
    """

    ordered = sorted(candidates, key=lambda item: -item.radius)
    if len(ordered) <= 1:
        return ordered

    max_radius = float(ordered[0].radius)
    cell_size = 1.5 * max_radius if max_radius > 0.0 else 1.0
    unique: list[_Candidate] = []
    grid: dict[tuple[int, int], list[_Candidate]] = {}

    for candidate in ordered:
        cell_x = math.floor(candidate.x / cell_size)
        cell_y = math.floor(candidate.y / cell_size)
        is_duplicate = False
        for neighbour_x in (cell_x - 1, cell_x, cell_x + 1):
            if is_duplicate:
                break
            for neighbour_y in (cell_y - 1, cell_y, cell_y + 1):
                bucket = grid.get((neighbour_x, neighbour_y))
                if not bucket:
                    continue
                for other in bucket:
                    if (
                        (candidate.x - other.x) ** 2
                        + (candidate.y - other.y) ** 2
                        <= (0.75 * (candidate.radius + other.radius)) ** 2
                    ):
                        is_duplicate = True
                        break
                if is_duplicate:
                    break
        if not is_duplicate:
            unique.append(candidate)
            grid.setdefault((cell_x, cell_y), []).append(candidate)
    return unique


def _hough_candidates(flat: np.ndarray, gate: float) -> list[_Candidate]:
    """Fallback circle search for dots that the masks merged together."""

    height, width = flat.shape[:2]
    short_side = max(3.0, float(min(height, width)))
    min_radius = int(round(_MIN_RADIUS_PX))
    max_radius = max(
        min_radius + 1, int(round(_MAX_RADIUS_FRACTION * short_side * 0.5))
    )

    circles = cv2.HoughCircles(
        cv2.GaussianBlur(flat, (3, 3), 0),
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(6.0, short_side * 0.01),
        param1=100,
        param2=24,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        return []

    candidates: list[_Candidate] = []
    for raw_x, raw_y, raw_radius in np.round(circles[0], 2):
        x, y, radius = float(raw_x), float(raw_y), float(raw_radius)
        if radius < _MIN_RADIUS_PX:
            continue
        if abs(_local_contrast(flat, x, y, radius)) < gate:
            continue
        candidates.append(_Candidate(x, y, radius, 0.75))
    return candidates


def _build_spatial_grid(
    candidates: list[_Candidate], cell_size: float
) -> dict[tuple[int, int], list[int]]:
    """Index candidate positions by floor-divided grid cell."""

    grid: dict[tuple[int, int], list[int]] = {}
    for index, candidate in enumerate(candidates):
        key = (
            math.floor(candidate.x / cell_size),
            math.floor(candidate.y / cell_size),
        )
        grid.setdefault(key, []).append(index)
    return grid


def _pair_highlights_and_shadows(
    highlights: list[_Candidate], shadows: list[_Candidate]
) -> list[_Candidate]:
    """Merge highlight/shadow twins of the same raised dot.

    A dot illuminated from one side yields a bright candidate on the lit side
    and a dark candidate on the opposite side.  The physical dot centre is the
    midpoint of the two, and its radius is the half-span of the pair rather
    than the width of either crescent.

    Pairs are only formed when their separation is between
    ``_PAIR_MIN_DIAMETERS`` and ``_PAIR_MAX_DIAMETERS`` dot diameters and,
    when several pairs exist, when the highlight-to-shadow direction agrees
    with the page's dominant illumination axis.  Anything unpaired is kept
    unchanged so ordinary single-polarity dots still work.

    When highlights are only sparse or partial (below
    ``_SPARSE_HIGHLIGHT_RATIO`` highlights per shadow, or when fewer than
    ``_PAIR_MIN_SHADOW_COVERAGE`` of shadows have a matched highlight), they
    are treated as specular glints on side-lit photos: keep the shadow centres
    unchanged and suppress highlights near a shadow instead of shifting
    centres to pair midpoints and inflating the radius.
    """

    combined = list(highlights) + list(shadows)
    if not highlights or not shadows:
        return combined

    radii = [candidate.radius for candidate in highlights]
    radii.extend(candidate.radius for candidate in shadows)
    reference_radius = float(np.median(radii))
    if reference_radius <= 0.0:
        return combined
    reference_diameter = 2.0 * reference_radius

    minimum = _PAIR_MIN_DIAMETERS * reference_diameter
    maximum = _PAIR_MAX_DIAMETERS * reference_diameter

    # With cell size == maximum, any shadow within ``maximum`` of a highlight
    # lies in the highlight's own or one immediately adjacent grid cell.
    shadow_grid = _build_spatial_grid(shadows, maximum)

    def keep_dark_centres() -> list[_Candidate]:
        kept = list(shadows)
        for highlight in highlights:
            cell_x = math.floor(highlight.x / maximum)
            cell_y = math.floor(highlight.y / maximum)
            nearest_distance = math.inf
            for neighbour_x in (cell_x - 1, cell_x, cell_x + 1):
                for neighbour_y in (cell_y - 1, cell_y, cell_y + 1):
                    for shadow_index in shadow_grid.get(
                        (neighbour_x, neighbour_y), ()
                    ):
                        shadow = shadows[shadow_index]
                        distance = math.hypot(
                            highlight.x - shadow.x, highlight.y - shadow.y
                        )
                        if distance < nearest_distance:
                            nearest_distance = distance
            if nearest_distance > maximum:
                kept.append(highlight)
        return kept

    if len(highlights) / len(shadows) < _SPARSE_HIGHLIGHT_RATIO:
        return keep_dark_centres()

    raw_pairs: list[tuple[float, int, int]] = []
    for highlight_index, highlight in enumerate(highlights):
        cell_x = math.floor(highlight.x / maximum)
        cell_y = math.floor(highlight.y / maximum)
        for neighbour_x in (cell_x - 1, cell_x, cell_x + 1):
            for neighbour_y in (cell_y - 1, cell_y, cell_y + 1):
                for shadow_index in shadow_grid.get((neighbour_x, neighbour_y), ()):
                    shadow = shadows[shadow_index]
                    distance = math.hypot(
                        highlight.x - shadow.x, highlight.y - shadow.y
                    )
                    if minimum <= distance <= maximum:
                        raw_pairs.append((distance, highlight_index, shadow_index))

    if not raw_pairs:
        return keep_dark_centres()

    # Estimate the illumination axis from the plausible pairs.  Angles are
    # doubled before averaging so that opposite directions wrap correctly.
    axis: float | None = None
    if len(raw_pairs) >= 2:
        doubled = [
            2.0
            * math.atan2(
                shadows[shadow_index].y - highlights[highlight_index].y,
                shadows[shadow_index].x - highlights[highlight_index].x,
            )
            for _, highlight_index, shadow_index in raw_pairs
        ]
        axis = 0.5 * math.atan2(
            float(np.mean(np.sin(doubled))),
            float(np.mean(np.cos(doubled))),
        )

    tolerance = math.radians(_PAIR_ANGLE_TOL_DEG)
    matched_pairs: list[tuple[float, int, int]] = []
    used_highlights: set[int] = set()
    used_shadows: set[int] = set()

    for distance, highlight_index, shadow_index in sorted(raw_pairs):
        if highlight_index in used_highlights or shadow_index in used_shadows:
            continue

        highlight = highlights[highlight_index]
        shadow = shadows[shadow_index]
        if axis is not None:
            angle = math.atan2(shadow.y - highlight.y, shadow.x - highlight.x)
            # Compare directions modulo half a turn (a line, not a vector).
            delta = (angle - axis + math.pi / 2.0) % math.pi - math.pi / 2.0
            if abs(delta) > tolerance:
                continue

        used_highlights.add(highlight_index)
        used_shadows.add(shadow_index)
        matched_pairs.append((distance, highlight_index, shadow_index))

    if len(matched_pairs) / len(shadows) < _PAIR_MIN_SHADOW_COVERAGE:
        return keep_dark_centres()

    maximum_radius = _PAIR_MAX_RADIUS_FACTOR * reference_radius
    paired: list[_Candidate] = []
    for distance, highlight_index, shadow_index in matched_pairs:
        highlight = highlights[highlight_index]
        shadow = shadows[shadow_index]
        paired.append(
            _Candidate(
                0.5 * (highlight.x + shadow.x),
                0.5 * (highlight.y + shadow.y),
                min(
                    0.5 * distance + max(highlight.radius, shadow.radius),
                    maximum_radius,
                ),
                max(highlight.quality, shadow.quality),
            )
        )

    paired.extend(
        candidate
        for index, candidate in enumerate(highlights)
        if index not in used_highlights
    )
    paired.extend(
        candidate
        for index, candidate in enumerate(shadows)
        if index not in used_shadows
    )
    return paired


def _candidate_mask(shape: tuple[int, ...], candidates: list[_Candidate]) -> np.ndarray:
    """Rasterise candidate dots into a clean mask for deskew estimation."""

    mask = np.zeros(shape[:2], dtype=np.uint8)
    for candidate in candidates:
        cv2.circle(
            mask,
            (int(round(candidate.x)), int(round(candidate.y))),
            max(1, int(round(candidate.radius))),
            255,
            -1,
        )
    return mask


def _otsu_polarity_masks(flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(dark_dots_mask, bright_dots_mask)`` from one global threshold.

    This is the deliberately simple single-threshold baseline used when the
    dipole-pairing research mode is disabled.  Otsu's method splits the page
    into a foreground class and a background class; each class is tested as a
    possible dot polarity without any per-region normalisation.
    """

    _, bright = cv2.threshold(
        flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    dark = cv2.bitwise_not(bright)
    kernel = np.ones((2, 2), dtype=np.uint8)
    return (
        cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel),
        cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel),
    )


def _mask_candidates(
    mask: np.ndarray, flat: np.ndarray, gate: float, dark: bool
) -> list[_Candidate]:
    """Extract, consensus-filter and re-centre candidates from one mask."""

    candidates = _contour_candidates(mask, flat, gate, dark)
    candidates = _filter_by_consensus(candidates)
    return [_refine_centre(candidate, mask) for candidate in candidates]


def _baseline_candidates(
    flat: np.ndarray, gate: float
) -> tuple[list[_Candidate], np.ndarray]:
    """Single-threshold blob baseline (no highlight/shadow dipole pairing).

    Both Otsu classes are examined because the page may be dark-on-light or
    light-on-dark.  The polarity that yields more round, consensus-sized blobs
    wins; ties keep the dark class (the common printed/embossed photograph).
    """

    masks = _otsu_polarity_masks(flat)
    per_polarity: list[list[_Candidate]] = []

    for dark, mask in zip((True, False), masks):
        per_polarity.append(_mask_candidates(mask, flat, gate, dark))

    dark_candidates, bright_candidates = per_polarity
    if len(bright_candidates) > len(dark_candidates):
        chosen = bright_candidates
    else:
        chosen = dark_candidates

    if not chosen:
        fallback = _hough_candidates(flat, gate)
        if fallback:
            chosen = fallback

    chosen = _deduplicate(chosen)
    chosen = _filter_border_candidates(chosen, flat.shape)
    return chosen, _candidate_mask(flat.shape, chosen)


def _filter_border_candidates(
    candidates: list[_Candidate], shape: tuple[int, ...]
) -> list[_Candidate]:
    """Discard candidates whose centre lies within one radius of an edge."""

    height, width = shape[:2]
    kept: list[_Candidate] = []
    for candidate in candidates:
        margin = _BORDER_RADIUS_FACTOR * candidate.radius
        if (
            candidate.x < margin
            or candidate.y < margin
            or candidate.x > width - 1 - margin
            or candidate.y > height - 1 - margin
        ):
            continue
        kept.append(candidate)
    return kept


def _select_polarity(
    flat: np.ndarray, use_dipole_pairing: bool = True
) -> tuple[list[_Candidate], np.ndarray]:
    """Detect dots and optionally merge highlight/shadow dipole twins.

    With ``use_dipole_pairing=True`` (the default research mode) both
    polarities are thresholded adaptively and their valid circular candidates
    are *merged*: a strong lighting gradient can hide dark dots on one edge
    while another dot only appears as a highlight, and a raised dome can show
    up as a bright highlight plus a dark shadow.  Twins are paired into one
    full-dome detection.

    With ``use_dipole_pairing=False`` a simpler single global Otsu threshold is
    applied to each class and no pairing is attempted.  The flag exists so the
    desktop UI and the IEEE ablation study can compare the two cleanly.
    """

    gate = _contrast_gate(flat)

    if not use_dipole_pairing:
        return _baseline_candidates(flat, gate)

    masks = _polarity_masks(flat)
    per_polarity: list[list[_Candidate]] = []

    for dark, mask in zip((True, False), masks):
        per_polarity.append(_mask_candidates(mask, flat, gate, dark))

    # ``_polarity_masks`` returns dark first, then bright.
    dark_candidates, bright_candidates = per_polarity

    if not bright_candidates and not dark_candidates:
        fallback = _hough_candidates(flat, gate)
        if fallback:
            fallback = _filter_border_candidates(fallback, flat.shape)
            return fallback, _candidate_mask(flat.shape, fallback)

    merged = _pair_highlights_and_shadows(bright_candidates, dark_candidates)
    merged = _deduplicate(merged)
    merged = _filter_border_candidates(merged, flat.shape)
    return merged, _candidate_mask(flat.shape, merged)


def _refine_centre(candidate: _Candidate, mask: np.ndarray) -> _Candidate:
    """Re-centre on the blob's pixel centroid inside the mask."""

    height, width = mask.shape[:2]
    reach = int(max(2, round(candidate.radius * 1.6)))
    x0 = max(0, int(round(candidate.x)) - reach)
    x1 = min(width, int(round(candidate.x)) + reach + 1)
    y0 = max(0, int(round(candidate.y)) - reach)
    y1 = min(height, int(round(candidate.y)) + reach + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return candidate

    window = mask[y0:y1, x0:x1]
    total = float(window.sum())
    if total <= 0.0:
        return candidate

    ys, xs = np.mgrid[y0:y1, x0:x1]
    centre_x = float((xs * window).sum() / total)
    centre_y = float((ys * window).sum() / total)
    return candidate._replace(x=centre_x, y=centre_y)


# ---------------------------------------------------------------------------
# Deskewing
# ---------------------------------------------------------------------------


def _projection_score(binary: np.ndarray, angle: float) -> float:
    """Variance of the horizontal projection profile after rotating ``angle``."""

    height, width = binary.shape[:2]
    centre = ((width - 1) / 2.0, (height - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
    rotated = cv2.warpAffine(
        binary,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    profile = rotated.sum(axis=1, dtype=np.float64)
    total = profile.sum()
    if total <= 0:
        return 0.0
    profile /= total
    return float(profile.var())


def _estimate_skew(mask: np.ndarray) -> float:
    """Estimate the page skew in degrees from the dot mask."""

    height, width = mask.shape[:2]
    longest = max(height, width)
    if longest > 480:
        scale = 480.0 / float(longest)
        small = cv2.resize(
            mask,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        small = mask

    if cv2.countNonZero(small) < 3:
        return 0.0

    baseline = _projection_score(small, 0.0)
    if baseline <= 0.0:
        return 0.0

    best_angle = 0.0
    best_score = baseline
    for angle in np.arange(-_MAX_SKEW_DEG, _MAX_SKEW_DEG + 0.001, 1.0):
        if abs(angle) < 1e-9:
            continue
        score = _projection_score(small, float(angle))
        if score > best_score:
            best_angle = float(angle)
            best_score = score

    for angle in np.arange(best_angle - 1.0, best_angle + 1.001, 0.25):
        if abs(angle) > _MAX_SKEW_DEG or abs(angle) < 1e-9:
            continue
        score = _projection_score(small, float(angle))
        if score > best_score:
            best_angle = float(angle)
            best_score = score

    if abs(best_angle) < 0.75:
        return 0.0
    if best_score < _SKEW_GAIN * baseline:
        return 0.0
    return best_angle


def _rotate_image(gray: np.ndarray, angle: float) -> np.ndarray:
    """Rotate the page about its centre by ``angle`` degrees."""

    if abs(angle) < 1e-6:
        return gray
    height, width = gray.shape[:2]
    centre = ((width - 1) / 2.0, (height - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
    return cv2.warpAffine(
        gray,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


# ---------------------------------------------------------------------------
# Debug rendering
# ---------------------------------------------------------------------------


def _render_debug(gray: np.ndarray, candidates: list[_Candidate]) -> np.ndarray:
    """Draw one crisp circle per detected dot on the processed page."""

    debug = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for candidate in candidates:
        centre = (int(round(candidate.x)), int(round(candidate.y)))
        cv2.circle(
            debug,
            centre,
            max(2, int(round(candidate.radius)) + 2),
            (0, 220, 0),
            1,
        )
    return debug


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def detect_dots(
    image_path: Path, use_dipole_pairing: bool = True
) -> DotDetectionResult:
    """Detect raised Braille dots from an image file.

    Args:
        image_path: Path to a photo or scan of an embossed Braille page.
        use_dipole_pairing: When ``True`` (default) highlights and shadows of
            the same embossed dot are paired into one full-dome detection and
            both polarities are merged.  When ``False`` a simple single global
            Otsu threshold blob baseline is used instead (ablation mode).

    Returns:
        A :class:`~src.contracts.DotDetectionResult` whose ``dots`` are
        ``(x, y)`` integer centres, ``avg_radius`` is the mean dot radius in
        pixels, and ``debug_image`` is a BGR image with the detections drawn on
        it.  Both coordinates and radius refer to ``debug_image``.

    Unreadable input that exists but cannot be decoded yields an empty result
    rather than raising, keeping the desktop pipeline resilient to bad file
    selections.  A path that does not exist raises :class:`FileNotFoundError`
    so a mistyped filename is reported instead of silently treated as a blank
    page.
    """

    source = Path(image_path)
    if not source.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = _read_image(source)
    if image is None or image.size == 0:
        return DotDetectionResult(
            dots=[],
            avg_radius=0.0,
            debug_image=np.zeros((1, 1, 3), dtype=np.uint8),
        )

    gray = _prepare_gray(image)
    if gray.size == 0 or min(gray.shape[:2]) < 5:
        return DotDetectionResult(
            dots=[],
            avg_radius=0.0,
            debug_image=cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
        )

    flat = _flatten_illumination(gray)
    candidates, mask = _select_polarity(flat, use_dipole_pairing)

    angle = (
        _estimate_skew(mask)
        if len(candidates) >= _MIN_DOTS_FOR_SKEW
        else 0.0
    )
    if angle != 0.0:
        gray = _rotate_image(gray, angle)
        flat = _flatten_illumination(gray)
        candidates, mask = _select_polarity(flat, use_dipole_pairing)

    candidates = _deduplicate(candidates)

    debug_image = _render_debug(gray, candidates)
    if not candidates:
        return DotDetectionResult(dots=[], avg_radius=0.0, debug_image=debug_image)

    dots = sorted(
        {(int(round(candidate.x)), int(round(candidate.y))) for candidate in candidates},
        key=lambda point: (point[1], point[0]),
    )
    avg_radius = float(np.mean([candidate.radius for candidate in candidates]))

    return DotDetectionResult(
        dots=dots,
        avg_radius=avg_radius,
        debug_image=debug_image,
    )
