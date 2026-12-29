"""Tests for module 1: raised Braille dot detection.

The tests render deterministic synthetic Braille pages with realistic
geometry (dot spacing is 3.33x the dot radius, matching physical Braille) and
then check position, count, radius, deskewing and robustness behaviour.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.contracts import DotDetectionResult
from src.m1_dot_detect import (
    _Candidate,
    _deduplicate,
    _filter_border_candidates,
    _gaussian_blur_8u,
    _pair_highlights_and_shadows,
    detect_dots,
)

DOT_SPACING = 20.0
DOT_RADIUS = 6.0
CELL_PITCH = 2.5 * DOT_SPACING
LINE_PITCH = (10.0 / 2.4) * DOT_SPACING
SPACE = "000000"


# ---------------------------------------------------------------------------
# Synthetic page rendering
# ---------------------------------------------------------------------------


def _layout(
    lines: list[list[str]],
    *,
    spacing: float = DOT_SPACING,
    margin: float = 60.0,
    radius: float = DOT_RADIUS,
) -> list[tuple[float, float]]:
    """Return the dot centres for ``lines`` of 6-bit Braille cells."""

    cell_pitch = 2.5 * spacing
    line_pitch = (10.0 / 2.4) * spacing
    dots: list[tuple[float, float]] = []
    for line_index, line in enumerate(lines):
        line_y = margin + line_index * line_pitch
        for token_index, bits in enumerate(line):
            if bits == SPACE:
                continue
            if len(bits) != 6 or set(bits) - {"0", "1"}:
                raise ValueError(f"invalid Braille cell: {bits!r}")
            cell_x = margin + token_index * cell_pitch
            for bit_index, bit in enumerate(bits):
                if bit != "1":
                    continue
                column, row = divmod(bit_index, 3)
                dots.append(
                    (cell_x + column * spacing, line_y + row * spacing)
                )
    _ = radius
    return dots


def _render(
    lines: list[list[str]] | None = None,
    *,
    radius: float = DOT_RADIUS,
    spacing: float = DOT_SPACING,
    angle: float = 0.0,
    noise: float = 0.0,
    gradient: float = 0.0,
    blur: float = 1.0,
    fg: float = 45.0,
    bg: float = 235.0,
    seed: int = 0,
    min_width: int = 440,
    min_height: int = 340,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Render a synthetic Braille page and return ``(gray_image, dots)``."""

    dots = _layout(lines or [], spacing=spacing, radius=radius)
    content_right = max((x for x, _ in dots), default=0.0)
    content_bottom = max((y for _, y in dots), default=0.0)

    width = int(max(min_width, content_right + 4.0 * radius + 20.0))
    height = int(max(min_height, content_bottom + 4.0 * radius + 20.0))

    canvas = np.full((height, width), bg, dtype=np.float32)
    if gradient:
        ramp = np.linspace(0.0, gradient, width, dtype=np.float32)
        canvas += ramp[np.newaxis, :]

    for x, y in dots:
        cv2.circle(
            canvas,
            (int(round(x)), int(round(y))),
            int(round(radius)),
            float(fg),
            -1,
            lineType=cv2.LINE_AA,
        )

    if blur > 0.0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=blur, sigmaY=blur)

    if noise > 0.0:
        rng = np.random.default_rng(seed)
        canvas += rng.normal(0.0, noise, canvas.shape).astype(np.float32)

    canvas = np.clip(canvas, 0.0, 255.0).astype(np.uint8)

    if angle:
        centre = ((width - 1) / 2.0, (height - 1) / 2.0)
        matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
        canvas = cv2.warpAffine(
            canvas,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=float(bg),
        )
        rotated = cv2.transform(
            np.asarray(dots, dtype=np.float64).reshape(-1, 1, 2), matrix
        ).reshape(-1, 2)
        dots = [(float(x), float(y)) for x, y in rotated]

    return canvas, dots


def _render_directional(
    lines: list[list[str]],
    *,
    radius: float = 10.0,
    spacing: float = 40.0,
    offset: float = 7.0,
    lobe_radius: float = 6.0,
    light_angle_deg: float = 0.0,
    dark_value: float = 40.0,
    light_value: float = 225.0,
    paper: float = 130.0,
    blur: float = 1.0,
    noise: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Render raised dots with a bright highlight and a dark shadow lobe.

    Each physical dot is drawn as two offset round lobes: a highlight on the
    lit side and a shadow on the opposite side, separated by ``2 * offset``.
    The true dot centre lies halfway between them.
    """

    dots = _layout(lines, spacing=spacing, radius=radius)
    content_right = max((x for x, _ in dots), default=0.0)
    content_bottom = max((y for _, y in dots), default=0.0)
    width = int(max(440, content_right + 4.0 * radius + 40.0))
    height = int(max(340, content_bottom + 4.0 * radius + 40.0))

    canvas = np.full((height, width), paper, dtype=np.float32)
    theta = math.radians(light_angle_deg)
    axis_x, axis_y = math.cos(theta), math.sin(theta)
    for x, y in dots:
        highlight = (
            int(round(x - axis_x * offset)),
            int(round(y - axis_y * offset)),
        )
        shadow = (
            int(round(x + axis_x * offset)),
            int(round(y + axis_y * offset)),
        )
        cv2.circle(
            canvas,
            highlight,
            int(round(lobe_radius)),
            float(light_value),
            -1,
            lineType=cv2.LINE_AA,
        )
        cv2.circle(
            canvas,
            shadow,
            int(round(lobe_radius)),
            float(dark_value),
            -1,
            lineType=cv2.LINE_AA,
        )

    if blur > 0.0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=blur, sigmaY=blur)

    if noise > 0.0:
        rng = np.random.default_rng(seed)
        canvas += rng.normal(0.0, noise, canvas.shape).astype(np.float32)

    canvas = np.clip(canvas, 0.0, 255.0).astype(np.uint8)
    return canvas, dots


def _save_png(path: Path, image: np.ndarray) -> Path:
    """Write ``image`` to ``path`` as PNG, supporting Unicode paths."""

    ok, buffer = cv2.imencode(".png", image)
    assert ok, "failed to encode test PNG"
    path.write_bytes(buffer.tobytes())
    return path


def _distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def _assert_all_matched(
    expected: list[tuple[float, float]],
    detected: list[tuple[int, int]],
    tolerance: float = 2.5,
) -> None:
    """Assert a one-to-one match between expected and detected centres."""

    assert len(detected) == len(expected), (
        f"expected {len(expected)} dots, detected {len(detected)}: {detected}"
    )
    remaining = [tuple(float(value) for value in point) for point in detected]
    for target in expected:
        nearest = min(remaining, key=lambda point: _distance(target, point))
        distance = _distance(target, nearest)
        assert distance <= tolerance, (
            f"dot at {target} matched {nearest} at {distance:.2f}px "
            f"(tolerance {tolerance}px)"
        )
        remaining.remove(nearest)


# ---------------------------------------------------------------------------
# Contract and output shape
# ---------------------------------------------------------------------------


def test_contract_types_and_debug_image(tmp_path: Path) -> None:
    gray, dots = _render([["100000"]])
    image_path = _save_png(tmp_path / "single.png", gray)

    result = detect_dots(image_path)

    assert isinstance(result, DotDetectionResult)
    assert isinstance(result.dots, list)
    assert len(result.dots) == 1
    assert all(isinstance(value, int) for point in result.dots for value in point)
    assert isinstance(result.avg_radius, float)
    assert result.avg_radius > 0.0
    assert isinstance(result.debug_image, np.ndarray)
    assert result.debug_image.dtype == np.uint8
    assert result.debug_image.ndim == 3
    assert result.debug_image.shape[2] == 3
    assert result.debug_image.shape[:2] == gray.shape
    _assert_all_matched(dots, result.dots)


def test_debug_image_contains_annotations(tmp_path: Path) -> None:
    gray, _ = _render([["100000"]])
    result = detect_dots(_save_png(tmp_path / "annotated.png", gray))

    plain = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    assert int(cv2.absdiff(result.debug_image, plain).sum()) > 0


def test_blank_page_debug_image_is_unmodified(tmp_path: Path) -> None:
    gray, _ = _render([])
    result = detect_dots(_save_png(tmp_path / "blank.png", gray))

    plain = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    assert np.array_equal(result.debug_image, plain)


# ---------------------------------------------------------------------------
# Unreadable input
# ---------------------------------------------------------------------------


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.png"

    with pytest.raises(FileNotFoundError, match="Image not found"):
        detect_dots(missing)


def test_corrupt_file_returns_empty_result(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"this is not an image")

    result = detect_dots(corrupt)

    assert result.dots == []
    assert result.avg_radius == 0.0


def test_empty_file_returns_empty_result(tmp_path: Path) -> None:
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")

    result = detect_dots(empty)

    assert result.dots == []
    assert result.avg_radius == 0.0


# ---------------------------------------------------------------------------
# Detection accuracy
# ---------------------------------------------------------------------------


def test_single_dot_position_and_radius(tmp_path: Path) -> None:
    gray, dots = _render([["100000"]], radius=7.0)
    result = detect_dots(_save_png(tmp_path / "single-dot.png", gray))

    _assert_all_matched(dots, result.dots, tolerance=2.0)
    assert result.avg_radius == pytest.approx(7.0, abs=1.5)


def test_full_word_positions(tmp_path: Path) -> None:
    cells = ["100000", "101000", "100100", "001111"]
    gray, dots = _render([cells])
    result = detect_dots(_save_png(tmp_path / "word.png", gray))

    _assert_all_matched(dots, result.dots, tolerance=2.5)
    assert len(result.dots) == 9


def test_multiline_page(tmp_path: Path) -> None:
    page = [
        ["100000", "010000"],
        ["001000", "000100", "000001"],
        ["100100", "011000"],
    ]
    gray, dots = _render(page)
    result = detect_dots(_save_png(tmp_path / "page.png", gray))

    _assert_all_matched(dots, result.dots, tolerance=2.5)
    assert len(result.dots) == len(dots)


def test_bright_dots_on_dark_paper(tmp_path: Path) -> None:
    gray, dots = _render([["101010", "010101"]], fg=225.0, bg=90.0)
    result = detect_dots(_save_png(tmp_path / "bright.png", gray))

    _assert_all_matched(dots, result.dots, tolerance=2.5)


def test_low_contrast_noisy_page(tmp_path: Path) -> None:
    gray, dots = _render(
        [["110000", "001100", "000011"]],
        fg=140.0,
        bg=205.0,
        noise=6.0,
        gradient=25.0,
        blur=1.2,
        seed=3,
    )
    result = detect_dots(_save_png(tmp_path / "noisy.png", gray))

    _assert_all_matched(dots, result.dots, tolerance=3.0)


def test_strong_gradient_and_noise_keeps_bright_edge_dots(tmp_path: Path) -> None:
    # Paper brightness sweeps through roughly +/-25 grey levels and saturates
    # near white on the right, the classic case where a single global
    # threshold loses every dot on the bright edge.
    page = [
        ["100000", "010000", "001000", "000100", "000010", "000001"],
        ["111000", "000111", "101010", "010101", "110011", "001100"],
    ]
    gray, dots = _render(
        page,
        fg=60.0,
        bg=225.0,
        gradient=50.0,
        noise=5.0,
        blur=1.3,
        seed=7,
    )
    result = detect_dots(_save_png(tmp_path / "gradient.png", gray))

    _assert_all_matched(dots, result.dots, tolerance=3.0)

    width = gray.shape[1]
    bright_edge = [(x, y) for x, y in dots if x >= 0.65 * width]
    assert bright_edge, "fixture must place dots on the bright edge"
    for target in bright_edge:
        nearest = min(result.dots, key=lambda point: _distance(target, point))
        assert _distance(target, nearest) <= 3.0, (
            f"dot on the bright edge at {target} was missed"
        )


def test_highlight_and_shadow_pair_into_full_dome(tmp_path: Path) -> None:
    # Each dot is a bright lobe plus a dark lobe 14px apart (about one dot
    # diameter), so neither lobe alone sits on the physical dot centre.
    offset = 7.0
    lobe_radius = 6.0
    gray, dots = _render_directional(
        [["101010", "010101"]],
        offset=offset,
        lobe_radius=lobe_radius,
        noise=3.0,
        seed=5,
    )
    result = detect_dots(_save_png(tmp_path / "dome.png", gray))

    _assert_all_matched(dots, result.dots, tolerance=2.5)
    # The reported radius spans the whole dome, not one crescent.
    assert result.avg_radius == pytest.approx(offset + lobe_radius, abs=2.5)
    assert result.avg_radius > 1.4 * lobe_radius


def test_sparse_highlights_keep_dark_shadows_without_midpoint_shift() -> None:
    # 1 highlight / 4 shadows = 0.25 < 0.85: the bright glint near a shadow is
    # suppressed and the dark shadow centres/radii are kept unchanged.
    shadows = [
        _Candidate(100.0 + 30.0 * index, 100.0, 5.0, 0.8)
        for index in range(4)
    ]
    highlight = _Candidate(106.0, 100.0, 5.0, 0.9)

    result = _pair_highlights_and_shadows([highlight], shadows)

    assert result == shadows
    assert all(candidate.x != 103.0 for candidate in result)


@pytest.mark.parametrize(
    ("highlight_count", "shadow_count"),
    [(2, 4), (3, 4), (4, 5)],
)
def test_partial_highlights_use_keep_dark_boundary(
    highlight_count: int, shadow_count: int
) -> None:
    # hl/sh = 0.50, 0.75 and 0.80: incomplete highlights must keep dark
    # centres instead of midpoint-shifting to glint/shadow pairs.
    shadows = [
        _Candidate(100.0 + 30.0 * index, 100.0, 5.0, 0.8)
        for index in range(shadow_count)
    ]
    highlights = [
        _Candidate(106.0 + 30.0 * index, 100.0, 5.0, 0.9)
        for index in range(highlight_count)
    ]

    result = _pair_highlights_and_shadows(highlights, shadows)

    assert result == shadows


def test_dense_highlights_pair_into_midpoint_dome() -> None:
    # 1 highlight / 1 shadow = 1.0 >= 0.85: full-dome midpoint/radius pairing.
    highlight = _Candidate(100.0, 100.0, 6.0, 0.9)
    shadow = _Candidate(112.0, 100.0, 6.0, 0.8)

    result = _pair_highlights_and_shadows([highlight], [shadow])

    assert len(result) == 1
    assert result[0].x == pytest.approx(106.0)
    assert result[0].y == pytest.approx(100.0)
    assert result[0].radius == pytest.approx(12.0)
    assert result[0].quality == pytest.approx(0.9)


def test_near_symmetric_highlights_still_use_midpoint_pairing() -> None:
    # 19 / 20 = 0.95 hl/sh and 19 / 20 shadow coverage: symmetric full-dome
    # images stay on midpoint pairing.
    paired_count = 19
    highlights = [
        _Candidate(100.0 + 50.0 * index, 100.0, 6.0, 0.9)
        for index in range(paired_count)
    ]
    shadows = [
        _Candidate(112.0 + 50.0 * index, 100.0, 6.0, 0.8)
        for index in range(paired_count)
    ]
    unmatched_shadow = _Candidate(500.0, 1000.0, 6.0, 0.7)

    result = _pair_highlights_and_shadows(
        highlights, shadows + [unmatched_shadow]
    )

    assert len(result) == paired_count + 1
    for index, candidate in enumerate(result[:paired_count]):
        assert candidate.x == pytest.approx(106.0 + 50.0 * index)
        assert candidate.y == pytest.approx(100.0)
        assert candidate.radius == pytest.approx(12.0)
    assert result[-1] == unmatched_shadow


def test_low_shadow_coverage_uses_keep_dark_even_with_full_ratio() -> None:
    # 4 highlights / 4 shadows gives hl/sh = 1.0, but only 2 of 4 shadows pair
    # (coverage 0.50 < 0.85), so this is not a symmetric full-dome image.
    shadows = [
        _Candidate(100.0 + 60.0 * index, 100.0, 5.0, 0.8)
        for index in range(4)
    ]
    near_highlights = [
        _Candidate(106.0, 100.0, 5.0, 0.9),
        _Candidate(166.0, 100.0, 5.0, 0.9),
    ]
    far_highlights = [
        _Candidate(100.0, 500.0, 5.0, 0.9),
        _Candidate(200.0, 500.0, 5.0, 0.9),
    ]

    result = _pair_highlights_and_shadows(
        near_highlights + far_highlights, shadows
    )

    assert result == shadows + far_highlights


def test_midpoint_pair_radius_is_capped_to_reasonable_dome_bound() -> None:
    # Distance 15 px is the maximum pairing distance for median radius 5 px;
    # the uncapped radius would be 0.5*15 + 5 = 12.5 px.
    highlight = _Candidate(0.0, 0.0, 5.0, 0.9)
    shadow = _Candidate(15.0, 0.0, 5.0, 0.8)

    result = _pair_highlights_and_shadows([highlight], [shadow])

    assert len(result) == 1
    assert result[0].x == pytest.approx(7.5)
    assert result[0].radius == pytest.approx(2.25 * 5.0)


def test_pairing_handles_missing_shadows() -> None:
    highlights = [
        _Candidate(40.0, 60.0, 5.0, 0.8),
        _Candidate(80.0, 60.0, 5.0, 0.7),
    ]

    result = _pair_highlights_and_shadows(highlights, [])

    assert result == highlights


def _realistic_gray_page() -> np.ndarray:
    """Deterministic textured page with illumination gradient and dots."""

    height, width = 256, 384
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    canvas = (
        150.0
        + 25.0 * (xx / float(width))
        + 12.0 * np.sin(xx / 37.0)
        + 8.0 * np.cos(yy / 23.0)
    )
    for centre in (
        (60, 70),
        (130, 90),
        (210, 60),
        (280, 140),
        (110, 180),
        (240, 215),
    ):
        cv2.circle(canvas, centre, 7, 55.0, -1, cv2.LINE_AA)
    rng = np.random.default_rng(17)
    canvas += rng.normal(0.0, 5.0, canvas.shape).astype(np.float32)
    return np.clip(canvas, 0.0, 255.0).astype(np.uint8)


@pytest.mark.parametrize("sigma", [5.0, 53.0, 175.0])
def test_fast_gaussian_blur_matches_cv2_bit_exact(sigma: float) -> None:
    gray = _realistic_gray_page()

    expected = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    actual = _gaussian_blur_8u(gray, sigma)

    assert actual.dtype == expected.dtype
    assert np.array_equal(actual, expected)


def test_deduplicate_handles_empty_and_descending_radius_order() -> None:
    assert _deduplicate([]) == []

    small = _Candidate(100.0, 100.0, 2.0, 0.5)
    large = _Candidate(101.0, 100.0, 8.0, 0.9)
    assert _deduplicate([small, large]) == [large]

    # Equal radii preserve input order for deterministic tie-breaking.
    first = _Candidate(200.0, 200.0, 5.0, 0.9)
    second = _Candidate(201.0, 200.0, 5.0, 0.8)
    assert _deduplicate([first, second]) == [first]
    assert _deduplicate([second, first]) == [second]


def test_deduplicate_greedy_clusters_and_cell_boundary_straddling() -> None:
    # Two candidates in diagonally adjacent cells (cell size 15) merge.
    left = _Candidate(14.9, 14.9, 10.0, 0.9)
    right = _Candidate(15.1, 15.1, 10.0, 0.8)
    assert _deduplicate([left, right]) == [left]

    # Greedy merge: bridge conflicts with first and survivor, but is dropped
    # itself and cannot suppress survivor.
    first = _Candidate(10.0, 10.0, 10.0, 0.9)
    bridge = _Candidate(24.0, 10.0, 10.0, 0.8)
    survivor = _Candidate(38.0, 10.0, 10.0, 0.7)
    assert _deduplicate([first, bridge, survivor]) == [first, survivor]


def test_pairing_shortest_distance_wins_on_overlapping_points() -> None:
    highlight0 = _Candidate(0.0, 0.0, 5.0, 0.9)
    highlight1 = _Candidate(6.0, 0.0, 5.0, 0.8)
    shadow0 = _Candidate(12.0, 0.0, 5.0, 0.7)
    shadow1 = _Candidate(21.0, 0.0, 5.0, 0.6)
    # Add six clean pairs so that 7 / 8 shadows pair up (coverage 0.875) and
    # midpoint pairing is enabled while the original overlap is exercised.
    extra_highlights = [
        _Candidate(100.0 + 40.0 * index, 100.0, 5.0, 0.8)
        for index in range(6)
    ]
    extra_shadows = [
        _Candidate(110.0 + 40.0 * index, 100.0, 5.0, 0.8)
        for index in range(6)
    ]

    result = _pair_highlights_and_shadows(
        [highlight0, highlight1] + extra_highlights,
        [shadow0, shadow1] + extra_shadows,
    )

    # H1-S0 (distance 6) is greedily chosen before the longer H0-S0 (12).
    paired = _Candidate(9.0, 0.0, 8.0, 0.8)
    extra_paired = [
        _Candidate(105.0 + 40.0 * index, 100.0, 10.0, 0.8)
        for index in range(6)
    ]
    assert result == [paired] + extra_paired + [highlight0, shadow1]


def test_pairing_breaks_equal_distance_ties_by_index_and_cell_boundary() -> None:
    highlight0 = _Candidate(100.0, 100.0, 5.0, 0.9)
    highlight1 = _Candidate(110.0, 100.0, 5.0, 0.8)
    shadow0 = _Candidate(104.0, 100.0, 5.0, 0.7)
    shadow1 = _Candidate(106.0, 100.0, 5.0, 0.6)

    result = _pair_highlights_and_shadows(
        [highlight0, highlight1], [shadow0, shadow1]
    )

    # H0-S1 and H1-S0 both have distance 6; tuple sorting picks (6, 0, 1)
    # first, then (6, 1, 0). Both disjoint pairs are emitted in that order.
    paired_first = _Candidate(103.0, 100.0, 8.0, 0.9)
    paired_second = _Candidate(107.0, 100.0, 8.0, 0.8)
    assert result == [paired_first, paired_second]

    # Pair members straddling a grid-cell corner still find each other.
    corner_highlight = _Candidate(10.0, 14.9, 5.0, 0.9)
    corner_shadow = _Candidate(16.0, 15.1, 5.0, 0.8)
    corner_result = _pair_highlights_and_shadows(
        [corner_highlight], [corner_shadow]
    )
    assert len(corner_result) == 1
    assert corner_result[0].x == pytest.approx(13.0)
    assert corner_result[0].y == pytest.approx(15.0)
    assert corner_result[0].radius == pytest.approx(
        0.5 * math.hypot(6.0, 0.2) + 5.0
    )


def test_border_filter_rejects_edge_candidates_and_keeps_interior() -> None:
    shape = (120, 160)
    radius = 5.0
    interior = _Candidate(80.0, 60.0, radius, 0.9)
    exact_margin = _Candidate(radius, 60.0, radius, 0.9)
    candidates = [
        interior,
        exact_margin,
        _Candidate(80.0, 4.9, radius, 0.9),              # top edge
        _Candidate(80.0, 119.0 - 4.9, radius, 0.9),      # bottom edge
        _Candidate(4.9, 60.0, radius, 0.9),              # left edge
        _Candidate(159.0 - 4.9, 60.0, radius, 0.9),      # right edge
    ]

    kept = _filter_border_candidates(candidates, shape)

    assert kept == [interior, exact_margin]


@pytest.mark.parametrize("angle", [6.0, -4.5])
def test_skewed_page_is_deskewed(tmp_path: Path, angle: float) -> None:
    page = [
        ["100000", "010000", "001000"],
        ["100100", "011000", "000111"],
        ["111111", "000000", "100001"],
    ]
    # Rendering rotates the content; detection must rotate it back, so the
    # deskewed centres land near the unrotated layout coordinates.
    gray, _ = _render(page, angle=angle)
    expected = _layout(page)
    result = detect_dots(_save_png(tmp_path / "skewed.png", gray))

    _assert_all_matched(expected, result.dots, tolerance=3.5)
    assert result.avg_radius == pytest.approx(DOT_RADIUS, abs=1.5)

    rows = sorted(point[1] for point in result.dots)
    groups: list[list[int]] = [[rows[0]]]
    for value in rows[1:]:
        if value - groups[-1][-1] <= 0.6 * DOT_SPACING:
            groups[-1].append(value)
        else:
            groups.append([value])
    # Three text lines, each with three dot rows (top/middle/bottom).
    assert len(groups) == 9, f"expected 9 dot rows, got {groups}"
    for group in groups:
        assert max(group) - min(group) <= 4, f"row not level after deskew: {group}"


def test_radius_tracks_scale(tmp_path: Path) -> None:
    spacing = 30.0
    radius = 9.0
    gray, dots = _render(
        [["100000", "111000"]], radius=radius, spacing=spacing
    )
    result = detect_dots(_save_png(tmp_path / "large-dots.png", gray))

    _assert_all_matched(dots, result.dots, tolerance=3.0)
    assert result.avg_radius == pytest.approx(radius, abs=2.0)


def test_dots_are_sorted_row_major(tmp_path: Path) -> None:
    gray, _ = _render([["100000", "111000"]])
    result = detect_dots(_save_png(tmp_path / "sorted.png", gray))

    ordering = [(point[1], point[0]) for point in result.dots]
    assert ordering == sorted(ordering)


def test_detects_nothing_on_blank_noisy_page(tmp_path: Path) -> None:
    gray, _ = _render([], noise=6.0, gradient=20.0, blur=1.2, seed=11)
    result = detect_dots(_save_png(tmp_path / "blank-noise.png", gray))

    assert result.dots == []
    assert result.avg_radius == 0.0


# ---------------------------------------------------------------------------
# File formats and paths
# ---------------------------------------------------------------------------


def test_unicode_filename(tmp_path: Path) -> None:
    gray, dots = _render([["100000", "010010"]])
    image_path = _save_png(tmp_path / "ब्रेल_पृष्ठ.png", gray)

    result = detect_dots(image_path)

    _assert_all_matched(dots, result.dots, tolerance=2.5)


def test_grayscale_and_colour_inputs_agree(tmp_path: Path) -> None:
    gray, dots = _render([["100000", "010010", "001001"]])
    gray_path = _save_png(tmp_path / "gray.png", gray)
    colour_path = _save_png(tmp_path / "colour.png", cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))

    gray_result = detect_dots(gray_path)
    colour_result = detect_dots(colour_path)

    _assert_all_matched(dots, gray_result.dots, tolerance=2.5)
    _assert_all_matched(dots, colour_result.dots, tolerance=2.5)
    assert colour_result.dots == gray_result.dots


def test_very_large_image_is_downscaled_consistently(tmp_path: Path) -> None:
    spacing = 55.0
    radius = 17.0
    page = [
        ["100000", "010000", "001000", "000100", "000010", "000001",
         "100100", "011000", "000111", "101010"],
        ["100001", "010010", "001100", "110000", "001001", "000110",
         "100010", "010100", "001010", "000101"],
    ]
    gray, dots = _render(page, radius=radius, spacing=spacing)
    assert gray.shape[1] > 1400, "fixture must exceed the work-size limit"

    result = detect_dots(_save_png(tmp_path / "huge.png", gray))

    assert max(result.debug_image.shape[:2]) <= 1400
    scale = result.debug_image.shape[1] / gray.shape[1]
    expected = [(x * scale, y * scale) for x, y in dots]
    _assert_all_matched(expected, result.dots, tolerance=3.0)
    height, width = result.debug_image.shape[:2]
    for x, y in result.dots:
        assert 0 <= x < width
        assert 0 <= y < height


# ---------------------------------------------------------------------------
# Integration with module 2 (read-only consumer of this contract)
# ---------------------------------------------------------------------------


def test_detections_round_trip_through_module_two(tmp_path: Path) -> None:
    from src.m2_grid_cells import dots_to_cells

    cells = ["100000", "110000", "100100"]
    gray, _ = _render([cells])
    detection = detect_dots(_save_png(tmp_path / "round-trip.png", gray))

    grid = dots_to_cells(detection)

    assert grid.lines == [cells]
    assert grid.annotated_image.shape[:2] == detection.debug_image.shape[:2]


def test_multiline_round_trip_with_word_space(tmp_path: Path) -> None:
    from src.m2_grid_cells import dots_to_cells

    page = [
        ["100000", "110000", "100100", SPACE, "001111"],
        ["100001", "010010", "000111"],
    ]
    gray, _ = _render(page, angle=3.0, noise=4.0, gradient=15.0, seed=9)
    detection = detect_dots(_save_png(tmp_path / "page-round-trip.png", gray))

    grid = dots_to_cells(detection)

    assert grid.lines == page


# ---------------------------------------------------------------------------
# Dipole-pairing research toggle (IEEE ablation)
# ---------------------------------------------------------------------------


def test_default_matches_explicit_dipole_pairing_true(tmp_path: Path) -> None:
    page = [["101010", "010101", "001111", "100001"]]
    gray, _ = _render(page, noise=3.0, seed=2)
    path = _save_png(tmp_path / "default-toggle.png", gray)

    default = detect_dots(path)
    explicit = detect_dots(path, use_dipole_pairing=True)

    assert default.dots == explicit.dots
    assert default.avg_radius == pytest.approx(explicit.avg_radius)


def test_single_threshold_baseline_detects_simple_dots(tmp_path: Path) -> None:
    page = [["100000", "010000", "001000", "000100", "000010", "000001"]]
    gray, dots = _render(page)

    result = detect_dots(
        _save_png(tmp_path / "baseline.png", gray),
        use_dipole_pairing=False,
    )

    _assert_all_matched(dots, result.dots, tolerance=2.5)
    assert result.avg_radius == pytest.approx(DOT_RADIUS, abs=1.5)


def test_both_modes_recover_embossed_dipole_centres(tmp_path: Path) -> None:
    # Each dot is a bright highlight plus a dark shadow offset by one lobe.
    gray, dots = _render_directional(
        [["101010", "010101"]], noise=3.0, seed=5
    )
    path = _save_png(tmp_path / "embossed-toggle.png", gray)

    default = detect_dots(path)
    baseline = detect_dots(path, use_dipole_pairing=False)

    _assert_all_matched(dots, default.dots, tolerance=2.5)
    # The baseline is simpler and does not merge the two lobes, so its centres
    # are biased toward whichever lobe is segmented.  It must still find exactly
    # one blob per physical dot rather than double-counting.
    assert len(baseline.dots) == len(dots)
    assert default.avg_radius > 1.4 * 6.0
