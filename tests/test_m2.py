"""Tests for the module 2 Braille grid/cell reconstruction."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.contracts import DotDetectionResult, GridResult
from src.m2_grid_cells import dots_to_cells

DOT_SPACING = 20.0
DOT_RADIUS = 6.0
MARGIN = 30.0
SPACE = "000000"


def _make_detection(
    lines: list[list[str]],
    *,
    jitter: float = 0.0,
    seed: int = 7,
    dot_spacing: float = DOT_SPACING,
    offset: tuple[float, float] = (0.0, 0.0),
    avg_radius: float = DOT_RADIUS,
    line_pitch_scale: float = 1.0,
) -> DotDetectionResult:
    """Synthesise Braille dots for the given per-line cell patterns.

    ``dot_spacing`` sets the true intra-cell pitch, ``offset`` shifts every dot
    coordinate, and ``avg_radius`` is what the upstream dot detector reports.
    Keeping these independent lets tests model an underestimated radius (for
    example from highlight-crescent bias) without moving the real dots.
    """

    rng = np.random.default_rng(seed)
    dots: list[tuple[float, float]] = []
    max_tokens = 1
    cell_pitch = 2.5 * dot_spacing
    line_pitch = (10.0 / 2.4) * dot_spacing * line_pitch_scale
    offset_x, offset_y = offset

    for line_index, line in enumerate(lines):
        max_tokens = max(max_tokens, len(line))
        line_y = MARGIN + line_index * line_pitch
        for token_index, bits in enumerate(line):
            if bits == SPACE:
                continue
            cell_x = MARGIN + token_index * cell_pitch
            for dot_index, bit in enumerate(bits):
                if bit != "1":
                    continue
                column = dot_index // 3
                row = dot_index % 3
                x = cell_x + column * dot_spacing + offset_x
                y = line_y + row * dot_spacing + offset_y
                if jitter:
                    x += rng.uniform(-jitter * dot_spacing, jitter * dot_spacing)
                    y += rng.uniform(-jitter * dot_spacing, jitter * dot_spacing)
                dots.append((x, y))

    width = int(MARGIN * 2 + max_tokens * cell_pitch + dot_spacing)
    height = int(MARGIN * 2 + max(0, len(lines) - 1) * line_pitch + 3 * dot_spacing)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    return DotDetectionResult(dots=dots, avg_radius=avg_radius, debug_image=image)


@pytest.mark.parametrize(
    "bits",
    [
        "100000",  # single dot
        "001111",  # dots 3-4-5-6 (numeric sign shape)
        "111000",  # left-column-only cell
        "100001",  # top-left + bottom-right (first/last rows only)
        "111111",  # fully occupied cell
    ],
)
def test_single_cell_round_trip(bits: str) -> None:
    detection = _make_detection([[bits]])
    result = dots_to_cells(detection)

    assert isinstance(result, GridResult)
    assert result.lines == [[bits]]
    assert result.annotated_image.shape == detection.debug_image.shape
    assert np.count_nonzero(result.annotated_image) > 0


def test_right_column_only_cell_with_context() -> None:
    # The first, fully paired cell establishes the horizontal lattice phase so
    # that the right-column-only cell can be classified correctly.
    detection = _make_detection([["100100", "000111"]])
    result = dots_to_cells(detection)

    assert result.lines == [["100100", "000111"]]


@pytest.mark.parametrize(
    "line, expected",
    [
        (["100100", SPACE, "000111"], ["100100", SPACE, "000111"]),
        (["100100", SPACE, SPACE, "000111"], ["100100", SPACE, SPACE, "000111"]),
    ],
)
def test_right_column_cell_across_word_gap(line: list[str], expected: list[str]) -> None:
    detection = _make_detection([line])
    result = dots_to_cells(detection)

    assert result.lines == [expected]


def test_multi_word_line_inserts_single_space_cell() -> None:
    line = ["100100", "010010", SPACE, "001001", "000100"]
    detection = _make_detection([line])
    result = dots_to_cells(detection)

    assert result.lines == [[
        "100100",
        "010010",
        SPACE,
        "001001",
        "000100",
    ]]
    assert result.lines[0].count(SPACE) == 1


def test_empirical_line_pitch_handles_long_drifting_page() -> None:
    # A scanner/print scale error makes the true line pitch 8% larger than the
    # nominal 10 mm / 2.4 mm ratio.  Eighteen lines accumulate more than a full
    # line of drift, which a rigid physical-pitch lattice cannot absorb.
    paragraph = [["111111"] * 6 for _ in range(18)]
    detection = _make_detection(paragraph, line_pitch_scale=1.08)

    result = dots_to_cells(detection)

    assert result.lines == paragraph


def test_sparse_lines_keep_their_vertical_phase() -> None:
    paragraph = [
        ["111111", "101010", "010101", "001111"],
        ["100100"] * 4,  # top dot row only
        ["111111", "101010", "010101", "001111"],
        ["010010"] * 4,  # middle dot row only
        ["111111", "101010", "010101", "001111"],
        ["001001"] * 4,  # bottom dot row only
        ["111111", "101010", "010101", "001111"],
    ]
    detection = _make_detection(paragraph, line_pitch_scale=1.06)

    result = dots_to_cells(detection)

    assert result.lines == paragraph


def test_residual_page_perspective_is_unwarped_before_line_grouping() -> None:
    paragraph = [["111111"] * 12 for _ in range(14)]
    detection = _make_detection(paragraph)
    xs = np.asarray([point[0] for point in detection.dots], dtype=np.float64)
    ys = np.asarray([point[1] for point in detection.dots], dtype=np.float64)
    centre_x = float(xs.mean())
    centre_y = float(ys.mean())
    half_width = 0.5 * float(xs.max() - xs.min())
    half_height = 0.5 * float(ys.max() - ys.min())
    warped_dots = []
    for x, y in detection.dots:
        nx = (x - centre_x) / half_width
        ny = (y - centre_y) / half_height
        # Residual tilt + perspective fan + paper curvature, all vertical.
        shift = 8.0 * nx + 18.0 * nx * ny - 3.0 * nx * nx
        warped_dots.append((x, y + shift))
    warped = DotDetectionResult(
        dots=warped_dots,
        avg_radius=detection.avg_radius,
        debug_image=detection.debug_image.copy(),
    )

    result = dots_to_cells(warped)

    assert result.lines == paragraph


def test_stray_single_dot_above_full_line_does_not_shift_phase() -> None:
    paragraph = [["111111"] * 5 for _ in range(5)]
    detection = _make_detection(paragraph)
    line_pitch = (10.0 / 2.4) * DOT_SPACING
    stray_y = MARGIN + 2 * line_pitch - 0.85 * DOT_SPACING
    stray_x = MARGIN + 0.5 * DOT_SPACING
    detection.dots.append((stray_x, stray_y))

    result = dots_to_cells(detection)

    assert result.lines == paragraph


def test_multi_line_paragraph() -> None:
    paragraph = [
        ["100000", "010000"],
        ["001000", "000100", "000001"],
        ["100100", SPACE, "011000"],
    ]
    detection = _make_detection(paragraph)
    result = dots_to_cells(detection)

    assert len(result.lines) == 3
    assert result.lines == paragraph


def test_multiple_single_dot_lines_are_not_collapsed() -> None:
    paragraph = [["100000"], ["100000"], ["100000"]]
    detection = _make_detection(paragraph)
    result = dots_to_cells(detection)

    assert result.lines == paragraph


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_grid_survives_coordinate_jitter(seed: int) -> None:
    paragraph = [
        ["100100", "010010", SPACE, "001001"],
        ["111000", "000111"],
        ["100001", SPACE, "011110", "100000"],
    ]
    clean = _make_detection(paragraph)
    noisy = _make_detection(paragraph, jitter=0.12, seed=seed)

    expected = dots_to_cells(clean).lines
    result = dots_to_cells(noisy)

    assert result.lines == expected == paragraph


def test_empty_dot_input() -> None:
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    detection = DotDetectionResult(dots=[], avg_radius=4.0, debug_image=image)

    result = dots_to_cells(detection)

    assert result.lines == []
    assert isinstance(result.annotated_image, np.ndarray)
    assert result.annotated_image.shape == image.shape
    assert result.annotated_image is not image
    assert np.array_equal(result.annotated_image, image)


def test_input_debug_image_is_not_mutated() -> None:
    detection = _make_detection([["100100", "010010"]])
    original = detection.debug_image.copy()

    result = dots_to_cells(detection)

    assert np.array_equal(detection.debug_image, original)
    assert result.annotated_image is not detection.debug_image
    assert not np.array_equal(result.annotated_image, original)


def test_grayscale_debug_image_supported() -> None:
    detection = _make_detection([["100100"]])
    gray = np.zeros(detection.debug_image.shape[:2], dtype=np.uint8)
    detection.debug_image = gray

    result = dots_to_cells(detection)

    assert result.lines == [["100100"]]
    assert result.annotated_image.ndim == 3
    assert result.annotated_image.shape[:2] == gray.shape


def test_shuffled_dot_input_matches_sorted_output() -> None:
    paragraph = [
        ["100100", "010010", SPACE, "001001"],
        ["111000", "000111"],
        ["100001", SPACE, "011110", "100000"],
    ]
    detection = _make_detection(paragraph)
    expected = dots_to_cells(detection).lines

    shuffled_dots = list(detection.dots)
    random.Random(2026).shuffle(shuffled_dots)
    shuffled = DotDetectionResult(
        dots=shuffled_dots,
        avg_radius=detection.avg_radius,
        debug_image=detection.debug_image.copy(),
    )

    assert shuffled_dots != detection.dots
    assert dots_to_cells(shuffled).lines == expected == paragraph


def test_duplicate_detections_do_not_corrupt_cells() -> None:
    line = ["101010", "010101", SPACE, "111111", "001111"]
    detection = _make_detection([line])
    expected = dots_to_cells(detection).lines

    duplicated_dots = list(detection.dots)
    for index in (0, 3, 7, len(detection.dots) - 1):
        x, y = detection.dots[index]
        # Simulate the highlight/shadow of one physical dot being detected as
        # two centres two pixels apart.
        duplicated_dots.append((x + 2.0, y + 2.0))

    duplicated = DotDetectionResult(
        dots=duplicated_dots,
        avg_radius=detection.avg_radius,
        debug_image=detection.debug_image.copy(),
    )

    assert len(duplicated_dots) > len(detection.dots)
    assert dots_to_cells(duplicated).lines == expected == [line]


def test_slight_page_tilt_keeps_cells_on_one_line() -> None:
    line = [
        "100100",
        "010010",
        "001001",
        "101010",
        "010101",
        "111111",
        "001111",
        "000111",
        "100001",
        "011110",
    ]
    detection = _make_detection([line])
    height, width = detection.debug_image.shape[:2]

    rotation = cv2.getRotationMatrix2D(
        (width / 2.0, height / 2.0), 1.5, 1.0
    )
    rotated_dots = [
        (
            float(rotation[0, 0] * x + rotation[0, 1] * y + rotation[0, 2]),
            float(rotation[1, 0] * x + rotation[1, 1] * y + rotation[1, 2]),
        )
        for x, y in detection.dots
    ]
    rotated_image = cv2.warpAffine(
        detection.debug_image,
        rotation,
        (width, height),
        borderValue=(0, 0, 0),
    )
    tilted = DotDetectionResult(
        dots=rotated_dots,
        avg_radius=detection.avg_radius,
        debug_image=rotated_image,
    )

    result = dots_to_cells(tilted)

    assert len(result.lines) == 1
    assert result.lines == [line]


def _draw_realistic_dot(
    image: np.ndarray, x: float, y: float, radius: int
) -> None:
    """Render a raised Braille dot with a shadow and a small highlight."""

    centre = (int(round(x)), int(round(y)))
    cv2.circle(
        image,
        (centre[0] + 2, centre[1] + 2),
        radius + 1,
        (150, 150, 150),
        -1,
        cv2.LINE_AA,
    )
    cv2.circle(
        image, centre, radius, (35, 35, 35), -1, cv2.LINE_AA
    )
    cv2.circle(
        image,
        (centre[0] - 2, centre[1] - 2),
        max(1, radius // 3),
        (185, 185, 185),
        -1,
        cv2.LINE_AA,
    )


def test_visual_verification_artifact() -> None:
    tokens = [
        "100000",
        "111111",
        "001111",
        SPACE,
        "101010",
        "010101",
        SPACE,
        "100001",
        "011110",
    ]
    dot_spacing = 22.0
    cell_pitch = 2.5 * dot_spacing
    start_x = 95.0
    start_y = 125.0
    radius = 7

    rng = np.random.default_rng(5)
    noise = rng.normal(0.0, 5.0, (300, 800, 1))
    image = np.clip(
        205.0 + noise, 0.0, 255.0
    ).astype(np.uint8)
    image = np.repeat(image, 3, axis=2)

    dots: list[tuple[float, float]] = []
    for token_index, bits in enumerate(tokens):
        if bits == SPACE:
            continue
        cell_x = start_x + token_index * cell_pitch
        for dot_index, bit in enumerate(bits):
            if bit != "1":
                continue
            column = dot_index // 3
            row = dot_index % 3
            x = cell_x + column * dot_spacing
            y = start_y + row * dot_spacing
            dots.append((x, y))
            _draw_realistic_dot(image, x, y, radius)

    detection = DotDetectionResult(
        dots=dots, avg_radius=float(radius), debug_image=image
    )
    result = dots_to_cells(detection)

    preview_path = Path("tmp") / "rajat_grid_preview.png"
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    saved = cv2.imwrite(str(preview_path), result.annotated_image)

    assert saved is True
    assert preview_path.exists()
    assert preview_path.stat().st_size > 0
    assert result.lines == [tokens]


def test_underestimated_radius_keeps_exact_cells() -> None:
    """A biased ``avg_radius`` must not break cell-pitch inference.

    The dot detector can under-report the radius when only a highlight crescent
    is segmented, so ``avg_radius`` may be far smaller than the real dots.  Cell
    geometry has to come from the observed dot-to-dot distances instead.
    """

    # Every non-blank 6-bit cell, including right-column-only and sparse cells.
    patterns = [format(value, "06b") for value in range(1, 64)]
    paragraph = [patterns[index:index + 9] for index in range(0, len(patterns), 9)]

    detection = _make_detection(
        paragraph,
        dot_spacing=26.0,
        offset=(-3.5, -3.5),
        avg_radius=5.5,
    )

    # Guard the premise: the reported radius is much smaller than the true pitch.
    assert detection.avg_radius < 26.0 / 3.2

    result = dots_to_cells(detection)

    assert len(result.lines) == len(paragraph)
    assert result.lines == paragraph
    reconstructed = sum(1 for line in result.lines for bits in line if bits != SPACE)
    assert reconstructed == len(patterns)


# ---------------------------------------------------------------------------
# Physical-lattice research toggle (IEEE ablation)
# ---------------------------------------------------------------------------


def test_default_matches_explicit_physical_lattice_true() -> None:
    page = [["100100", "010010", SPACE, "001001"], ["111000", "000111"]]
    detection = _make_detection(page)

    default = dots_to_cells(detection)
    explicit = dots_to_cells(detection, use_physical_lattice=True)

    assert default.lines == explicit.lines == page


def test_naive_baseline_decodes_simple_paired_grid() -> None:
    # Every cell in this fixture has both columns, so the textbook row/column
    # baseline can read it without any physical pitch recovery.
    page = [
        ["100100", "010010", "101010"],
        ["111111", "010101", "100100"],
    ]
    detection = _make_detection(page)

    result = dots_to_cells(detection, use_physical_lattice=False)

    assert result.lines == page
    assert result.annotated_image.shape == detection.debug_image.shape


def test_physical_lattice_recovers_lone_right_columns() -> None:
    # ``000110`` raises dots 4 and 5 only, i.e. a right-column-only cell.  The
    # naive baseline always assigns a lone column to the left and misreads it;
    # the physical lattice uses the cell-pitch phase to place it correctly.
    page = [
        ["100100", "100100"],
        ["000110", "000110"],
    ]
    detection = _make_detection(page)

    physical = dots_to_cells(detection)
    naive = dots_to_cells(detection, use_physical_lattice=False)

    assert physical.lines == page
    assert naive.lines != page


def test_naive_baseline_still_renders_annotations() -> None:
    detection = _make_detection([["100100", "010010"]])

    result = dots_to_cells(detection, use_physical_lattice=False)

    assert np.count_nonzero(result.annotated_image) > 0
    assert result.annotated_image.shape == detection.debug_image.shape
