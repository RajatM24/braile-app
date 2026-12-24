"""Reconstruct Braille text lines and 2x3 cells from detected dot coordinates.

The implementation follows the grid-reconstruction ideas described in:

* Antonacopoulos & Bridson (2004), "A Robust Braille Recognition System".
* Falcon et al., "Image Processing Techniques for Braille Writing Recognition".
* Ovodov (2020), "Optical Braille Recognition Using Object Detection CNN".

Only the public ``dots_to_cells`` function is part of the module contract.  All
other helpers are intentionally private and free to change.

``dots_to_cells`` has two modes.  The default ``use_physical_lattice=True``
reconstructs rows and columns with the physical Braille ratio lattice described
below.  ``use_physical_lattice=False`` runs a deliberately naive row/column
bounding-box baseline (no pitch recovery, no blank-row filling, no off-grid
noise rejection) so the IEEE ablation study can compare the two cleanly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import mean, median
from typing import Sequence

import cv2
import numpy as np

from src.contracts import DotDetectionResult, GridResult

# Standard physical Braille proportions (dimensions in millimetres).
#   intra-cell dot spacing : 2.3 - 2.5 mm  (both horizontal and vertical)
#   horizontal cell pitch  : 6.0 mm
#   vertical line pitch    : 10.0 mm
# Expressing them as ratios keeps the algorithm independent of image scale.
_DOT_SPACING_MM = 2.4
_CELL_PITCH_RATIO = 6.0 / _DOT_SPACING_MM  # 2.5
_LINE_PITCH_RATIO = 10.0 / _DOT_SPACING_MM  # 4.166...
_DOT_RADIUS_TO_SPACING = 1.0 / 3.2  # dot spacing / dot radius

_SPACE_CELL = "000000"
_ROWS_PER_CELL = 3
_COLUMNS_PER_CELL = 2
_BITS_PER_CELL = _ROWS_PER_CELL * _COLUMNS_PER_CELL


# ---------------------------------------------------------------------------
# Small geometric containers
# ---------------------------------------------------------------------------


@dataclass
class _Row:
    """A horizontal cluster of dots (one of the three dot rows per line)."""

    y: float
    points: list[tuple[float, float]] = field(default_factory=list)
    slot: int = 0  # 0 = top row, 1 = middle row, 2 = bottom row


@dataclass
class _Column:
    """A vertical cluster of dots (the left or right column of a cell)."""

    x: float
    points: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class _Cell:
    """A reconstructed Braille cell, made of one or two dot columns."""

    columns: list[_Column]
    origin_x: float = 0.0  # x coordinate of the *left* column of the cell

    @property
    def is_paired(self) -> bool:
        return len(self.columns) == _COLUMNS_PER_CELL


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------


def _median(values: Sequence[float], default: float = 0.0) -> float:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    return float(median(clean)) if clean else float(default)


def _circular_distance(value: float, period: float) -> float:
    """Shortest distance between ``value`` and 0 on a circle of length period."""

    if period <= 0:
        return abs(value)
    wrapped = value % period
    return min(wrapped, period - wrapped)


def _circular_phase(values: Sequence[float], period: float) -> float | None:
    """Circular mean of ``value % period``, expressed in the same units."""

    clean = [float(v) for v in values if math.isfinite(float(v))]
    if not clean or period <= 0:
        return None

    angles = [2.0 * math.pi * ((value % period) / period) for value in clean]
    sin_sum = sum(math.sin(angle) for angle in angles)
    cos_sum = sum(math.cos(angle) for angle in angles)
    if abs(sin_sum) < 1e-12 and abs(cos_sum) < 1e-12:
        return None

    angle = math.atan2(sin_sum, cos_sum)
    return (angle / (2.0 * math.pi) * period) % period


# ---------------------------------------------------------------------------
# Scale and row reconstruction
# ---------------------------------------------------------------------------


def _median_nearest_distance(
    dots: Sequence[tuple[float, float]],
) -> float | None:
    """Median nearest-neighbour distance, or ``None`` when undefined."""

    if len(dots) < 2:
        return None

    points = np.asarray(dots, dtype=np.float64)
    if len(points) > 512:
        step = max(1, len(points) // 512)
        sample = points[::step][:512]
    else:
        sample = points

    dx = sample[:, None, 0] - points[None, :, 0]
    dy = sample[:, None, 1] - points[None, :, 1]
    distances = np.sqrt(dx * dx + dy * dy)
    distances[distances <= 1e-9] = np.inf
    nearest = distances.min(axis=1)
    nearest = nearest[np.isfinite(nearest)]
    if nearest.size == 0:
        return None
    return float(np.median(nearest))


def _nearest_neighbour_radius(dots: Sequence[tuple[float, float]]) -> float:
    """Fallback dot-radius estimate from the median nearest-neighbour distance."""

    spacing = _median_nearest_distance(dots)
    if spacing is None:
        return 1.0
    # Neighbouring dots within a cell are separated by roughly 3.2 radii.
    return max(1.0, spacing * _DOT_RADIUS_TO_SPACING)


def _cluster_by_coordinate(
    points: Sequence[tuple[float, float]],
    coordinate: int,
    tolerance: float,
) -> list[list[tuple[float, float]]]:
    """Group points whose adjacent values on ``coordinate`` are within tolerance."""

    ordered = sorted(points, key=lambda point: point[coordinate])
    groups: list[list[tuple[float, float]]] = [[ordered[0]]]
    for point in ordered[1:]:
        previous = groups[-1][-1][coordinate]
        if point[coordinate] - previous <= tolerance:
            groups[-1].append(point)
        else:
            groups.append([point])
    return groups


def _cluster_rows(
    dots: Sequence[tuple[float, float]], tolerance: float
) -> list[_Row]:
    """Cluster dots into horizontal rows using adaptive single-link clustering."""

    groups = _cluster_by_coordinate(dots, 1, tolerance)
    return [
        _Row(
            y=mean(point[1] for point in group),
            points=group,
        )
        for group in groups
    ]


# Ratios a horizontal dot gap can take relative to the intra-cell dot spacing
# ``dx``.  Within one dot row the possible gaps are ``dx`` (left to right
# column of a cell) and ``1.5 * dx`` (right column to the next cell's left
# column), plus larger multiples when columns or whole cells are unoccupied.
_HORIZONTAL_GAP_RATIOS = (1.0, 1.5, 2.5, 3.5, 4.0, 5.0, 6.0)

# Ratios a vertical gap between consecutive dot rows can take relative to the
# intra-cell dot spacing ``dy``: one or two spacings inside a line, or a full
# line pitch (``_LINE_PITCH_RATIO`` spacings) minus the rows missing at the
# line boundary.
_VERTICAL_GAP_RATIOS = (
    1.0,
    2.0,
    _LINE_PITCH_RATIO - 2.0,
    _LINE_PITCH_RATIO - 1.0,
    _LINE_PITCH_RATIO,
)


def _row_gap_hint(rows: Sequence[_Row], floor: float) -> float | None:
    """Estimate one intra-cell dot spacing from within-row dot distances.

    Horizontal distances between detected dots do not depend on the dot radius,
    so they stay accurate even when ``avg_radius`` is biased low.  The lower
    quartile of the observed gaps is a stable estimate of the fundamental dot
    spacing: it ignores the long inter-cell and word gaps but is robust to a
    few outlying or duplicate detections.
    """

    gaps: list[float] = []
    for row in rows:
        xs = sorted(point[0] for point in row.points)
        gaps.extend(
            right - left
            for left, right in zip(xs, xs[1:])
            if right - left > floor
        )
    if not gaps:
        return None

    gaps.sort()
    return float(gaps[int(0.25 * (len(gaps) - 1))])


def _estimate_vertical_spacing(
    rows: Sequence[_Row], fallback: float
) -> float:
    """Estimate the intra-cell vertical dot spacing ``dy``.

    When a page contains only one occupied dot row per Braille line (for
    example a line consisting of single-dot cells), all observed row gaps are
    line gaps rather than intra-cell gaps.  The radius-based fallback prevents
    such pages from being collapsed into a single line.

    The reported dot radius can be much smaller than the real one (e.g. when
    only a highlight crescent is segmented), which lowers ``fallback`` below the
    true pitch.  The observed within-row dot gaps are radius-independent, so
    they are used to anchor the scale whenever they are available.
    """

    if len(rows) < 2:
        return fallback

    gaps = [
        rows[index + 1].y - rows[index].y
        for index in range(len(rows) - 1)
        if rows[index + 1].y - rows[index].y > 1e-9
    ]
    if not gaps:
        return fallback

    near_prior = [
        gap
        for gap in gaps
        if 0.70 * fallback <= gap <= 1.40 * fallback
    ]
    if near_prior:
        return _median(near_prior, fallback)

    hint = _row_gap_hint(rows, floor=0.30 * fallback)
    if hint is not None and hint > 0.0:
        # Candidate spacings implied by the horizontal gaps, scored against the
        # vertical gap structure.  Ties prefer the larger spacing, because
        # halving an exact fit can create a second spurious exact fit.
        def vertical_residual(candidate: float) -> float:
            return sum(
                min(
                    abs(gap / candidate - allowed) / allowed
                    for allowed in _VERTICAL_GAP_RATIOS
                )
                for gap in gaps
            ) / len(gaps)

        candidates = [hint / ratio for ratio in _HORIZONTAL_GAP_RATIOS]
        best = min(
            candidates,
            key=lambda candidate: (
                round(vertical_residual(candidate), 9),
                -candidate,
            ),
        )

        # Snap each vertical gap to its closest allowed ratio and take the
        # median spacing.  This removes the small bias that jittered horizontal
        # gaps can introduce into the candidate itself.
        snapped = [
            gap
            / min(
                _VERTICAL_GAP_RATIOS,
                key=lambda allowed: abs(gap / best - allowed),
            )
            for gap in gaps
        ]
        return _median(snapped, best)

    smallest = min(gaps)
    if smallest > 2.5 * fallback:
        # Every observed gap is a full line gap (e.g. a page of single-row
        # lines).  Dividing by the physical line pitch recovers the dot spacing
        # from the observed geometry instead of trusting the reported radius.
        return smallest / _LINE_PITCH_RATIO
    # Only top+bottom rows were observed; their gap is twice the dot pitch.
    return 0.5 * smallest


def _assign_row_to_lattice(
    y: float, offset: float, line_pitch: float, dy: float
) -> tuple[int, int]:
    """Assign one row's y coordinate to a text-line index and a slot 0..2."""

    line_index = math.floor((y - offset) / line_pitch)
    relative = y - offset - line_index * line_pitch  # in [0, line_pitch)

    # A row close to the end of the period actually belongs to the next line's
    # top slot; this happens when the fitted pitch is a little too small.
    if relative > (line_pitch + 2.0 * dy) / 2.0:
        return line_index + 1, 0

    slot = min(
        range(_ROWS_PER_CELL),
        key=lambda candidate: abs(relative - candidate * dy),
    )
    return line_index, slot


def _lattice_score(
    rows: Sequence[_Row], offset: float, line_pitch: float, dy: float
) -> float:
    """Squared deviation of all rows from the expected line/slot lattice."""

    total = 0.0
    for row in rows:
        relative = (row.y - offset) % line_pitch
        distance = min(
            abs(relative - slot * dy) for slot in range(_ROWS_PER_CELL)
        )
        # A row just before the next line's top slot is also a good fit.
        distance = min(distance, line_pitch - relative)
        total += distance * distance
    return total


def _select_lattice_offset(
    ordered: Sequence[_Row], line_pitch: float, dy: float
) -> float:
    """Pick the best line offset from candidate row-to-slot placements."""

    # Candidate line offsets come from placing each observed row in each of the
    # three possible dot slots.  Scoring them selects the best global lattice.
    candidates: list[float] = []
    for row in ordered:
        for slot in range(_ROWS_PER_CELL):
            candidates.append((row.y - slot * dy) % line_pitch)
    candidates.sort()

    # De-duplicate near-identical offsets so the tie-break stays deterministic.
    unique_candidates: list[float] = []
    dedupe_tolerance = max(1e-6, 0.02 * dy)
    for candidate in candidates:
        if not unique_candidates or candidate - unique_candidates[-1] > dedupe_tolerance:
            unique_candidates.append(candidate)

    anchor = ordered[0].y % line_pitch
    return min(
        unique_candidates,
        key=lambda candidate: (
            round(_lattice_score(ordered, candidate, line_pitch, dy), 6),
            _circular_distance(candidate - anchor, line_pitch),
        ),
    )


def _refine_lattice_fit(
    ordered: Sequence[_Row], offset: float, line_pitch: float, dy: float
) -> tuple[float, float]:
    """Refine line offset and pitch from the rows' own line-top estimates."""

    # This tolerates small scanner/printing variations in the physical line pitch.
    for _ in range(4):
        tops: dict[int, list[float]] = {}
        for row in ordered:
            line_index, slot = _assign_row_to_lattice(
                row.y, offset, line_pitch, dy
            )
            tops.setdefault(line_index, []).append(row.y - slot * dy)

        if len(tops) < 2:
            break

        line_indices = sorted(tops)
        top_estimates = [_median(tops[index]) for index in line_indices]
        mean_index = mean(line_indices)
        mean_top = mean(top_estimates)
        denominator = sum(
            (index - mean_index) ** 2 for index in line_indices
        )
        if denominator > 1e-9:
            slope = sum(
                (index - mean_index) * (top - mean_top)
                for index, top in zip(line_indices, top_estimates)
            ) / denominator
            physical_pitch = _LINE_PITCH_RATIO * dy
            if 0.85 * physical_pitch <= slope <= 1.15 * physical_pitch:
                line_pitch = slope

        offset = _median(
            [
                top - index * line_pitch
                for index, top in zip(line_indices, top_estimates)
            ],
            offset,
        )

    return offset, line_pitch


def _group_rows_by_line(
    ordered: Sequence[_Row], offset: float, line_pitch: float, dy: float
) -> list[list[_Row]]:
    """Assign rows to lattice lines and return them in line order."""

    grouped: dict[int, list[_Row]] = {}
    for row in ordered:
        line_index, slot = _assign_row_to_lattice(
            row.y, offset, line_pitch, dy
        )
        row.slot = slot
        grouped.setdefault(line_index, []).append(row)

    return [grouped[index] for index in sorted(grouped)]


def _assign_rows_to_lines(
    rows: Sequence[_Row], dy: float
) -> list[list[_Row]]:
    """Group dot rows into text lines using the physical line-pitch lattice.

    Simple gap thresholds break down when a whole dot row is missing from a
    sparse line: the remaining top and bottom rows are then two dot spacings
    apart, which is almost the same as the gap between adjacent text lines.
    Braille lines repeat every ``10 mm / 2.4 mm`` dot spacings, so fitting the
    rows to that periodic lattice is far more reliable.
    """

    if not rows:
        return []
    if len(rows) == 1:
        rows[0].slot = 0
        return [[rows[0]]]

    ordered = sorted(rows, key=lambda row: row.y)
    line_pitch = _LINE_PITCH_RATIO * dy
    offset = _select_lattice_offset(ordered, line_pitch, dy)
    offset, line_pitch = _refine_lattice_fit(
        ordered, offset, line_pitch, dy
    )
    return _group_rows_by_line(ordered, offset, line_pitch, dy)


def _fit_line_geometry(rows: Sequence[_Row], dy: float) -> float:
    """Fit the top row position of a text line from its known row slots."""

    ordered = sorted(rows, key=lambda row: row.y)
    top_candidates = [row.y - row.slot * dy for row in ordered]
    return _median(top_candidates, ordered[0].y)


# ---------------------------------------------------------------------------
# Column and cell reconstruction
# ---------------------------------------------------------------------------


def _cluster_columns(
    points: Sequence[tuple[float, float]], tolerance: float
) -> list[_Column]:
    """Cluster line dots into vertical columns."""

    if not points:
        return []

    groups = _cluster_by_coordinate(points, 0, tolerance)
    return [
        _Column(
            x=mean(point[0] for point in group),
            points=group,
        )
        for group in groups
    ]


def _build_cells(columns: Sequence[_Column], dx: float) -> list[_Cell]:
    """Pair left/right columns into 2x3 cells.

    An intra-cell horizontal gap is approximately one dot spacing, whereas the
    smallest inter-cell gap is approximately 1.5 dot spacings.  A threshold
    between those two values avoids pairing columns from neighbouring cells.
    """

    if not columns:
        return []

    pair_tolerance = 1.25 * dx
    cells: list[_Cell] = []
    index = 0
    while index < len(columns):
        current = columns[index]
        if (
            index + 1 < len(columns)
            and columns[index + 1].x - current.x <= pair_tolerance
        ):
            cells.append(
                _Cell(
                    columns=[current, columns[index + 1]],
                    origin_x=current.x,
                )
            )
            index += 2
        else:
            cells.append(_Cell(columns=[current], origin_x=current.x))
            index += 1

    return cells


def _estimate_horizontal_spacing(cells: Sequence[_Cell], fallback: float) -> float:
    """Infer the intra-cell horizontal dot spacing ``dx``.

    A single jittered column pair is a poor estimator, so the physical prior is
    kept until at least three independent pairs confirm the horizontal spacing.
    """

    paired_gaps = [
        cell.columns[1].x - cell.columns[0].x
        for cell in cells
        if cell.is_paired
    ]
    if len(paired_gaps) < 3:
        return fallback

    dx = _median(paired_gaps, fallback)
    if 0.6 * fallback <= dx <= 1.6 * fallback:
        return dx
    return fallback


def _refine_cell_pitch(
    lines: Sequence[Sequence[_Cell]], dx: float
) -> float:
    """Refine the horizontal cell pitch using observed cell origins.

    Paired-cell origins lie on the cell-pitch lattice, so their differences are
    integer multiples of the pitch (word gaps simply add another pitch).  Those
    differences are normalised by their nearest integer before taking a median;
    this avoids the error amplification caused by a noisy single-pair ``dx``.
    """

    expected = _CELL_PITCH_RATIO * dx
    normalised: list[float] = []
    for line in lines:
        origins = sorted(
            cell.origin_x for cell in line if cell.is_paired
        )
        for index in range(len(origins) - 1):
            difference = origins[index + 1] - origins[index]
            if difference <= 1e-9:
                continue
            steps = max(1, int(round(difference / expected)))
            if steps > 8:
                continue
            normalised.append(difference / steps)

    plausible = [
        value
        for value in normalised
        if 0.70 * expected <= value <= 1.40 * expected
    ]
    if plausible:
        return _median(plausible, expected)
    return expected


def _resolve_lone_column_origins(
    lines: Sequence[Sequence[_Cell]],
    dx: float,
    pitch: float,
    phase: float | None,
) -> None:
    """Decide whether a single-column cell is a left or right column.

    A lone column is ambiguous in isolation.  When at least one complete cell
    exists, all cell origins lie on a regular lattice.  The column whose
    implied origin is closest to that lattice phase is selected.
    """

    for line in lines:
        line_origins = [
            cell.columns[0].x for cell in line if cell.is_paired
        ]
        local_phase = (
            _circular_phase(line_origins, pitch)
            if line_origins
            else phase
        )

        for cell in line:
            if cell.is_paired:
                cell.origin_x = cell.columns[0].x
                continue

            x = cell.columns[0].x
            left_origin = x
            right_origin = x - dx

            if local_phase is None:
                cell.origin_x = left_origin
                continue

            left_distance = _circular_distance(
                left_origin - local_phase, pitch
            )
            right_distance = _circular_distance(
                right_origin - local_phase, pitch
            )
            if right_distance + 0.08 * dx < left_distance:
                cell.origin_x = right_origin
            else:
                cell.origin_x = left_origin


def _merge_split_cells(cells: Sequence[_Cell], dx: float) -> list[_Cell]:
    """Merge columns that belong to one cell but missed the pairing threshold.

    Coordinate jitter can occasionally make the gap between a cell's left and
    right columns exceed the pairing threshold.  Both columns are then resolved
    to the same cell origin, which lets us safely recombine them.
    """

    if not cells:
        return []

    ordered = sorted(cells, key=lambda cell: cell.origin_x)
    merged: list[_Cell] = [ordered[0]]
    for cell in ordered[1:]:
        previous = merged[-1]
        if cell.origin_x - previous.origin_x >= 0.35 * dx:
            merged.append(cell)
            continue

        columns = sorted(
            previous.columns + cell.columns, key=lambda column: column.x
        )
        deduplicated: list[_Column] = []
        for column in columns:
            if (
                deduplicated
                and column.x - deduplicated[-1].x < 0.25 * dx
            ):
                existing = deduplicated[-1]
                existing.points.extend(column.points)
                existing.x = mean(
                    point[0] for point in existing.points
                )
            else:
                deduplicated.append(column)

        if len(deduplicated) > _COLUMNS_PER_CELL:
            deduplicated = sorted(
                deduplicated,
                key=lambda column: len(column.points),
                reverse=True,
            )[:_COLUMNS_PER_CELL]
            deduplicated.sort(key=lambda column: column.x)

        previous.columns = deduplicated
        previous.origin_x = min(previous.origin_x, cell.origin_x)

    return merged


def _encode_cell(
    cell: _Cell,
    row_positions: Sequence[float],
    dx: float,
    dy: float,
) -> str:
    """Encode one cell as a 6-character bit string in dot order 1..6."""

    bits = ["0"] * _BITS_PER_CELL
    if not cell.columns:
        return "".join(bits)

    if cell.is_paired:
        columns_and_roles = [
            (cell.columns[0], 0),
            (cell.columns[1], 1),
        ]
    else:
        column = cell.columns[0]
        role = 0 if abs(column.x - cell.origin_x) <= 0.5 * dx else 1
        columns_and_roles = [(column, role)]

    row_tolerance = max(1.0, 0.75 * dy)
    for column, role in columns_and_roles:
        for _, y in column.points:
            slot = min(
                range(_ROWS_PER_CELL),
                key=lambda candidate: abs(y - row_positions[candidate]),
            )
            if abs(y - row_positions[slot]) <= row_tolerance:
                dot_index = role * _ROWS_PER_CELL + slot
                bits[dot_index] = "1"

    return "".join(bits)


# ---------------------------------------------------------------------------
# Debug rendering
# ---------------------------------------------------------------------------


def _as_color_copy(image: np.ndarray) -> np.ndarray:
    """Return an independent 3-channel uint8 BGR copy of ``image``."""

    if image is None:
        return np.zeros((1, 1, 3), dtype=np.uint8)

    array = np.asarray(image)
    if array.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)

    if array.ndim == 2:
        array = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
    elif array.ndim == 3:
        if array.shape[2] == 1:
            array = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
        elif array.shape[2] == 3:
            array = array.copy()
        elif array.shape[2] == 4:
            array = cv2.cvtColor(array, cv2.COLOR_BGRA2BGR)
        else:
            array = array[:, :, :3].copy()
    else:
        return np.zeros((1, 1, 3), dtype=np.uint8)

    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return array


def _draw_cell_debug(
    canvas: np.ndarray,
    origin_x: float,
    top_y: float,
    dx: float,
    dy: float,
    radius: float,
    bits: str,
) -> None:
    """Draw the reconstructed cell rectangle, active dots and bit label."""

    x1 = int(round(origin_x - 0.30 * dx))
    x2 = int(round(origin_x + 1.30 * dx))
    y1 = int(round(top_y - 0.40 * dy))
    y2 = int(round(top_y + 2.40 * dy))

    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 1)

    for slot in range(_ROWS_PER_CELL):
        row_y = int(round(top_y + slot * dy))
        for role in range(_COLUMNS_PER_CELL):
            if bits[role * _ROWS_PER_CELL + slot] == "1":
                dot_x = int(round(origin_x + role * dx))
                cv2.circle(
                    canvas,
                    (dot_x, row_y),
                    max(1, int(round(radius * 0.55))),
                    (0, 0, 255),
                    -1,
                )

    font_scale = min(1.0, max(0.3, dx / 45.0))
    thickness = 1
    (text_width, text_height), _ = cv2.getTextSize(
        bits, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    label_x = max(0, min(x1, canvas.shape[1] - text_width - 2))
    label_y = y1 - 3
    if label_y <= text_height:
        label_y = min(canvas.shape[0] - 2, y2 + text_height + 3)
    cv2.putText(
        canvas,
        bits,
        (label_x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# Naive baseline (ablation mode, no physical pitch recovery)
# ---------------------------------------------------------------------------


def _finite_dots(detection: DotDetectionResult) -> list[tuple[float, float]]:
    """Return valid finite ``(x, y)`` pairs from ``detection.dots``."""

    return [
        (float(point[0]), float(point[1]))
        for point in detection.dots
        if len(point) >= 2
        and math.isfinite(float(point[0]))
        and math.isfinite(float(point[1]))
    ]


def _dots_to_cells_naive(detection: DotDetectionResult) -> GridResult:
    """Simple row/column bounding-box baseline without physical pitch recovery.

    This deliberately mirrors the textbook approach: cluster ``y`` values into
    rows, group the rows into text lines with a plain gap threshold, cluster
    ``x`` values into columns, and pair neighbouring columns into cells.  It
    has no line-pitch lattice, no blank-row recovery and no off-grid noise
    rejection, so it exists purely as the ablation baseline for the IEEE
    comparison against :func:`dots_to_cells` with ``use_physical_lattice=True``.
    """

    annotated_image = _as_color_copy(detection.debug_image)
    dots = _finite_dots(detection)
    if not dots:
        return GridResult(lines=[], annotated_image=annotated_image)

    avg_radius = float(detection.avg_radius) if detection.avg_radius else 0.0
    nearest = _median_nearest_distance(dots)
    if nearest is None or nearest <= 1e-9:
        radius = avg_radius if avg_radius > 0 else 1.0
        spacing = max(1.0, 3.2 * radius)
    else:
        spacing = max(1.0, nearest)
        if avg_radius > 0:
            spacing = max(spacing, 2.0 * avg_radius)
    dx = dy = spacing

    rows = _cluster_rows(dots, tolerance=max(1.0, 0.45 * spacing))
    if not rows:
        return GridResult(lines=[], annotated_image=annotated_image)

    # Plain gap threshold: rows closer than ~2 dot spacings belong to one line.
    line_groups: list[list[_Row]] = [[rows[0]]]
    for row in rows[1:]:
        if row.y - line_groups[-1][-1].y > 2.1 * spacing:
            line_groups.append([row])
        else:
            line_groups[-1].append(row)

    output_lines: list[list[str]] = []
    for line_rows in line_groups:
        top_y = min(row.y for row in line_rows)
        row_positions = [top_y + slot * dy for slot in range(_ROWS_PER_CELL)]
        line_points = [point for row in line_rows for point in row.points]
        columns = _cluster_columns(line_points, max(1.0, 0.6 * spacing))
        cells = _build_cells(columns, dx)
        cells.sort(key=lambda cell: cell.origin_x)

        line_bits: list[str] = []
        previous_origin: float | None = None
        for cell in cells:
            bits = _encode_cell(cell, row_positions, dx, dy)
            if bits == _SPACE_CELL:
                continue
            if previous_origin is not None:
                difference = cell.origin_x - previous_origin
                steps = max(1, int(round(difference / (_CELL_PITCH_RATIO * dx))))
                line_bits.extend([_SPACE_CELL] * max(0, steps - 1))
            line_bits.append(bits)
            _draw_cell_debug(
                annotated_image,
                cell.origin_x,
                top_y,
                dx,
                dy,
                avg_radius if avg_radius > 0 else 0.5 * spacing,
                bits,
            )
            previous_origin = cell.origin_x

        if line_bits:
            output_lines.append(line_bits)

    return GridResult(lines=output_lines, annotated_image=annotated_image)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def dots_to_cells(
    detection: DotDetectionResult, use_physical_lattice: bool = True
) -> GridResult:
    """Group detected ``(x, y)`` dots into horizontal lines of 6-bit cells.

    Args:
        detection: Output of :func:`src.m1_dot_detect.detect_dots`.
        use_physical_lattice: When ``True`` (default) reconstruct the page with
            the full physical Braille ratio lattice (2.4 mm intra-cell spacing,
            6.0 mm cell pitch, 10.0 mm line pitch) inferred from ``avg_radius``
            and the observed dot gaps.  This recovers sparse rows, blank dot
            rows, word spaces and off-grid noise rejection.  When ``False`` a
            simpler naive row/column bounding-box baseline is used instead
            (ablation mode for the IEEE study).
    """

    if not use_physical_lattice:
        return _dots_to_cells_naive(detection)

    annotated_image = _as_color_copy(detection.debug_image)
    dots = _finite_dots(detection)

    if not dots:
        return GridResult(lines=[], annotated_image=annotated_image)

    avg_radius = float(detection.avg_radius) if detection.avg_radius else 0.0
    # Nearest-neighbour distances size the dots from the data itself, so they
    # stay usable when ``avg_radius`` is underestimated (crescent bias).
    observed_radius = _nearest_neighbour_radius(dots)
    radius = avg_radius if avg_radius > 0 else observed_radius
    fallback_dy = max(1.0, radius / _DOT_RADIUS_TO_SPACING)

    # Use the larger of the reported and observed radius so that a biased
    # ``avg_radius`` can never make the row/column clustering too tight.
    row_tolerance = max(1.0, 1.10 * max(radius, observed_radius))
    rows = _cluster_rows(dots, row_tolerance)
    dy = _estimate_vertical_spacing(rows, fallback_dy)
    dy = max(1e-6, dy)

    row_lines = _assign_rows_to_lines(rows, dy)

    # First pass: cluster every line into columns.  Column pairing needs an
    # initial horizontal spacing, so it is done after all lines are known.
    line_columns: list[list[_Column]] = []
    line_top_y: list[float] = []
    for line_rows in row_lines:
        line_top_y.append(_fit_line_geometry(line_rows, dy))
        line_points = [
            point for row in line_rows for point in row.points
        ]
        line_columns.append(_cluster_columns(line_points, row_tolerance))

    # Braille's horizontal and vertical intra-cell dot spacings are physically
    # equal, so the robust vertical estimate is also the best initial dx.  A
    # later pass refines it from complete (two-column) cells when available.
    dx_hint = dy
    all_cells = [_build_cells(columns, dx_hint) for columns in line_columns]
    flat_cells = [cell for line in all_cells for cell in line]
    dx = _estimate_horizontal_spacing(flat_cells, dx_hint)

    # If pairing revealed a materially different dot spacing, re-pair with the
    # refined value.  This keeps the algorithm stable under modest perspective
    # or anisotropic image scaling.
    if abs(dx - dx_hint) > 0.12 * max(dx, dx_hint):
        all_cells = [_build_cells(columns, dx) for columns in line_columns]
        flat_cells = [cell for line in all_cells for cell in line]
        dx = _estimate_horizontal_spacing(flat_cells, dx_hint)
    dx = max(1e-6, dx)

    pitch = _refine_cell_pitch(all_cells, dx)

    paired_origins = [
        cell.columns[0].x for cell in flat_cells if cell.is_paired
    ]
    phase = _circular_phase(paired_origins, pitch) if paired_origins else None
    _resolve_lone_column_origins(all_cells, dx, pitch, phase)
    all_cells = [_merge_split_cells(cells, dx) for cells in all_cells]

    line_geometries = [
        (top_y, [top_y + slot * dy for slot in range(_ROWS_PER_CELL)], cells)
        for top_y, cells in zip(line_top_y, all_cells)
    ]

    output_lines: list[list[str]] = []
    for top_y, row_positions, cells in line_geometries:
        cells.sort(key=lambda cell: cell.origin_x)
        line_bits: list[str] = []
        previous_origin: float | None = None

        for cell in cells:
            bits = _encode_cell(cell, row_positions, dx, dy)
            if bits == _SPACE_CELL:
                # A cluster that contains no dot near a valid slot is a stray
                # false positive rather than a real Braille cell.
                continue

            if previous_origin is not None:
                difference = cell.origin_x - previous_origin
                steps = max(1, int(round(difference / pitch)))
                residual = abs(difference - steps * pitch)
                # Isolated dots that do not sit on the cell-pitch lattice are
                # rejected instead of creating an extra cell and false space.
                if (
                    residual > 0.45 * pitch
                    and not cell.is_paired
                    and len(cell.columns[0].points) == 1
                ):
                    continue

                # Normal Braille word separation occupies one blank cell, so
                # an origin jump of N pitches contributes N-1 spaces.
                line_bits.extend([_SPACE_CELL] * max(0, steps - 1))

            line_bits.append(bits)
            _draw_cell_debug(
                annotated_image,
                cell.origin_x,
                top_y,
                dx,
                dy,
                radius,
                bits,
            )
            previous_origin = cell.origin_x

        if line_bits:
            output_lines.append(line_bits)

    return GridResult(lines=output_lines, annotated_image=annotated_image)
