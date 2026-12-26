#!/usr/bin/env python3
"""Generate and verify deterministic embossed-style Braille sample pages.

The five PNGs in ``samples/`` are synthetic, deterministic fixtures used for
manual UI checks and demos.  Dots are rendered as raised embossed domes: each
physical dot is a bright highlight lobe paired with a dark shadow lobe on warm,
lightly textured paper.  This keeps module 1's highlight/shadow dipole pairing
meaningful instead of using flat black dots.

Physical geometry follows standard Braille proportions:

* intra-cell dot spacing: 2.4 mm  -> 40 px  (scale: 16.667 px/mm)
* horizontal cell pitch:  6.0 mm  -> 100 px (2.5 x dot spacing)
* vertical line pitch:   10.0 mm  -> 166.67 px (10/2.4 x dot spacing)
* dot radius: about 0.6 mm -> 10 px; highlight/shadow lobes: 6 px radius,
  offset 7 px (14 px apart, inside the 0.5-1.5 dot-diameter pairing window)

Usage (from the repository root, inside ``.venv``)::

    uv run python scripts/generate_samples.py
    uv run python scripts/generate_samples.py --verify

Without ``--verify`` the script regenerates all five PNGs and then runs the
verification gate.  With ``--verify`` it verifies the existing PNGs without
rewriting them.  Exits nonzero if any sample is missing or fails verification.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.m3_corrector import has_ngram_model  # noqa: E402
from src.m3_hindi_mapper import (  # noqa: E402
    ALPHABETIC_PUNCTUATION,
    ANUSVARA,
    CAPITAL_SIGN,
    CHANDRABINDU,
    CONSONANTS,
    DANDA,
    DIGITS,
    ENGLISH_LETTERS,
    HALANT,
    INDEPENDENT_VOWELS,
    MATRAS,
    NUMBER_SIGN,
    PUNCTUATION,
    SPACE,
    VISARGA,
)
from src.pipeline import run_pipeline  # noqa: E402

# ---------------------------------------------------------------------------
# Physical geometry and renderer defaults
# ---------------------------------------------------------------------------

DOT_SPACING_MM = 2.4
CELL_PITCH_MM = 6.0
LINE_PITCH_MM = 10.0

DOT_SPACING_PX = 40.0
CELL_PITCH_PX = DOT_SPACING_PX * CELL_PITCH_MM / DOT_SPACING_MM
LINE_PITCH_PX = DOT_SPACING_PX * LINE_PITCH_MM / DOT_SPACING_MM
DOT_RADIUS_PX = 10.0
PAGE_MARGIN_X_PX = 100.0
PAGE_MARGIN_Y_PX = 70.0

# Embossed dipole renderer: highlight/shadow lobe geometry.
HIGHLIGHT_RADIUS_PX = 6.0
LOBE_OFFSET_PX = 7.0
PAPER_LEVEL = 185.0
SHADOW_LEVEL = 45.0
HIGHLIGHT_LEVEL = 250.0
BLUR_SIGMA = 1.0

# Seed for the subtle paper fibre texture, independent of per-sample noise.
PAPER_TEXTURE_SEED = 2026
PAPER_TEXTURE_STRENGTH = 1.25


@dataclass(frozen=True)
class _LayoutDot:
    x: float
    y: float


@dataclass(frozen=True)
class SampleSpec:
    filename: str
    language: str
    ui_language: str
    expected_text: str
    description: str
    angle: float = 0.0
    noise: float = 0.0
    gradient: float = 0.0
    seed: int = 0
    light_angle_deg: float = 0.0
    dropped_dots: Mapping[tuple[int, int], frozenset[int]] = field(
        default_factory=dict
    )


# Sample definitions.  Keep phrases exact and deterministic.
SAMPLES: tuple[SampleSpec, ...] = (
    SampleSpec(
        filename="01_hindi_clean.png",
        language="hi",
        ui_language="Hindi (Bharati)",
        expected_text="हिन्दी में नमस्ते।",
        description=(
            "Clean Hindi Bharati page with matras, the न्द conjunct/halant, "
            "anusvara in में and a danda."
        ),
        seed=1,
    ),
    SampleSpec(
        filename="02_marathi_clean.png",
        language="mr",
        ui_language="Marathi (Bharati)",
        expected_text="माझे बाळ सुंदर आहे।",
        description=(
            "Clean Marathi Bharati page with ळ, matras, anusvara and a danda."
        ),
        seed=2,
    ),
    SampleSpec(
        filename="03_hindi_tilted.png",
        language="hi",
        ui_language="Hindi (Bharati)",
        expected_text="नमस्ते भारत",
        description=(
            "Hindi page with 2.5 degree skew, gentle illumination gradient "
            "and sensor noise for deskew/dipole/lattice recovery."
        ),
        angle=2.5,
        noise=2.5,
        gradient=12.0,
        seed=7,
        light_angle_deg=0.0,
    ),
    SampleSpec(
        filename="04_hindi_1bit_demo.png",
        language="hi",
        ui_language="Hindi (Bharati)",
        expected_text="मिट्टी सुंदर है।",
        description=(
            "Hindi 1-bit demo: dot 4 is dropped from both ट cells in मिट्टी, "
            "turning 011111 into unknown 011011 twice.  Rules cannot resolve "
            "the Hamming-1 tie; Safe (1A) with src/data/ngram_hi.json.gz "
            "restores मिट्टी सुंदर है। exactly."
        ),
        # Cells 3 and 4 are the two ट cells (011111).
        # Dropping dot 4 from each gives 011011 (not a valid Hindi cell).
        dropped_dots={
            (0, 3): frozenset({4}),
            (0, 4): frozenset({4}),
        },
        seed=3,
    ),
    SampleSpec(
        filename="05_english_grade1.png",
        language="en",
        ui_language="English (Grade 1)",
        expected_text="braille ocr demo",
        description=(
            "Clean uncontracted English Grade 1 page with three lowercase words."
        ),
        seed=5,
    ),
)

# ---------------------------------------------------------------------------
# Text -> 6-bit Braille cell encoding
# ---------------------------------------------------------------------------

_HINDI_REVERSE_CONSONANTS = {value: cell for cell, value in CONSONANTS.items()}
_HINDI_REVERSE_INDEPENDENT = {
    value: cell for cell, value in INDEPENDENT_VOWELS.items()
}
_HINDI_REVERSE_MATRAS = {value: cell for cell, value in MATRAS.items()}
_HINDI_REVERSE_PUNCTUATION = {
    value: cell for cell, value in PUNCTUATION.items()
}
_ENGLISH_REVERSE_LETTERS = {
    value: cell for cell, value in ENGLISH_LETTERS.items()
}
_ENGLISH_REVERSE_PUNCTUATION = {
    value: cell for cell, value in ALPHABETIC_PUNCTUATION.items()
}
_REVERSE_DIGITS = {value: cell for cell, value in DIGITS.items()}


def encode_hindi_text(text: str) -> list[str]:
    """Encode Hindi/Marathi Devanagari text into one line of 6-bit cells."""

    cells: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        # Bharati Braille prefixes the halant before the consonant it halves:
        # print "स् + त" becomes Braille [⠈, स, त].
        if (
            char in _HINDI_REVERSE_CONSONANTS
            and index + 1 < len(text)
            and text[index + 1] == "\u094d"
        ):
            cells.append(HALANT)
            cells.append(_HINDI_REVERSE_CONSONANTS[char])
            index += 2
            continue
        if char == " ":
            cells.append(SPACE)
        elif char in _HINDI_REVERSE_CONSONANTS:
            cells.append(_HINDI_REVERSE_CONSONANTS[char])
        elif char in _HINDI_REVERSE_MATRAS:
            cells.append(_HINDI_REVERSE_MATRAS[char])
        elif char in _HINDI_REVERSE_INDEPENDENT:
            cells.append(_HINDI_REVERSE_INDEPENDENT[char])
        elif char == "\u094d":  # halant / virama
            cells.append(HALANT)
        elif char == "ं":
            cells.append(ANUSVARA)
        elif char == "ँ":
            cells.append(CHANDRABINDU)
        elif char == "ः":
            cells.append(VISARGA)
        elif char == "।":
            cells.append(DANDA)
        elif char in _HINDI_REVERSE_PUNCTUATION:
            cells.append(_HINDI_REVERSE_PUNCTUATION[char])
        else:
            raise ValueError(f"Cannot encode Hindi character {char!r} in {text!r}")
        index += 1
    return cells


def encode_english_text(text: str) -> list[str]:
    """Encode English Grade 1 text into one line of 6-bit cells."""

    cells: list[str] = []
    numeric_run = False
    for char in text:
        if char == " ":
            cells.append(SPACE)
            numeric_run = False
        elif char.isdigit():
            if not numeric_run:
                cells.append(NUMBER_SIGN)
                numeric_run = True
            cells.append(_REVERSE_DIGITS[char])
        elif char.isalpha() and char.lower() in _ENGLISH_REVERSE_LETTERS:
            numeric_run = False
            if char.isupper():
                cells.append(CAPITAL_SIGN)
            cells.append(_ENGLISH_REVERSE_LETTERS[char.lower()])
        elif char in _ENGLISH_REVERSE_PUNCTUATION:
            numeric_run = False
            cells.append(_ENGLISH_REVERSE_PUNCTUATION[char])
        else:
            raise ValueError(
                f"Cannot encode English Grade 1 character {char!r} in {text!r}"
            )
    return cells


def encode_sample_line(spec: SampleSpec) -> list[str]:
    """Return the target 6-bit cell line for *spec* before dropped dots."""

    if spec.language in ("hi", "mr"):
        return encode_hindi_text(spec.expected_text)
    if spec.language == "en":
        return encode_english_text(spec.expected_text)
    if spec.language == "ru":
        raise ValueError("Russian sample text is not defined in this set")
    raise ValueError(f"Unsupported sample language: {spec.language!r}")


# ---------------------------------------------------------------------------
# Embossed-style rendering
# ---------------------------------------------------------------------------


def _layout_dots(
    lines: Iterable[Iterable[str]],
    *,
    spacing: float = DOT_SPACING_PX,
    dropped_dots: Mapping[tuple[int, int], frozenset[int]] | None = None,
) -> list[_LayoutDot]:
    """Lay out physical dot centres relative to the first cell's origin."""

    cell_pitch = spacing * CELL_PITCH_MM / DOT_SPACING_MM
    line_pitch = spacing * LINE_PITCH_MM / DOT_SPACING_MM
    drops = dropped_dots or {}
    dots: list[_LayoutDot] = []
    for line_index, line in enumerate(lines):
        line_y = line_index * line_pitch
        for token_index, bits in enumerate(line):
            if bits == SPACE:
                continue
            if len(bits) != 6 or any(bit not in "01" for bit in bits):
                raise ValueError(f"Invalid 6-bit Braille cell: {bits!r}")
            cell_x = token_index * cell_pitch
            omitted = drops.get((line_index, token_index), frozenset())
            for bit_index, bit in enumerate(bits):
                if bit != "1":
                    continue
                dot_number = bit_index + 1
                if dot_number in omitted:
                    continue
                column, row = divmod(bit_index, 3)
                dots.append(
                    _LayoutDot(
                        x=cell_x + column * spacing,
                        y=line_y + row * spacing,
                    )
                )
    return dots


def _add_paper_texture(
    canvas: np.ndarray,
    *,
    seed: int,
) -> None:
    """Add subtle low-frequency paper mottling and fine grain in place."""

    height, width = canvas.shape[:2]
    rng = np.random.default_rng(PAPER_TEXTURE_SEED + seed)
    coarse_h = max(2, height // 48 + 2)
    coarse_w = max(2, width // 48 + 2)
    coarse = rng.normal(
        0.0, PAPER_TEXTURE_STRENGTH, (coarse_h, coarse_w)
    ).astype(np.float32)
    coarse = cv2.resize(
        coarse, (width, height), interpolation=cv2.INTER_CUBIC
    )
    canvas += coarse
    canvas += rng.normal(
        0.0, PAPER_TEXTURE_STRENGTH * 0.35, (height, width)
    ).astype(np.float32)


def _colourise_paper(gray: np.ndarray) -> np.ndarray:
    """Turn a grayscale embossed canvas into warm sepia-toned BGR paper."""

    base = np.clip(gray, 0.0, 255.0)
    blue = np.clip(base * 0.88, 0.0, 255.0).astype(np.uint8)
    green = np.clip(base * 0.98, 0.0, 255.0).astype(np.uint8)
    red = np.clip(base * 1.02, 0.0, 255.0).astype(np.uint8)
    return cv2.merge([blue, green, red])


def render_embossed_page(
    path: Path,
    lines: list[list[str]],
    *,
    angle: float = 0.0,
    noise: float = 0.0,
    gradient: float = 0.0,
    seed: int = 0,
    light_angle_deg: float = 0.0,
    dropped_dots: Mapping[tuple[int, int], frozenset[int]] | None = None,
) -> Path:
    """Render a deterministic embossed-style Braille page as a PNG."""

    spacing = DOT_SPACING_PX
    radius = DOT_RADIUS_PX
    full_dots = _layout_dots(lines, spacing=spacing)
    dots = _layout_dots(
        lines,
        spacing=spacing,
        dropped_dots=dropped_dots,
    )

    if not full_dots:
        raise ValueError("A sample page must contain at least one Braille dot")
    min_x = min(dot.x for dot in full_dots)
    max_x = max(dot.x for dot in full_dots)
    min_y = min(dot.y for dot in full_dots)
    max_y = max(dot.y for dot in full_dots)
    content_width = max_x - min_x
    content_height = max_y - min_y

    radians = abs(math.radians(angle))
    rotated_width = (
        content_width * math.cos(radians)
        + content_height * math.sin(radians)
    )
    rotated_height = (
        content_width * math.sin(radians)
        + content_height * math.cos(radians)
    )
    width = int(
        math.ceil(
            max(
                520.0,
                rotated_width + 4.0 * radius + 2.0 * PAGE_MARGIN_X_PX,
            )
        )
    )
    height = int(
        math.ceil(
            max(
                220.0,
                rotated_height + 4.0 * radius + 2.0 * PAGE_MARGIN_Y_PX,
            )
        )
    )

    canvas = np.full((height, width), PAPER_LEVEL, dtype=np.float32)
    _add_paper_texture(canvas, seed=seed)

    if gradient:
        ramp = np.linspace(0.0, gradient, width, dtype=np.float32)
        canvas += ramp[np.newaxis, :]

    # Centre the unrotated content so rotation about the canvas centre keeps
    # every dot comfortably inside the paper margin.
    dx = (width - 1) / 2.0 - (min_x + max_x) / 2.0
    dy = (height - 1) / 2.0 - (min_y + max_y) / 2.0
    points = [(dot.x + dx, dot.y + dy) for dot in dots]
    if angle:
        centre = ((width - 1) / 2.0, (height - 1) / 2.0)
        matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
        array = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        rotated = cv2.transform(array, matrix).reshape(-1, 2)
        points = [(float(x), float(y)) for x, y in rotated]

    theta = math.radians(light_angle_deg)
    axis_x = math.cos(theta)
    axis_y = math.sin(theta)
    lobe_radius = int(round(HIGHLIGHT_RADIUS_PX))

    for x, y in points:
        highlight = (
            int(round(x - axis_x * LOBE_OFFSET_PX)),
            int(round(y - axis_y * LOBE_OFFSET_PX)),
        )
        shadow = (
            int(round(x + axis_x * LOBE_OFFSET_PX)),
            int(round(y + axis_y * LOBE_OFFSET_PX)),
        )
        cv2.circle(
            canvas,
            shadow,
            lobe_radius,
            float(SHADOW_LEVEL),
            -1,
            lineType=cv2.LINE_AA,
        )
        cv2.circle(
            canvas,
            highlight,
            lobe_radius,
            float(HIGHLIGHT_LEVEL),
            -1,
            lineType=cv2.LINE_AA,
        )

    if BLUR_SIGMA > 0.0:
        canvas = cv2.GaussianBlur(
            canvas, (0, 0), sigmaX=BLUR_SIGMA, sigmaY=BLUR_SIGMA
        )

    if noise > 0.0:
        rng = np.random.default_rng(seed)
        canvas += rng.normal(0.0, noise, canvas.shape).astype(np.float32)

    image = _colourise_paper(canvas)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Failed to encode sample image: {path}")
    path.write_bytes(buffer.tobytes())
    return path


# ---------------------------------------------------------------------------
# Generation and verification
# ---------------------------------------------------------------------------


def _sample_line_with_validation(spec: SampleSpec) -> list[str]:
    cells = encode_sample_line(spec)
    if spec.filename == "04_hindi_1bit_demo.png":
        if len(cells) <= 4 or cells[3] != "011111" or cells[4] != "011111":
            raise ValueError(
                "04_hindi_1bit_demo.png drop plan expects cells[3] and "
                f"cells[4] to be 011111; got {cells[2:5]!r}"
            )
        # Make sure the drops really produce the documented unknown cell.
        dropped = cells[3]
        if len(dropped) != 6:
            raise ValueError("Malformed demo cell")
        for token in (3, 4):
            source = cells[token]
            target = source[:3] + "0" + source[4:]
            if target != "011011":
                raise ValueError(
                    f"Unexpected dropped cell {target!r} at token {token}"
                )
    return cells


def generate_samples(output_dir: Path) -> None:
    """Write all five sample PNGs to *output_dir*."""

    output_dir.mkdir(parents=True, exist_ok=True)
    for spec in SAMPLES:
        cells = _sample_line_with_validation(spec)
        render_embossed_page(
            output_dir / spec.filename,
            [cells],
            angle=spec.angle,
            noise=spec.noise,
            gradient=spec.gradient,
            seed=spec.seed,
            light_angle_deg=spec.light_angle_deg,
            dropped_dots=spec.dropped_dots,
        )
        print(f"Generated {output_dir / spec.filename}")


def _run_ocr(path: Path, **kwargs: object):
    """Run the real OCR pipeline with ``skip_tts=True``."""

    dots, grid, translation, _wav = run_pipeline(
        path,
        skip_tts=True,
        **kwargs,
    )
    return dots, grid, translation


def _format_result(result: object) -> str:
    text = getattr(result, "hindi_text", "")
    unknown = getattr(result, "unknown_cells", [])
    if unknown:
        return f"{text!r} unknown={unknown!r}"
    return repr(text)


def verify_samples(output_dir: Path) -> bool:
    """Run the mandatory real-pipeline verification gate on sample PNGs."""

    print("\nVerification gate (real run_pipeline, skip_tts=True)")
    all_ok = True
    rows: list[tuple[str, str, str, str, str]] = []

    expected_files = {spec.filename for spec in SAMPLES}
    existing_files = {path.name for path in output_dir.glob("*.png")}
    missing = sorted(expected_files - existing_files)
    unexpected = sorted(existing_files - expected_files)
    if missing:
        print(f"ERROR: missing sample PNGs: {', '.join(missing)}")
        all_ok = False
    if unexpected:
        print(
            "ERROR: unexpected PNG(s) in samples directory: "
            + ", ".join(unexpected)
        )
        all_ok = False

    for spec in SAMPLES:
        path = output_dir / spec.filename
        if not path.is_file():
            rows.append(
                (
                    spec.filename,
                    spec.language,
                    spec.expected_text,
                    "<missing>",
                    "FAIL",
                )
            )
            continue

        try:
            _dots, _grid, translation = _run_ocr(path, language=spec.language)
            actual = translation.hindi_text
            exact = actual == spec.expected_text and not translation.unknown_cells
            ok = exact
            notes: list[str] = []

            # 04 must also fail/contain unknown cells with correction disabled.
            if spec.filename == "04_hindi_1bit_demo.png":
                off_dots, off_grid, off_translation = _run_ocr(
                    path,
                    language=spec.language,
                    enable_correction=False,
                    correction_mode="safe",
                )
                del off_dots, off_grid
                off_fails = (
                    off_translation.hindi_text != spec.expected_text
                    or bool(off_translation.unknown_cells)
                )
                if not off_fails:
                    ok = False
                    notes.append(
                        "FAIL: enable_correction=False unexpectedly decoded "
                        "exact text"
                    )
                else:
                    notes.append(
                        "correction OFF -> "
                        f"{_format_result(off_translation)}"
                    )
                if has_ngram_model("hi"):
                    _rules_dots, _rules_grid, rules_translation = _run_ocr(
                        path,
                        language=spec.language,
                        enable_correction=True,
                        correction_mode="rules",
                    )
                    notes.append(
                        "correction rules -> "
                        f"{_format_result(rules_translation)}"
                    )
                    if rules_translation.hindi_text == spec.expected_text:
                        notes.append(
                            "(rules also recovered; tie is not visible)"
                        )
                else:
                    notes.append(
                        "ngram_hi.json.gz absent; Safe cannot resolve the "
                        "2-neighbour tie"
                    )
                    ok = False

            # 03 is probed under both ablations; report any visible difference.
            if spec.filename == "03_hindi_tilted.png":
                for label, kwargs in (
                    (
                        "dipole OFF",
                        {"use_dipole_pairing": False},
                    ),
                    (
                        "lattice OFF",
                        {"use_physical_lattice": False},
                    ),
                ):
                    _a_dots, _a_grid, ablation = _run_ocr(
                        path,
                        language=spec.language,
                        **kwargs,
                    )
                    differs = (
                        ablation.hindi_text != spec.expected_text
                        or bool(ablation.unknown_cells)
                    )
                    notes.append(
                        f"{label} -> {_format_result(ablation)}"
                        + (" (DIFFERS)" if differs else " (same)")
                    )

            status = "OK" if ok else "FAIL"
            if not ok:
                all_ok = False
            rows.append(
                (
                    spec.filename,
                    spec.language,
                    spec.expected_text,
                    actual,
                    status,
                )
            )
            if notes:
                for note in notes:
                    print(f"  [{spec.filename}] {note}")
            if not exact:
                print(
                    f"  [{spec.filename}] unknown_cells="
                    f"{translation.unknown_cells!r}"
                )
        except Exception as exc:  # noqa: BLE001 - report gate failures clearly
            all_ok = False
            rows.append(
                (
                    spec.filename,
                    spec.language,
                    spec.expected_text,
                    f"<error: {exc}>",
                    "FAIL",
                )
            )

    print("\nResults table")
    header = ("filename", "language", "expected text", "actual decoded text", "status")
    widths = [
        max(len(header[index]), *(len(row[index]) for row in rows))
        for index in range(5)
    ]
    print(
        " | ".join(header[i].ljust(widths[i]) for i in range(5))
    )
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(row[i].ljust(widths[i]) for i in range(5)))
    print(f"\nVerification: {'PASS' if all_ok else 'FAIL'}")
    return all_ok


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate and verify deterministic embossed-style Braille sample PNGs."
        )
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify existing samples/*.png without regenerating them.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = REPO_ROOT / "samples"

    if not args.verify:
        generate_samples(output_dir)
    else:
        print(f"Verifying existing samples in {output_dir}")

    return 0 if verify_samples(output_dir) else 1


if __name__ == "__main__":
    raise SystemExit(main())
