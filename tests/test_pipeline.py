from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import src.pipeline as pipeline
from src.contracts import (
    DotDetectionResult,
    GridResult,
    TranslationResult,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _write_blank_image(path: Path) -> Path:
    """Write a small blank page so the real m1/m2/m3 stack can run."""

    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((80, 120), 255, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)
    return path


# ---------------------------------------------------------------------------
# run_pipeline contract
# ---------------------------------------------------------------------------


def test_run_pipeline_returns_exact_four_tuple(tmp_path: Path) -> None:
    image_path = _write_blank_image(tmp_path / "page.png")

    result = pipeline.run_pipeline(image_path)

    assert isinstance(result, tuple)
    assert len(result) == 4

    dots, grid, text, wav = result
    assert isinstance(dots, DotDetectionResult)
    assert isinstance(grid, GridResult)
    assert isinstance(text, TranslationResult)
    assert wav is None


def test_run_pipeline_accepts_string_paths(tmp_path: Path) -> None:
    image_path = _write_blank_image(tmp_path / "page.png")

    dots, grid, text, wav = pipeline.run_pipeline(str(image_path))

    assert isinstance(dots, DotDetectionResult)
    assert isinstance(grid, GridResult)
    assert isinstance(text, TranslationResult)
    assert wav is None


# ---------------------------------------------------------------------------
# run_pipeline_timed
# ---------------------------------------------------------------------------


def test_run_pipeline_timed_returns_all_four_non_negative_floats(tmp_path: Path) -> None:
    image_path = _write_blank_image(tmp_path / "page.png")

    (results, timings) = pipeline.run_pipeline_timed(image_path)

    assert len(results) == 4
    assert set(timings) == {
        "m1_ms",
        "m2_ms",
        "m3_ms",
        "total_ms",
    }
    for name, value in timings.items():
        assert isinstance(value, float), f"{name} must be a float, got {type(value)}"
        assert value >= 0.0, f"{name} must be non-negative, got {value}"
    assert timings["total_ms"] >= timings["m3_ms"]


def test_run_pipeline_delegates_to_timed_helper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = _write_blank_image(tmp_path / "page.png")

    dots = DotDetectionResult(
        dots=[], avg_radius=0.0, debug_image=np.zeros((2, 2, 3), dtype=np.uint8)
    )
    grid = GridResult(lines=[], annotated_image=np.zeros((2, 2, 3), dtype=np.uint8))
    text = TranslationResult(hindi_text="")
    expected = (dots, grid, text, None)
    observed: dict[str, object] = {}

    def fake_timed(
        image_path: Path,
        use_dipole_pairing: bool = True,
        use_physical_lattice: bool = True,
        enable_correction: bool = True,
        language: str = "hi",
    ) -> tuple[
        tuple[DotDetectionResult, GridResult, TranslationResult, Path | None],
        dict[str, float],
    ]:
        observed["args"] = (Path(image_path),)
        observed["flags"] = (
            use_dipole_pairing,
            use_physical_lattice,
            enable_correction,
        )
        observed["language"] = language
        return expected, {
            "m1_ms": 1.0,
            "m2_ms": 2.0,
            "m3_ms": 3.0,
            "total_ms": 10.0,
        }

    monkeypatch.setattr(pipeline, "run_pipeline_timed", fake_timed)

    result = pipeline.run_pipeline(
        image_path,
        use_dipole_pairing=False,
        use_physical_lattice=False,
        enable_correction=False,
        language="en",
    )

    assert result is expected
    assert observed["args"] == (image_path,)
    assert observed["flags"] == (False, False, False)
    assert observed["language"] == "en"


# ---------------------------------------------------------------------------
# Validation and error handling
# ---------------------------------------------------------------------------


def test_missing_image_raises_file_not_found(tmp_path: Path) -> None:
    missing_image = tmp_path / "does-not-exist.png"

    with pytest.raises(FileNotFoundError, match="Braille image"):
        pipeline.run_pipeline(missing_image)

    with pytest.raises(FileNotFoundError, match="Braille image"):
        pipeline.run_pipeline_timed(missing_image)


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


def test_run_pipeline_wires_stages_in_contract_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = _write_blank_image(tmp_path / "page.png")

    dots = DotDetectionResult(
        dots=[], avg_radius=0.0, debug_image=np.zeros((4, 4, 3), dtype=np.uint8)
    )
    grid = GridResult(
        lines=[["100000", "000000"]],
        annotated_image=np.zeros((4, 4, 3), dtype=np.uint8),
    )
    text = TranslationResult(hindi_text="क", unknown_cells=["111111"])
    calls: list[tuple[object, ...]] = []

    def fake_detect_dots(
        path: Path, use_dipole_pairing: bool = True
    ) -> DotDetectionResult:
        calls.append(("m1", Path(path), use_dipole_pairing))
        return dots

    def fake_dots_to_cells(
        detection: DotDetectionResult, use_physical_lattice: bool = True
    ) -> GridResult:
        calls.append(("m2", detection, use_physical_lattice))
        return grid

    def fake_bits_to_hindi(
        grid_result: GridResult,
        enable_correction: bool = True,
        language: str = "hi",
    ) -> TranslationResult:
        calls.append(("m3", grid_result, enable_correction, language))
        return text

    monkeypatch.setattr(pipeline, "detect_dots", fake_detect_dots)
    monkeypatch.setattr(pipeline, "dots_to_cells", fake_dots_to_cells)
    monkeypatch.setattr(pipeline, "bits_to_hindi", fake_bits_to_hindi)

    result = pipeline.run_pipeline(
        image_path,
        use_dipole_pairing=False,
        use_physical_lattice=False,
        enable_correction=False,
        language="ru",
    )

    assert [call[0] for call in calls] == ["m1", "m2", "m3"]
    assert calls[0][1] == image_path
    assert calls[0][2] is False
    assert calls[1][1] is dots
    assert calls[1][2] is False
    assert calls[2][1] is grid
    assert calls[2][2] is False
    assert calls[2][3] == "ru"

    assert result[0] is dots
    assert result[1] is grid
    assert result[2] is text
    assert result[3] is None


# ---------------------------------------------------------------------------
# End-to-end synthetic embossed pages (m1 -> m2 -> m3)
# ---------------------------------------------------------------------------

SPACE = "000000"
_DOT_SPACING = 20.0
_DOT_RADIUS = 6.0
_MARGIN = 60.0


def _cell(*dots: int) -> str:
    """Build a 6-bit cell from standard Braille dot numbers (1-6)."""

    bits = ["0"] * 6
    for dot in dots:
        bits[dot - 1] = "1"
    return "".join(bits)


def _layout_dots(
    lines: list[list[str]],
    *,
    spacing: float = _DOT_SPACING,
    margin: float = _MARGIN,
) -> list[tuple[float, float]]:
    """Return the physical dot centres for a page of 6-bit cells."""

    cell_pitch = 2.5 * spacing
    line_pitch = (10.0 / 2.4) * spacing
    dots: list[tuple[float, float]] = []
    for line_index, line in enumerate(lines):
        line_y = margin + line_index * line_pitch
        for token_index, bits in enumerate(line):
            if bits == SPACE:
                continue
            cell_x = margin + token_index * cell_pitch
            for bit_index, bit in enumerate(bits):
                if bit != "1":
                    continue
                column, row = divmod(bit_index, 3)
                dots.append(
                    (cell_x + column * spacing, line_y + row * spacing)
                )
    return dots


def _render_braille_page(
    path: Path,
    lines: list[list[str]],
    *,
    angle: float = 0.0,
    noise: float = 0.0,
    gradient: float = 0.0,
    seed: int = 0,
    drop: tuple[float, float] | None = None,
) -> Path:
    """Render a deterministic synthetic Braille page and save it as PNG."""

    radius = _DOT_RADIUS
    spacing = _DOT_SPACING
    dots = _layout_dots(lines, spacing=spacing)
    if drop is not None:
        dots = [
            point
            for point in dots
            if (point[0] - drop[0]) ** 2 + (point[1] - drop[1]) ** 2 > 1.0
        ]

    content_right = max((x for x, _ in dots), default=0.0)
    content_bottom = max((y for _, y in dots), default=0.0)
    width = int(max(440, content_right + 4.0 * radius + 20.0))
    height = int(max(340, content_bottom + 4.0 * radius + 20.0))

    background = 235.0
    canvas = np.full((height, width), background, dtype=np.float32)
    if gradient:
        ramp = np.linspace(0.0, gradient, width, dtype=np.float32)
        canvas += ramp[np.newaxis, :]

    for x, y in dots:
        cv2.circle(
            canvas,
            (int(round(x)), int(round(y))),
            int(round(radius)),
            45.0,
            -1,
            lineType=cv2.LINE_AA,
        )

    canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=1.0, sigmaY=1.0)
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
            borderValue=background,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".png", canvas)
    assert ok, "failed to encode synthetic Braille page"
    path.write_bytes(buffer.tobytes())
    return path


_NAMASTE = [
    _cell(1, 3, 4, 5), _cell(1, 3, 4), _cell(4), _cell(2, 3, 4),
    _cell(2, 3, 4, 5), _cell(1, 5),
]
_BHARAT = [_cell(4, 5), _cell(3, 4, 5), _cell(1, 2, 3, 5), _cell(2, 3, 4, 5)]
_HINDI = [
    _cell(1, 2, 5), _cell(2, 4), _cell(4), _cell(1, 3, 4, 5),
    _cell(1, 4, 5), _cell(3, 5),
]
_AMAR = [_cell(1), _cell(1, 3, 4), _cell(1, 2, 3, 5)]
_KITAB = [
    _cell(1, 3), _cell(2, 4), _cell(2, 3, 4, 5), _cell(3, 4, 5), _cell(1, 2),
]
_KOYAL = [_cell(1, 3), _cell(1, 3, 5), _cell(1, 3, 4, 5, 6), _cell(1, 2, 3)]


@pytest.mark.parametrize(
    ("page", "expected_text", "render_options"),
    [
        (
            [_NAMASTE + [SPACE] + _BHARAT],
            "नमस्ते भारत",
            {"angle": 3.0, "noise": 4.0, "gradient": 15.0, "seed": 9},
        ),
        (
            [_HINDI + [SPACE] + _AMAR + [SPACE] + _KITAB + [SPACE] + _KOYAL],
            "हिन्दी अमर किताब कोयल",
            {"angle": -3.0, "noise": 3.0, "gradient": 20.0, "seed": 4},
        ),
    ],
)
def test_pipeline_decodes_synthetic_embossed_pages(
    tmp_path: Path,
    page: list[list[str]],
    expected_text: str,
    render_options: dict[str, object],
) -> None:
    image_path = _render_braille_page(
        tmp_path / "embossed.png", page, **render_options
    )

    dots, grid, text, wav = pipeline.run_pipeline(image_path)

    assert dots.dots
    assert grid.lines == page
    assert text.hindi_text == expected_text
    assert text.unknown_cells == []
    assert wav is None


def test_pipeline_recovers_one_bit_shadow_dropped_cell(tmp_path: Path) -> None:
    # क (dots 1+3) loses dot 1, so its cell becomes the bare candrabindu ⠄.
    page = [[_cell(1, 3), _cell(1, 3, 4), _cell(1, 2, 3)]]
    image_path = _render_braille_page(
        tmp_path / "shadow-drop.png", page, drop=(_MARGIN, _MARGIN)
    )

    dots, grid, text, wav = pipeline.run_pipeline(image_path)

    assert grid.lines == [[_cell(3), _cell(1, 3, 4), _cell(1, 2, 3)]]
    assert text.hindi_text == "कमल"
    assert text.unknown_cells == []
    assert wav is None

    # The ablation path must decode the corrupted cell literally.
    baseline = pipeline.bits_to_hindi(grid, enable_correction=False)
    assert baseline.hindi_text == "ँमल"


def test_pipeline_baseline_toggles_decode_clean_page(tmp_path: Path) -> None:
    page = [[_cell(1, 3), _cell(1, 3, 4), _cell(1, 2, 3)]]
    image_path = _render_braille_page(tmp_path / "baseline.png", page)

    detection = pipeline.detect_dots(image_path, use_dipole_pairing=False)
    grid = pipeline.dots_to_cells(detection, use_physical_lattice=False)
    text = pipeline.bits_to_hindi(grid, enable_correction=False)

    assert grid.lines == page
    assert text.hindi_text == "कमल"
    assert text.unknown_cells == []


# ---------------------------------------------------------------------------
# Pluggable language tables through the pipeline
# ---------------------------------------------------------------------------


def test_pipeline_decodes_english_grade1_page(tmp_path: Path) -> None:
    page = [
        [
            _cell(6),  # capital indicator
            _cell(1, 2, 5),  # h
            _cell(1, 5),  # e
            _cell(1, 2, 3),  # l
            _cell(1, 2, 3),  # l
            _cell(1, 3, 5),  # o
        ]
    ]
    image_path = _render_braille_page(tmp_path / "english.png", page)

    dots, grid, text, wav = pipeline.run_pipeline(image_path, language="en")

    assert dots.dots
    assert grid.lines == page
    assert text.hindi_text == "Hello"
    assert text.unknown_cells == []
    assert wav is None


def test_pipeline_decodes_russian_grade1_page(tmp_path: Path) -> None:
    page = [
        [
            _cell(6),  # capital indicator
            _cell(1, 2, 3, 4),  # п
            _cell(1, 2, 3, 5),  # р
            _cell(2, 4),  # и
            _cell(2, 4, 5, 6),  # в
            _cell(1, 5),  # е
            _cell(2, 3, 4, 5),  # т
        ]
    ]
    image_path = _render_braille_page(tmp_path / "russian.png", page)

    dots, grid, text, wav = pipeline.run_pipeline(image_path, language="ru")

    assert dots.dots
    assert grid.lines == page
    assert text.hindi_text == "Привет"
    assert text.unknown_cells == []
    assert wav is None


def test_pipeline_decodes_english_numbers(tmp_path: Path) -> None:
    page = [[_cell(3, 4, 5, 6), _cell(1), _cell(1, 2), _cell(1, 4)]]
    image_path = _render_braille_page(tmp_path / "numbers.png", page)

    _, grid, text, wav = pipeline.run_pipeline(image_path, language="en")

    assert grid.lines == page
    assert text.hindi_text == "123"
    assert wav is None


def test_pipeline_bits_to_hindi_accepts_custom_table() -> None:
    grid = GridResult(
        lines=[[_cell(1), _cell(1, 2), SPACE, _cell(1, 4)]],
        annotated_image=np.zeros((2, 2, 3), dtype=np.uint8),
    )

    result = pipeline.bits_to_hindi(
        grid,
        custom_table={_cell(1): "A", _cell(1, 2): "B", _cell(1, 4): "C"},
    )

    assert result.hindi_text == "AB C"
    assert result.unknown_cells == []


def test_pipeline_rejects_unsupported_language(tmp_path: Path) -> None:
    page = [[_cell(1, 3)]]
    image_path = _render_braille_page(tmp_path / "bad-language.png", page)

    with pytest.raises(ValueError, match="Unsupported language"):
        pipeline.run_pipeline(image_path, language="fr")


# ---------------------------------------------------------------------------
# Correction-mode forwarding
# ---------------------------------------------------------------------------


def test_correction_mode_is_forwarded_to_m3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = _write_blank_image(tmp_path / "page.png")
    observed: list[str] = []

    def fake_bits_to_hindi(
        grid_result: GridResult,
        enable_correction: bool = True,
        language: str = "hi",
        correction_mode: str = "safe",
    ) -> TranslationResult:
        observed.append(correction_mode)
        return TranslationResult(hindi_text="")

    monkeypatch.setattr(pipeline, "bits_to_hindi", fake_bits_to_hindi)

    pipeline.run_ocr_timed(image_path, correction_mode="rules")
    pipeline.run_pipeline_timed(image_path, correction_mode="safe")
    pipeline.run_pipeline(image_path, correction_mode="safe")

    assert observed == ["rules", "safe", "safe"]


def test_pipeline_rejects_removed_full_correction_mode(tmp_path: Path) -> None:
    image_path = _write_blank_image(tmp_path / "page.png")

    with pytest.raises(ValueError, match="Unsupported correction mode"):
        pipeline.run_ocr_timed(image_path, correction_mode="full")


# ---------------------------------------------------------------------------
# Headless UI import
# ---------------------------------------------------------------------------


def test_m4_ui_imports_headlessly_without_opening_a_window() -> None:
    code = (
        "import tkinter\n"
        "import src.m4_ui as ui\n"
        "assert callable(ui.launch_app)\n"
        "assert tkinter._default_root is None, 'importing must not create a Tk root'\n"
        "print(ui.__name__)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "src.m4_ui" in completed.stdout


def test_m4_ui_preview_recovers_after_clearing_image() -> None:
    """Regression: clearing a preview must not leave a dead Tk image name."""

    import gc
    import tkinter as tk
    from types import SimpleNamespace

    ctk = pytest.importorskip("customtkinter")
    import src.m4_ui as ui

    try:
        root = ctk.CTk()
    except tk.TclError as exc:
        pytest.skip(f"no GUI display available: {exc}")

    root.withdraw()
    try:
        label = ctk.CTkLabel(root, text="No image loaded")
        label.pack()
        fake_app = SimpleNamespace(
            preview_labels={"Dot Detection": label},
            _preview_images={},
        )
        image = np.zeros((40, 60, 3), dtype=np.uint8)

        ui.BrailleApp._set_preview(fake_app, "Dot Detection", image)
        gc.collect()
        ui.BrailleApp._set_preview(fake_app, "Dot Detection", None)
        gc.collect()

        assert label._label.cget("image") == ""

        ui.BrailleApp._set_preview(fake_app, "Dot Detection", image)
        gc.collect()
        assert "Dot Detection" in fake_app._preview_images
        assert label._label.cget("image") != ""
    finally:
        root.destroy()
