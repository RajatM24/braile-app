"""End-to-end orchestration for the Hindi Bharati Braille project.

The public entry point is :func:`run_pipeline`.  It chains the three OCR
stages:

``m1_dot_detect`` -> ``m2_grid_cells`` -> ``m3_hindi_mapper``

The decoder language is selectable through ``language=``: ``"hi"`` (default
Bharati Hindi), ``"mr"`` (Marathi Bharati), ``"en"`` (English Grade 1) and
``"ru"`` (Russian Grade 1).

This module intentionally contains no UI code.  It only knows about files and
the dataclasses from :mod:`src.contracts`, so the desktop application and any
future CLI can share exactly the same processing path.
"""

from __future__ import annotations

import time
from pathlib import Path

from src.contracts import (
    DotDetectionResult,
    GridResult,
    TranslationResult,
)
from src.m1_dot_detect import detect_dots
from src.m2_grid_cells import dots_to_cells
from src.m3_hindi_mapper import bits_to_hindi

__all__ = [
    "run_ocr_timed",
    "run_pipeline",
    "run_pipeline_timed",
]

PipelineResult = tuple[DotDetectionResult, GridResult, TranslationResult]
TimingDict = dict[str, float]


def _as_path(value: Path | str, label: str) -> Path:
    """Convert a path-like value to :class:`Path` with a readable error."""

    try:
        return Path(value)
    except TypeError as exc:  # pragma: no cover - defensive programming
        raise TypeError(f"{label} must be a path-like value, got {value!r}") from exc


def _require_file(path: Path, label: str) -> None:
    """Raise a clear :class:`FileNotFoundError` when *path* is not a file."""

    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")


def _elapsed_ms(started_at: float) -> float:
    """Return the milliseconds elapsed since a ``perf_counter`` reading."""

    return float((time.perf_counter() - started_at) * 1000.0)


def run_ocr_timed(
    image_path: Path,
    *,
    enable_correction: bool = True,
    language: str = "hi",
) -> tuple[
    tuple[DotDetectionResult, GridResult, TranslationResult],
    TimingDict,
]:
    """Run only the three OCR stages and return their timings.

    This helper is used by :func:`run_pipeline_timed` for OCR-only work, so
    callers that need stage timings never duplicate pipeline logic.  It
    validates the image path and raises :class:`FileNotFoundError` if the file
    is missing, matching :func:`src.m1_dot_detect.detect_dots`.

    Args:
        image_path: Photo or scan of an embossed Braille page.
        enable_correction: Forwarded to
            :func:`src.m3_hindi_mapper.bits_to_hindi`.
        language: Braille language table forwarded to
            :func:`src.m3_hindi_mapper.bits_to_hindi`.  ``"hi"`` (default),
            ``"mr"``, ``"en"`` and ``"ru"`` are supported.

    Returns:
        A ``(results, timings)`` pair where ``results`` contains the dot,
        grid and translation dataclasses and ``timings`` contains
        ``m1_ms``, ``m2_ms`` and ``m3_ms`` as floats in milliseconds.
    """

    source = _as_path(image_path, "image_path")
    _require_file(source, "Braille image")

    m1_started = time.perf_counter()
    dots_res = detect_dots(source)
    m1_ms = _elapsed_ms(m1_started)

    m2_started = time.perf_counter()
    grid_res = dots_to_cells(dots_res)
    m2_ms = _elapsed_ms(m2_started)

    m3_started = time.perf_counter()
    text_res = bits_to_hindi(
        grid_res,
        enable_correction=enable_correction,
        language=language,
    )
    m3_ms = _elapsed_ms(m3_started)

    timings: TimingDict = {
        "m1_ms": m1_ms,
        "m2_ms": m2_ms,
        "m3_ms": m3_ms,
    }
    return (dots_res, grid_res, text_res), timings


def run_pipeline_timed(
    image_path: Path,
    enable_correction: bool = True,
    language: str = "hi",
) -> tuple[PipelineResult, TimingDict]:
    """Run the OCR pipeline and return its results together with timings.

    Args:
        image_path: Photo or scan of an embossed Braille page.
        enable_correction: Forwarded to
            :func:`src.m3_hindi_mapper.bits_to_hindi`.
        language: Braille language table forwarded to
            :func:`src.m3_hindi_mapper.bits_to_hindi`.  ``"hi"`` (default),
            ``"mr"``, ``"en"`` and ``"ru"`` are supported.

    Returns:
        ``((dots_res, grid_res, text_res), timings)``.  The timing dictionary
        contains ``m1_ms``, ``m2_ms``, ``m3_ms`` and ``total_ms`` as
        non-negative floats in milliseconds.
    """

    source = _as_path(image_path, "image_path")
    _require_file(source, "Braille image")

    pipeline_started = time.perf_counter()

    results, timings = run_ocr_timed(
        source,
        enable_correction=enable_correction,
        language=language,
    )

    timings = dict(timings)
    timings["total_ms"] = _elapsed_ms(pipeline_started)
    timings = {name: float(value) for name, value in timings.items()}

    return results, timings


def run_pipeline(
    image_path: Path,
    enable_correction: bool = True,
    language: str = "hi",
) -> PipelineResult:
    """Run end-to-end Braille OCR.

    The actual work lives in :func:`run_pipeline_timed` so callers that need
    stage timings never duplicate pipeline logic.

    Args:
        image_path: Photo or scan of an embossed Braille page.
        enable_correction: m3 1-bit autocorrect toggle.
        language: Braille language table: ``"hi"`` (default Bharati Hindi),
            ``"mr"`` (Marathi Bharati), ``"en"`` (English Grade 1) or
            ``"ru"`` (Russian Grade 1).

    Returns:
        ``(dots_res, grid_res, text_res)``.
    """

    results, _timings = run_pipeline_timed(
        image_path=image_path,
        enable_correction=enable_correction,
        language=language,
    )
    return results
