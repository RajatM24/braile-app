"""End-to-end orchestration for the Hindi Bharati Braille project.

The public entry point is :func:`run_pipeline`, which chains the four
teammate modules:

``m1_dot_detect`` -> ``m2_grid_cells`` -> ``m3_hindi_mapper`` -> ``m5_tts``

This module intentionally contains no UI code.  It only knows about files and
the dataclasses from :mod:`src.contracts`, so the desktop application and any
future CLI can share exactly the same processing path.
"""

from __future__ import annotations

import time
from pathlib import Path

from src.contracts import (
    DEFAULT_MODEL_PATH,
    DotDetectionResult,
    GridResult,
    TranslationResult,
)
from src.m1_dot_detect import detect_dots
from src.m2_grid_cells import dots_to_cells
from src.m3_hindi_mapper import bits_to_hindi
from src.m5_tts import speak_hindi

__all__ = [
    "run_ocr_timed",
    "run_pipeline",
    "run_pipeline_timed",
]

PipelineResult = tuple[DotDetectionResult, GridResult, TranslationResult, Path]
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
) -> tuple[
    tuple[DotDetectionResult, GridResult, TranslationResult],
    TimingDict,
]:
    """Run only the three OCR stages and return their timings.

    This helper is used by :func:`run_pipeline_timed` and by the desktop app as
    a graceful fallback when speech synthesis is unavailable.  It validates
    the image path and raises :class:`FileNotFoundError` if the file is
    missing, matching :func:`src.m1_dot_detect.detect_dots`.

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
    text_res = bits_to_hindi(grid_res)
    m3_ms = _elapsed_ms(m3_started)

    timings: TimingDict = {
        "m1_ms": m1_ms,
        "m2_ms": m2_ms,
        "m3_ms": m3_ms,
    }
    return (dots_res, grid_res, text_res), timings


def run_pipeline_timed(
    image_path: Path,
    output_wav: Path = Path("tmp/output.wav"),
    model_path: Path = DEFAULT_MODEL_PATH,
) -> tuple[PipelineResult, TimingDict]:
    """Run the full pipeline and return its results together with timings.

    Args:
        image_path: Photo or scan of an embossed Braille page.
        output_wav: Destination WAV file.  Parent directories are created
            automatically before speech synthesis is attempted.
        model_path: Piper voice model used for offline Hindi speech.

    Returns:
        ``((dots_res, grid_res, text_res, wav_path), timings)``.  The timing
        dictionary always contains ``m1_ms``, ``m2_ms``, ``m3_ms``,
        ``m5_ms`` and ``total_ms`` as non-negative floats in milliseconds.

    Raises:
        FileNotFoundError: If the image or Piper model path is missing (or is
            not a regular file).
        RuntimeError: If speech synthesis fails, with the original exception
            chained so callers still get a readable cause.
    """

    source = _as_path(image_path, "image_path")
    wav_target = _as_path(output_wav, "output_wav")
    model = _as_path(model_path, "model_path")

    _require_file(source, "Braille image")
    _require_file(model, "Piper voice model")

    pipeline_started = time.perf_counter()

    (dots_res, grid_res, text_res), timings = run_ocr_timed(source)

    # The TTS module may be a stub during development, but it still receives a
    # guaranteed-to-exist destination directory.
    wav_target.parent.mkdir(parents=True, exist_ok=True)

    m5_started = time.perf_counter()
    try:
        wav_path = speak_hindi(text_res.hindi_text, wav_target, model)
    except Exception as exc:  # noqa: BLE001 - surfaced with context below
        raise RuntimeError(
            f"Hindi speech synthesis failed for {wav_target}: {exc}"
        ) from exc
    m5_ms = _elapsed_ms(m5_started)

    result_wav = _as_path(wav_path, "speech output")

    timings = dict(timings)
    timings["m5_ms"] = m5_ms
    timings["total_ms"] = _elapsed_ms(pipeline_started)
    timings = {name: float(value) for name, value in timings.items()}

    return (dots_res, grid_res, text_res, result_wav), timings


def run_pipeline(
    image_path: Path,
    output_wav: Path = Path("tmp/output.wav"),
    model_path: Path = DEFAULT_MODEL_PATH,
) -> PipelineResult:
    """Run end-to-end Hindi Braille OCR and offline speech generation.

    This is the locked public contract from :mod:`src.contracts`.  The actual
    work lives in :func:`run_pipeline_timed` so callers that need stage timings
    (such as the desktop status bar) never duplicate pipeline logic.
    """

    results, _timings = run_pipeline_timed(
        image_path=image_path,
        output_wav=output_wav,
        model_path=model_path,
    )
    return results
