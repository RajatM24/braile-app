"""End-to-end orchestration for the Hindi Bharati Braille project.

The public entry point is :func:`run_pipeline`.  It chains the three OCR
stages and then optionally synthesises speech:

``m1_dot_detect`` -> ``m2_grid_cells`` -> ``m3_hindi_mapper`` -> [``m5_tts``]

Audio is optional: callers can pass ``skip_tts=True`` (the desktop UI does
this while audio is on hold) or simply omit a Piper voice model.  OCR and
decoding still run in both cases and the WAV entry is ``None``.

The decoder language is selectable through ``language=``: ``"hi"`` (default
Bharati Hindi), ``"en"`` (English Grade 1) and ``"ru"`` (Russian Grade 1).

This module intentionally contains no UI code.  It only knows about files and
the dataclasses from :mod:`src.contracts`, so the desktop application and any
future CLI can share exactly the same processing path.
"""

from __future__ import annotations

import inspect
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
from src.m3_corrector import DEFAULT_CORRECTION_MODE
from src.m3_hindi_mapper import bits_to_hindi
from src.m5_tts import speak_hindi

__all__ = [
    "run_ocr_timed",
    "run_pipeline",
    "run_pipeline_timed",
]

PipelineResult = tuple[
    DotDetectionResult, GridResult, TranslationResult, Path | None
]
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


def _accepts_correction_mode(func: object) -> bool:
    """Whether *func* can receive a ``correction_mode=`` keyword."""

    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):  # pragma: no cover - builtins etc.
        return False
    for parameter in signature.parameters.values():
        if parameter.name == "correction_mode":
            return True
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _correction_kwargs(func: object, correction_mode: str) -> dict[str, str]:
    """Forward ``correction_mode`` while staying compatible with old fakes.

    Older test doubles may not accept the new keyword.  For the default mode,
    omitting it is behaviourally identical; non-default modes are always
    forwarded so invalid values still raise from the real decoder.
    """

    if correction_mode != DEFAULT_CORRECTION_MODE or _accepts_correction_mode(func):
        return {"correction_mode": correction_mode}
    return {}


def run_ocr_timed(
    image_path: Path,
    *,
    use_dipole_pairing: bool = True,
    use_physical_lattice: bool = True,
    enable_correction: bool = True,
    language: str = "hi",
    correction_mode: str = DEFAULT_CORRECTION_MODE,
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
        use_dipole_pairing: Forwarded to
            :func:`src.m1_dot_detect.detect_dots`.
        use_physical_lattice: Forwarded to
            :func:`src.m2_grid_cells.dots_to_cells`.
        enable_correction: Forwarded to
            :func:`src.m3_hindi_mapper.bits_to_hindi`.
        language: Braille language table forwarded to
            :func:`src.m3_hindi_mapper.bits_to_hindi`.  ``"hi"`` (default),
            ``"en"`` and ``"ru"`` are supported.

    Returns:
        A ``(results, timings)`` pair where ``results`` contains the dot,
        grid and translation dataclasses and ``timings`` contains
        ``m1_ms``, ``m2_ms`` and ``m3_ms`` as floats in milliseconds.
    """

    source = _as_path(image_path, "image_path")
    _require_file(source, "Braille image")

    m1_started = time.perf_counter()
    dots_res = detect_dots(source, use_dipole_pairing=use_dipole_pairing)
    m1_ms = _elapsed_ms(m1_started)

    m2_started = time.perf_counter()
    grid_res = dots_to_cells(
        dots_res, use_physical_lattice=use_physical_lattice
    )
    m2_ms = _elapsed_ms(m2_started)

    m3_started = time.perf_counter()
    text_res = bits_to_hindi(
        grid_res,
        enable_correction=enable_correction,
        language=language,
        **_correction_kwargs(bits_to_hindi, correction_mode),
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
    output_wav: Path = Path("tmp/output.wav"),
    model_path: Path = DEFAULT_MODEL_PATH,
    use_dipole_pairing: bool = True,
    use_physical_lattice: bool = True,
    enable_correction: bool = True,
    skip_tts: bool = False,
    language: str = "hi",
    correction_mode: str = DEFAULT_CORRECTION_MODE,
) -> tuple[PipelineResult, TimingDict]:
    """Run the full pipeline and return its results together with timings.

    Args:
        image_path: Photo or scan of an embossed Braille page.
        output_wav: Destination WAV file.  Parent directories are created
            automatically before speech synthesis is attempted.
        model_path: Piper voice model used for offline Hindi speech.
        use_dipole_pairing: Forwarded to
            :func:`src.m1_dot_detect.detect_dots`.
        use_physical_lattice: Forwarded to
            :func:`src.m2_grid_cells.dots_to_cells`.
        enable_correction: Forwarded to
            :func:`src.m3_hindi_mapper.bits_to_hindi`.
        skip_tts: When ``True`` the audio stage is skipped entirely.  OCR and
            decoding still run, and the returned WAV path is ``None``.
            The audio stage is also skipped automatically when the Piper voice
            model is not present on disk, so OCR works standalone.
        language: Braille language table forwarded to
            :func:`src.m3_hindi_mapper.bits_to_hindi`.  ``"hi"`` (default),
            ``"en"`` and ``"ru"`` are supported.

    Returns:
        ``((dots_res, grid_res, text_res, wav_path), timings)``.  The timing
        dictionary always contains ``m1_ms``, ``m2_ms``, ``m3_ms``,
        ``m5_ms`` and ``total_ms`` as non-negative floats in milliseconds.
        ``wav_path`` is ``None`` whenever the TTS stage is skipped.

    Raises:
        FileNotFoundError: If the image path is missing (or is not a regular
            file).
        ValueError: If ``language`` is not a supported code.
        RuntimeError: If speech synthesis was requested and failed, with the
            original exception chained so callers still get a readable cause.
    """

    source = _as_path(image_path, "image_path")
    wav_target = _as_path(output_wav, "output_wav")
    model = _as_path(model_path, "model_path")

    _require_file(source, "Braille image")

    pipeline_started = time.perf_counter()

    (dots_res, grid_res, text_res), timings = run_ocr_timed(
        source,
        use_dipole_pairing=use_dipole_pairing,
        use_physical_lattice=use_physical_lattice,
        enable_correction=enable_correction,
        language=language,
        **_correction_kwargs(run_ocr_timed, correction_mode),
    )

    # Audio/TTS is optional: the UI currently runs OCR-only while the Piper
    # voice model is on hold.  A missing model is not an error, it simply means
    # there is no WAV to return.
    tts_available = (not skip_tts) and model.is_file()
    if not tts_available:
        m5_ms = 0.0
        result_wav: Path | None = None
    else:
        # The TTS module may still be a stub during development, but it always
        # receives a guaranteed-to-exist destination directory.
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
    use_dipole_pairing: bool = True,
    use_physical_lattice: bool = True,
    enable_correction: bool = True,
    skip_tts: bool = False,
    language: str = "hi",
    correction_mode: str = DEFAULT_CORRECTION_MODE,
) -> PipelineResult:
    """Run end-to-end Braille OCR and optional offline speech generation.

    This is the locked public contract from :mod:`src.contracts`, extended with
    trailing optional research toggles.  The actual work lives in
    :func:`run_pipeline_timed` so callers that need stage timings (such as the
    desktop status bar) never duplicate pipeline logic.

    Args:
        image_path: Photo or scan of an embossed Braille page.
        output_wav: Destination WAV file when speech synthesis runs.
        model_path: Piper voice model used for offline Hindi speech.
        use_dipole_pairing: m1 highlight/shadow dipole pairing toggle.
        use_physical_lattice: m2 physical-pitch lattice toggle.
        enable_correction: m3 1-bit autocorrect toggle.
        skip_tts: Skip speech synthesis and return ``None`` for the WAV path.
            This is used by the desktop UI while audio is on hold.
        language: Braille language table: ``"hi"`` (default Bharati Hindi),
            ``"en"`` (English Grade 1) or ``"ru"`` (Russian Grade 1).

    Returns:
        ``(dots_res, grid_res, text_res, wav_path)``.  ``wav_path`` is ``None``
        when TTS is skipped (explicitly or because the model file is missing).
    """

    results, _timings = run_pipeline_timed(
        image_path=image_path,
        output_wav=output_wav,
        model_path=model_path,
        use_dipole_pairing=use_dipole_pairing,
        use_physical_lattice=use_physical_lattice,
        enable_correction=enable_correction,
        skip_tts=skip_tts,
        language=language,
        **_correction_kwargs(run_pipeline_timed, correction_mode),
    )
    return results
