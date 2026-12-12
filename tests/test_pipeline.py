from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import src.pipeline as pipeline
from src.contracts import (
    DEFAULT_MODEL_PATH,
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


def _write_fake_model(tmp_path: Path) -> Path:
    """A tiny placeholder standing in for the downloaded Piper ONNX model."""

    model = tmp_path / "hi_IN-test.onnx"
    model.write_bytes(b"not-a-real-onnx-model")
    return model


@pytest.fixture
def fake_speak(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Replace the teammate TTS module with a fast, deterministic writer."""

    calls: dict[str, object] = {}

    def speak(
        hindi_text: str,
        output_wav: Path,
        model_path: Path = DEFAULT_MODEL_PATH,
    ) -> Path:
        calls["hindi_text"] = hindi_text
        calls["output_wav"] = Path(output_wav)
        calls["model_path"] = Path(model_path)
        Path(output_wav).parent.mkdir(parents=True, exist_ok=True)
        Path(output_wav).write_bytes(b"RIFF....WAVE")
        return Path(output_wav)

    monkeypatch.setattr(pipeline, "speak_hindi", speak)
    return calls


# ---------------------------------------------------------------------------
# run_pipeline contract
# ---------------------------------------------------------------------------


def test_run_pipeline_returns_exact_four_tuple(
    tmp_path: Path,
    fake_speak: dict[str, object],
) -> None:
    image_path = _write_blank_image(tmp_path / "page.png")
    model_path = _write_fake_model(tmp_path)
    output_wav = tmp_path / "nested" / "pipeline.wav"

    result = pipeline.run_pipeline(
        image_path,
        output_wav=output_wav,
        model_path=model_path,
    )

    assert isinstance(result, tuple)
    assert len(result) == 4

    dots, grid, text, wav = result
    assert isinstance(dots, DotDetectionResult)
    assert isinstance(grid, GridResult)
    assert isinstance(text, TranslationResult)
    assert isinstance(wav, Path)
    assert wav == output_wav
    assert output_wav.is_file()
    assert fake_speak["hindi_text"] == text.hindi_text


def test_run_pipeline_accepts_string_paths(
    tmp_path: Path,
    fake_speak: dict[str, object],
) -> None:
    image_path = _write_blank_image(tmp_path / "page.png")
    model_path = _write_fake_model(tmp_path)
    output_wav = tmp_path / "as-string.wav"

    dots, grid, text, wav = pipeline.run_pipeline(
        str(image_path),  # type: ignore[arg-type]
        output_wav=str(output_wav),  # type: ignore[arg-type]
        model_path=str(model_path),  # type: ignore[arg-type]
    )

    assert isinstance(dots, DotDetectionResult)
    assert isinstance(grid, GridResult)
    assert isinstance(text, TranslationResult)
    assert wav == output_wav


# ---------------------------------------------------------------------------
# run_pipeline_timed
# ---------------------------------------------------------------------------


def test_run_pipeline_timed_returns_all_five_non_negative_floats(
    tmp_path: Path,
    fake_speak: dict[str, object],
) -> None:
    image_path = _write_blank_image(tmp_path / "page.png")
    model_path = _write_fake_model(tmp_path)
    output_wav = tmp_path / "timed.wav"

    (results, timings) = pipeline.run_pipeline_timed(
        image_path,
        output_wav=output_wav,
        model_path=model_path,
    )

    assert len(results) == 4
    assert set(timings) == {
        "m1_ms",
        "m2_ms",
        "m3_ms",
        "m5_ms",
        "total_ms",
    }
    for name, value in timings.items():
        assert isinstance(value, float), f"{name} must be a float, got {type(value)}"
        assert value >= 0.0, f"{name} must be non-negative, got {value}"
    assert timings["total_ms"] >= timings["m5_ms"]


def test_run_pipeline_delegates_to_timed_helper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = _write_blank_image(tmp_path / "page.png")
    model_path = _write_fake_model(tmp_path)
    output_wav = tmp_path / "delegated.wav"

    dots = DotDetectionResult(
        dots=[], avg_radius=0.0, debug_image=np.zeros((2, 2, 3), dtype=np.uint8)
    )
    grid = GridResult(lines=[], annotated_image=np.zeros((2, 2, 3), dtype=np.uint8))
    text = TranslationResult(hindi_text="")
    expected = (dots, grid, text, output_wav)
    observed: dict[str, object] = {}

    def fake_timed(
        image_path: Path,
        output_wav: Path = Path("tmp/output.wav"),
        model_path: Path = DEFAULT_MODEL_PATH,
    ) -> tuple[tuple[DotDetectionResult, GridResult, TranslationResult, Path], dict[str, float]]:
        observed["args"] = (Path(image_path), Path(output_wav), Path(model_path))
        return expected, {
            "m1_ms": 1.0,
            "m2_ms": 2.0,
            "m3_ms": 3.0,
            "m5_ms": 4.0,
            "total_ms": 10.0,
        }

    monkeypatch.setattr(pipeline, "run_pipeline_timed", fake_timed)

    result = pipeline.run_pipeline(
        image_path,
        output_wav=output_wav,
        model_path=model_path,
    )

    assert result is expected
    assert observed["args"] == (image_path, output_wav, model_path)


# ---------------------------------------------------------------------------
# Validation and error handling
# ---------------------------------------------------------------------------


def test_missing_image_raises_file_not_found(
    tmp_path: Path,
    fake_speak: dict[str, object],
) -> None:
    model_path = _write_fake_model(tmp_path)
    missing_image = tmp_path / "does-not-exist.png"

    with pytest.raises(FileNotFoundError, match="Braille image"):
        pipeline.run_pipeline(
            missing_image,
            output_wav=tmp_path / "out.wav",
            model_path=model_path,
        )

    with pytest.raises(FileNotFoundError, match="Braille image"):
        pipeline.run_pipeline_timed(
            missing_image,
            output_wav=tmp_path / "out.wav",
            model_path=model_path,
        )


def test_missing_model_raises_file_not_found(
    tmp_path: Path,
    fake_speak: dict[str, object],
) -> None:
    image_path = _write_blank_image(tmp_path / "page.png")
    missing_model = tmp_path / "missing-voice.onnx"

    with pytest.raises(FileNotFoundError, match="Piper voice model"):
        pipeline.run_pipeline(
            image_path,
            output_wav=tmp_path / "out.wav",
            model_path=missing_model,
        )

    with pytest.raises(FileNotFoundError, match="Piper voice model"):
        pipeline.run_pipeline_timed(
            image_path,
            output_wav=tmp_path / "out.wav",
            model_path=missing_model,
        )


def test_output_directory_is_created_before_tts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = _write_blank_image(tmp_path / "page.png")
    model_path = _write_fake_model(tmp_path)
    output_wav = tmp_path / "deeply" / "nested" / "audio.wav"
    observed: dict[str, object] = {}

    def speak(
        hindi_text: str,
        output_wav: Path,
        model_path: Path = DEFAULT_MODEL_PATH,
    ) -> Path:
        parent = Path(output_wav).parent
        observed["parent_existed"] = parent.is_dir()
        observed["parent"] = parent
        Path(output_wav).write_bytes(b"RIFF")
        return Path(output_wav)

    monkeypatch.setattr(pipeline, "speak_hindi", speak)

    _, _, _, wav = pipeline.run_pipeline(
        image_path,
        output_wav=output_wav,
        model_path=model_path,
    )

    assert observed["parent_existed"] is True
    assert observed["parent"] == output_wav.parent
    assert wav == output_wav
    assert output_wav.is_file()


def test_tts_failure_raises_readable_runtime_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = _write_blank_image(tmp_path / "page.png")
    model_path = _write_fake_model(tmp_path)

    def explode(*_args: object, **_kwargs: object) -> Path:
        raise RuntimeError("synthesizer exploded")

    monkeypatch.setattr(pipeline, "speak_hindi", explode)

    with pytest.raises(RuntimeError, match="Hindi speech synthesis failed") as info:
        pipeline.run_pipeline(
            image_path,
            output_wav=tmp_path / "out.wav",
            model_path=model_path,
        )

    assert isinstance(info.value.__cause__, RuntimeError)
    assert "synthesizer exploded" in str(info.value.__cause__)


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


def test_run_pipeline_wires_stages_in_contract_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = _write_blank_image(tmp_path / "page.png")
    model_path = _write_fake_model(tmp_path)
    output_wav = tmp_path / "wired.wav"

    dots = DotDetectionResult(
        dots=[], avg_radius=0.0, debug_image=np.zeros((4, 4, 3), dtype=np.uint8)
    )
    grid = GridResult(
        lines=[["100000", "000000"]],
        annotated_image=np.zeros((4, 4, 3), dtype=np.uint8),
    )
    text = TranslationResult(hindi_text="क", unknown_cells=["111111"])
    calls: list[tuple[object, ...]] = []

    def fake_detect_dots(path: Path) -> DotDetectionResult:
        calls.append(("m1", Path(path)))
        return dots

    def fake_dots_to_cells(detection: DotDetectionResult) -> GridResult:
        calls.append(("m2", detection))
        return grid

    def fake_bits_to_hindi(grid_result: GridResult) -> TranslationResult:
        calls.append(("m3", grid_result))
        return text

    def fake_speak(
        hindi_text: str,
        wav_path: Path,
        model: Path = DEFAULT_MODEL_PATH,
    ) -> Path:
        calls.append(("m5", hindi_text, Path(wav_path), Path(model)))
        Path(wav_path).parent.mkdir(parents=True, exist_ok=True)
        Path(wav_path).write_bytes(b"RIFF")
        return Path(wav_path)

    monkeypatch.setattr(pipeline, "detect_dots", fake_detect_dots)
    monkeypatch.setattr(pipeline, "dots_to_cells", fake_dots_to_cells)
    monkeypatch.setattr(pipeline, "bits_to_hindi", fake_bits_to_hindi)
    monkeypatch.setattr(pipeline, "speak_hindi", fake_speak)

    result = pipeline.run_pipeline(
        image_path,
        output_wav=output_wav,
        model_path=model_path,
    )

    assert [call[0] for call in calls] == ["m1", "m2", "m3", "m5"]
    assert calls[0][1] == image_path
    assert calls[1][1] is dots
    assert calls[2][1] is grid
    assert calls[3][1] == "क"
    assert calls[3][2] == output_wav
    assert calls[3][3] == model_path

    assert result[0] is dots
    assert result[1] is grid
    assert result[2] is text
    assert result[3] == output_wav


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
