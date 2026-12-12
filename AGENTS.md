# Project Rules — Hindi Bharati Braille OCR & Offline TTS

Repository: `https://github.com/RajatM24/braile-app.git`

Repository Owner / Maintainer: **Rajat** (manages `main`, PR merges, `AGENTS.md`, and cross-module integration)

## 1. Ownership and Locked APIs

### File Ownership

| Area | Owner | Source File | Test File |
|---|---|---|---|
| m1 dot detection | Rasika | `src/m1_dot_detect.py` | `tests/test_m1.py` |
| m2 grid/cells | Rajat | `src/m2_grid_cells.py` | `tests/test_m2.py` |
| m3 Hindi mapping | Rehan | `src/m3_hindi_mapper.py` | `tests/test_m3.py` |
| m4 desktop UI | Riya Y | `src/m4_ui.py` | `tests/test_m4.py` or `tests/test_pipeline.py` |
| m5 offline TTS | Riya D | `src/m5_tts.py` | `tests/test_m5.py` |
| Pipeline orchestration | Riya Y | `src/pipeline.py` | `tests/test_pipeline.py` |
| Shared contracts | Team-locked (Rajat merges) | `src/contracts.py` | exercised indirectly |
| Synthetic data / eval | Riya D | `tests/make_synthetic_braille.py` (planned) | — |

- Teammates work on their own feature branch and edit only their assigned files.
- Cross-module integration fixes and PR merges into `main` are coordinated by **Rajat** (repo owner).
- `src/contracts.py` is shared and locked; do not modify it without explicit team agreement.
- Stable cross-module integration tests belong in `tests/test_pipeline.py` (or `tests/test_e2e.py`). One-off experiments belong in `tmp/`.

### Locked Public API

The following function signatures are authoritative. `src/contracts.py` defines the shared dataclasses (`DotDetectionResult`, `GridResult`, `TranslationResult`) and `DEFAULT_MODEL_PATH`, not the functions themselves.

```python
DEFAULT_MODEL_PATH = Path("models/hi_IN-pratham-medium.onnx")

detect_dots(image_path: Path) -> DotDetectionResult
dots_to_cells(detection: DotDetectionResult) -> GridResult
bits_to_hindi(grid: GridResult) -> TranslationResult

launch_app() -> None

speak_hindi(
    hindi_text: str,
    output_wav: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Path
play_wav(wav_path: Path) -> None

run_pipeline(
    image_path: Path,
    output_wav: Path = Path("tmp/output.wav"),
    model_path: Path = DEFAULT_MODEL_PATH,
) -> tuple[DotDetectionResult, GridResult, TranslationResult, Path]
```

Do not rename parameters, change return types, or remove these entry points.

## 2. Shared Data Standard

- Braille dot numbering is ALWAYS standard 6-dot order:
  1 (top-left), 2 (mid-left), 3 (bot-left), 4 (top-right), 5 (mid-right), 6 (bot-right).
- Each Braille cell is a 6-character string of `'0'` and `'1'` (e.g., `"100000"` = dot 1 raised).
- A space between words is `"000000"`.
- `GridResult.lines` is a list of text lines; each line is a list of 6-bit cells.
- `DotDetectionResult.dots` contains `(x, y)` pixel centers in the same coordinate space as `DotDetectionResult.debug_image`.
- Hindi letters in returned text must be standard UTF-8 Devanagari Unicode. ASCII digits and standard punctuation are allowed where represented in the Braille stream.
- Unmapped or ambiguous malformed cells must be reported in `TranslationResult.unknown_cells`, never silently guessed.

## 3. Environment and Dependencies

Use Python 3.12 with a project-local `.venv` (required for `onnxruntime` / `piper-tts` compatibility):

```bash
uv venv --python 3.12 .venv --seed
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Run all tools and tests inside `.venv`. Never install dependencies into system Python.

Add any new third-party package (e.g., `pillow>=10.0.0` for UI image display) to `requirements.txt`.

Never commit `.venv/`, caches, model binaries (`models/*.onnx`), or generated `.wav` files.

## 4. Tests and Commit Gate

- Keep comprehensive `pytest` tests in the matching `tests/test_*.py` file.

Before committing, run tests inside `.venv`:

```bash
source .venv/bin/activate
python -m pytest -q
```

Do not commit with failing tests.

UI tests must stay headless: never call `app.mainloop()` inside pytest, and skip display-dependent checks if no GUI display is available.

## 5. Manual Artifacts, Integration, and IEEE Benchmarks

- Put all manual scripts, debug PNGs, benchmark tables, sample images, and generated WAVs under `tmp/` (gitignored). Production code in `src/` must never import from `tmp/`.

End-to-end integration and benchmark scripts must run the real `detect_dots -> dots_to_cells -> bits_to_hindi` chain (and real `run_pipeline` when testing TTS) without mocking module internals.

Synthetic Braille fixtures must document physical geometry (2.4 mm dot spacing, 6.0 mm cell pitch, 10.0 mm line pitch) and fixed random seeds for reproducibility.

IEEE benchmarks should report: dot precision/recall/F1, 6-bit cell accuracy, Devanagari CER and WER, and per-module CPU inference time (ms), saved under `tmp/`.

## 6. UI and TTS Rules

- `src/m4_ui.py` orchestrates `run_pipeline` / `play_wav` on background threads and renders results; it must not duplicate OCR or TTS logic.
- UI code must handle missing/unreadable images, missing Piper models, or audio failures gracefully without crashing.
- Use offline Piper TTS only (`PiperVoice.load` and `voice.synthesize_wav`) with `sounddevice` playback. Never use `pyttsx3` or online APIs.
- Default voice files live at `models/hi_IN-pratham-medium.onnx` and `models/hi_IN-pratham-medium.onnx.json` (gitignored).
- `speak_hindi()` must create parent directories, write a valid WAV file, and return its path.

## 7. Portability and Git

- Never hardcode OS/user paths (`C:\Users\...`, `/home/...`); always use `pathlib.Path` and repo-relative paths.
- Pull the latest `main` before starting new work and keep commits focused.
