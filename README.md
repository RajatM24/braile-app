# Hindi Bharati Braille OCR

Repository: `https://github.com/RajatM24/braile-app.git`

Converts embossed Braille page images into Unicode text (Hindi/Marathi Bharati, English Grade 1, Russian Grade 1). The lean pipeline runs `detect_dots -> dots_to_cells -> bits_to_hindi` and returns the 3-tuple `(DotDetectionResult, GridResult, TranslationResult)`.

## Setup / Install

Use Python 3.12 with a project-local virtual environment.

**Linux / macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

With `uv` installed you can instead run `uv venv --python 3.12 .venv` and `uv pip install -r requirements.txt`. `requirements.txt` is the source of truth for dependencies; `pyproject.toml` only holds the pytest configuration.

Optional system requirements:
- On Linux, install `python3-tk` if Tkinter is not already available.
- Devanagari fonts: `Noto Sans Devanagari` on Linux, or `Nirmala UI` / `Mangal` on Windows. The UI falls back to the system default font if none of these are installed.

Once dependencies are installed, launch the desktop app from the activated environment (cross-platform, no `uv` required):

```bash
python -m src.m4_ui
```

## Team Ownership
- **Rajat (repository owner / maintainer)**: Manages `main`, PR merges, `AGENTS.md`, and cross-module integration.
- **Rasika (`src/m1_dot_detect.py`)**: Image cleanup, deskewing, and raised Braille dot detection.
- **Rajat (`src/m2_grid_cells.py`)**: Grouping `(x, y)` dot coordinates into 2x3 cells and 6-bit strings.
- **Rehan (`src/m3_hindi_mapper.py`, `src/m3_corrector.py`)**: Bharati Braille multi-language 6-bit state machines, Level 1A correction, and per-language N-gram/lexicon loading.
- **Riya Y (`src/m4_ui.py`, `src/pipeline.py`)**: Desktop UI and pipeline orchestration.
- **Shared contracts (`src/contracts.py`)**: Team-locked; merged by Rajat.

## Demo Samples

Deterministic embossed-style Braille pages live in `samples/` with the table in `samples/README.md`:

- `01_hindi_clean.png` — Hindi: `हिन्दी में नमस्ते।`
- `02_marathi_clean.png` — Marathi: `माझे बाळ सुंदर आहे।`
- `03_hindi_tilted.png` — tilted Hindi: `नमस्ते भारत`
- `04_hindi_1bit_demo.png` — 1-bit correction demo: `मिट्टी सुंदर है।`
- `05_english_grade1.png` — English Grade 1: `braille ocr demo`

Regenerate and verify all samples with the real pipeline:

```bash
uv run python scripts/generate_samples.py
uv run python scripts/generate_samples.py --verify
```

Correction is always conservative Level 1A when `enable_correction=True`; there is no correction-mode selector.

## Desktop UI

The app provides two views over shared state:

- **Consumer View** (default, `python -m src.m4_ui`): clean, low-vision-friendly layout with large buttons, simple preview, and accessibility controls.
- **Showcase View** (`python -m src.m4_ui --mode showcase`): full IEEE research layout with overlay tabs (Original Image / Dot Detection / 6-Bit Grid), stage timings, reconstructed cells, unknown-cell details, and a Save Overlay (.png) button.

Toggle between views live with `Ctrl+Shift+R` or the top-bar button without losing the loaded image, results, language, font size, or theme.

## Verified Baseline

- Current test suite: **317+ passed** (`python -m pytest -q`).
- WhatsApp 5-photo Marathi benchmark: mean CER **0.0432** (`dots=1223`, `unknown=5`).
- BrailleDoc 14-photo benchmark: `dots=14081`, `unknown=71`.
- Core features retained: m1 dipole pairing, deskew, and border filtering (`_hough_candidates` is the zero-candidate fallback); m2 bilinear `_PageWarp` unwarp and physical-pitch lattice; m3 rub-out (`111111`) stripping and Level 1A N-gram tie-breaking. The Marathi lexicon and `_repair_marathi_token*` path are required: without them mean CER degrades **0.0432 -> 0.0583**.
