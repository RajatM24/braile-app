# Hindi Bharati Braille OCR & Offline Speech

Repository: `https://github.com/RajatM24/braile-app.git`

Converts embossed Braille page images into Unicode text (Hindi/Marathi Bharati, English Grade 1, Russian Grade 1). Offline speech is currently on hold (`skip_tts=True`).

## Team Ownership
- **Rajat (repository owner / maintainer)**: Manages `main`, PR merges, `AGENTS.md`, and cross-module integration.
- **Rasika (`src/m1_dot_detect.py`)**: Image cleanup, deskewing, and raised Braille dot detection.
- **Rajat (`src/m2_grid_cells.py`)**: Grouping `(x, y)` dot coordinates into 2x3 cells and 6-bit strings.
- **Rehan (`src/m3_hindi_mapper.py`, `src/m3_corrector.py`)**: Bharati Braille multi-language 6-bit state machines, correction modes, and per-language N-gram loading.
- **Riya Y (`src/m4_ui.py`, `src/pipeline.py`)**: Dual-view desktop UI and pipeline orchestration.
- **Riya D (`src/m5_tts.py`)**: Offline Piper Hindi TTS (currently on hold; stub returns the output path).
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

Correction modes are strictly `"rules"` and `"safe"` (Level 1A, default); Level 1B (`"full"`) was removed. Current test suite: **290 passed** (`python -m pytest -q`).
