# Hindi Bharati Braille OCR & Offline Speech

Converts embossed Hindi (Bharati Braille) page images into Devanagari Unicode text and natural offline Hindi speech.

## Team Ownership
- **Rasika (`src/m1_dot_detect.py`)**: Image cleanup, deskewing, and raised Braille dot detection.
- **Rajat (`src/m2_grid_cells.py`)**: Grouping `(x, y)` dot coordinates into 2x3 cells and 6-bit strings.
- **Rehan (`src/m3_hindi_mapper.py`)**: Bharati Braille 6-bit state machine to Devanagari text.
- **Riya Y (`src/m4_ui.py`, `src/pipeline.py`, `src/contracts.py`)**: Desktop UI, pipeline orchestration, and PR merges.
- **Riya D (`src/m5_tts.py`, `tests/make_synthetic_braille.py`)**: Offline Piper Hindi TTS, synthetic dataset, and accuracy evaluation.
