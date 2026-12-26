# Project Rules — Hindi Bharati Braille OCR & Offline TTS

Repository: `https://github.com/RajatM24/braile-app.git`

Repository Owner / Maintainer: **Rajat** (manages `main`, PR merges, `AGENTS.md`, and cross-module integration)

## 1. Ownership and Locked APIs

### File Ownership

| Area | Owner | Source File | Test File |
|---|---|---|---|
| m1 dot detection | Rasika | `src/m1_dot_detect.py` | `tests/test_m1.py` |
| m2 grid/cells | Rajat | `src/m2_grid_cells.py` | `tests/test_m2.py` |
| m3 Hindi/Marathi/English/Russian mapping | Rehan | `src/m3_hindi_mapper.py` | `tests/test_m3.py` |
| m3 1-bit correction and N-gram loader | Rehan / m3 | `src/m3_corrector.py` | `tests/test_m3_corrector.py` |
| m4 desktop UI | Riya Y | `src/m4_ui.py` | `tests/test_m4_ui.py` or `tests/test_pipeline.py` |
| m5 offline TTS (**on hold**) | Riya D | `src/m5_tts.py` | `tests/test_m5.py` |
| Pipeline orchestration | Riya Y | `src/pipeline.py` | `tests/test_pipeline.py` |
| Shared contracts (**locked**) | Team-locked (Rajat merges) | `src/contracts.py` | exercised indirectly |
| N-gram model builder | Tooling | `scripts/build_ngram_model.py` | `tests/test_m3_corrector.py` |
| Sample fixture generator | Tooling | `scripts/generate_samples.py` | built-in `--verify` gate |
| Generated N-gram tables | Generated/local data | `src/data/ngram_<lang>.json.gz` | `tests/test_m3_corrector.py` |
| Demo Braille samples | Generated fixtures | `samples/*.png`, `samples/README.md` | `scripts/generate_samples.py --verify` |

- Teammates work on their own feature branch and edit only their assigned files.
- Cross-module integration fixes and PR merges into `main` are coordinated by **Rajat** (repo owner).
- `src/contracts.py` is shared and locked; do not modify it without explicit team agreement.
- `src/m5_tts.py` is intentionally a stub while audio is on hold; keep audio skipped in the UI (`skip_tts=True`).
- Stable cross-module integration tests belong in `tests/test_pipeline.py` (or `tests/test_e2e.py`). One-off experiments belong in `tmp/`.

### Locked Public API

The following signatures are authoritative. `src/contracts.py` defines the shared dataclasses (`DotDetectionResult`, `GridResult`, `TranslationResult`) and `DEFAULT_MODEL_PATH`; the functions themselves live in their module files.

```python
DEFAULT_MODEL_PATH = Path("models/hi_IN-pratham-medium.onnx")

detect_dots(
    image_path: Path,
    use_dipole_pairing: bool = True,
) -> DotDetectionResult

dots_to_cells(
    detection: DotDetectionResult,
    use_physical_lattice: bool = True,
) -> GridResult

bits_to_hindi(
    grid: GridResult,
    enable_correction: bool = True,
    language: str = "hi",
    custom_table: dict[str, str] | None = None,
    correction_mode: str = "safe",
    model_dir: Path | None = None,
) -> TranslationResult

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
    use_dipole_pairing: bool = True,
    use_physical_lattice: bool = True,
    enable_correction: bool = True,
    skip_tts: bool = False,
    language: str = "hi",
    correction_mode: str = "safe",
) -> tuple[DotDetectionResult, GridResult, TranslationResult, Path | None]
```

`src/pipeline.py` also exposes `run_ocr_timed(...)` and `run_pipeline_timed(...)`, which return per-stage timings (`m1_ms`, `m2_ms`, `m3_ms`, `m5_ms`, `total_ms`) and are used by the UI instead of duplicating pipeline logic.

Do not rename parameters, change return types, or remove these entry points.

## 2. Shared Data Standard

- Braille dot numbering is ALWAYS standard 6-dot order:
  1 (top-left), 2 (mid-left), 3 (bot-left), 4 (top-right), 5 (mid-right), 6 (bot-right).
- Each Braille cell is a 6-character string of `'0'` and `'1'` (e.g., `"100000"` = dot 1 raised).
- A space between words is `"000000"`.
- `GridResult.lines` is a list of text lines; each line is a list of 6-bit cells.
- `DotDetectionResult.dots` contains `(x, y)` pixel centers in the same coordinate space as `DotDetectionResult.debug_image`.
- Hindi/Marathi letters in returned text must be standard UTF-8 Devanagari Unicode. English/Russian output uses standard Unicode/ASCII for the supported Grade 1 tables. ASCII digits and standard punctuation are allowed where represented in the Braille stream.
- Unmapped or ambiguous malformed cells must be reported in `TranslationResult.unknown_cells`, never silently guessed.

## 3. Languages, Correction Modes, and N-gram Guardrails

### Supported languages and decoders

`bits_to_hindi(..., language=...)` accepts exactly `"hi"`, `"mr"`, `"en"`, and `"ru"` (case/whitespace-normalised); any other code raises `ValueError`. `custom_table={cell: text}` overrides the built-in table for the selected language and decodes literally.

- `"hi"` (default): Hindi Bharati Braille Grade 1 state machine.
- `"mr"`: Marathi Bharati Braille; reuses the same parameterized Devanagari state machine and tables as Hindi, but keeps its own N-gram model namespace.
- `"en"`: English Grade 1 (`en-us-g1`), uncontracted letters, digits after the number sign, dot-6 capital indicator, and basic punctuation.
- `"ru"`: Russian Grade 1 (`ru-litbrl` / Angelina Dataset), uncontracted 33 Cyrillic letters including `ё`, digits, capital indicator, and basic punctuation.
- Built-in decoders target **Grade 1 / uncontracted Braille**.

### Error correction

- Supported correction modes are strictly `("rules", "safe")`; default is `"safe"` (Level 1A). Any other mode, including `"full"`, raises `ValueError`.
- **Level 1B (`"full"`) is removed.** Do not add it back, expose it, or document it as supported without explicit instruction.
- `"rules"`: deterministic 1-bit Hamming-distance (+ grammar/context) repair; no N-gram table is loaded. It only repairs an unknown/illegal cell when exactly one valid Hamming-1 candidate is grammatical in the current state.
- `"safe"` (Level 1A default): never changes an already-valid letter cell. Unknown/illegal cells follow the rules path when no valid active-language N-gram model is installed. With a model, ambiguous Hamming-1 candidates are scored using left/right character context (trigram -> bigram -> unigram backoff) and repaired only if the winner exceeds the runner-up by the strict natural-log margin `MIN_MARGIN = 1.0`. If the margin is not met, the original cell remains in `unknown_cells`.
- Clean, already-valid text decodes identically with `enable_correction` on or off.

### Five strict per-language N-gram guardrails

1. **Exact per-language file:** models are read only from `src/data/ngram_<language>.json.gz` (or the explicit `model_dir` equivalent). Each payload must have `schema_version == 1` and its `"language"` metadata equal to the exact requested language code; malformed/corrupt/mismatched files are rejected.
2. **No cross-language fallback:** a missing, corrupt, or mismatched model yields no model and falls back to `"rules"` behaviour for that same language; it never borrows another language's table.
3. **Language/path-keyed cache:** loaded models are cached by `(language, resolved_path)`; `clear_model_cache()` clears the cache. Switching `hi`/`mr`/`en`/`ru` cannot reuse another language's statistics.
4. **Active-language candidate pools:** correction candidates come only from the active language's valid cell set (`hi`/`mr` use the Bharati valid-cell set; `en`/`ru` use their own letter/punctuation set), and the loaded model's language must match the decoder language.
5. **`custom_table` hard-bypass:** when `custom_table` is supplied, built-in N-gram models are never loaded or consulted; cells decode literally and unmapped cells go to `unknown_cells`.

Build models with the standard-library-only builder:

```bash
python scripts/build_ngram_model.py \
    --lang {hi,mr,en,ru} \
    --input corpus1.txt [corpus2.txt ...] \
    [--output src/data/ngram_<lang>.json.gz] \
    [--min-count 1]
```

It writes compact gzipped UTF-8 JSON with `schema_version: 1`, exact `"language"`, and smoothed natural-log unigram/bigram/trigram tables.

## 4. Environment and Dependencies

Use Python 3.12 with a project-local `.venv` (required for `onnxruntime` / `piper-tts` compatibility):

```bash
uv venv --python 3.12 .venv --seed
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Run all tools and tests inside `.venv` (or `uv run ...`). Never install dependencies into system Python.

Add any new third-party package (e.g., `pillow>=10.0.0` for UI image display) to `requirements.txt`.

Never commit `.venv/`, caches, model binaries (`models/*.onnx`), or generated `.wav` files. Do not commit `tmp/` artifacts.

## 5. Tests and Commit Gate

- Keep comprehensive `pytest` tests in the matching `tests/test_*.py` file.
- Current full-suite baseline: **290 passed**.

Before committing, run tests inside `.venv`:

```bash
source .venv/bin/activate
python -m pytest -q
```

Do not commit with failing tests. For UI or tooling changes, also run `python -m compileall -q src tests scripts`.

UI tests must stay headless: never call `app.mainloop()` inside pytest, and skip display-dependent checks if no GUI display is available.

## 6. Manual Artifacts, Samples, Integration, and IEEE Benchmarks

- Put ad-hoc manual scripts, debug PNGs, benchmark tables, temporary images, and generated WAVs under `tmp/` (gitignored). Production code in `src/` must never import from `tmp/`.
- The maintained deterministic demo fixture set is the exception: five verified embossed-style PNGs live in `samples/` with `samples/README.md`, generated by `scripts/generate_samples.py`.
- End-to-end integration and benchmark scripts must run the real `detect_dots -> dots_to_cells -> bits_to_hindi` chain (and real `run_pipeline` when testing TTS/skip-TTS) without mocking module internals.
- Synthetic Braille fixtures must document physical geometry (2.4 mm dot spacing, 6.0 mm cell pitch, 10.0 mm line pitch) and fixed random seeds for reproducibility. The sample renderer uses 40 px per 2.4 mm, 100 px cell pitch, 166.67 px line pitch, embossed highlight/shadow dipole pairs on warm textured paper, and fixed per-sample seeds.
- `scripts/generate_samples.py`:
  - Default run generates `samples/01_hindi_clean.png`, `02_marathi_clean.png`, `03_hindi_tilted.png`, `04_hindi_1bit_demo.png`, and `05_english_grade1.png`, then runs the verification gate.
  - `--verify` verifies the existing `samples/*.png` files without rewriting them.
  - The gate runs every sample through real `src.pipeline.run_pipeline(..., skip_tts=True, language=...)` using the defaults (`use_dipole_pairing=True`, `use_physical_lattice=True`, `enable_correction=True`, `correction_mode="safe"`) and asserts the exact expected text with no `unknown_cells`.
  - It additionally verifies `04_hindi_1bit_demo.png` fails/has unknown cells with `enable_correction=False` and reports `rules` vs `safe`, and probes `03_hindi_tilted.png` with `use_dipole_pairing=False` and `use_physical_lattice=False`.
  - `04_hindi_1bit_demo.png` contains two dropped dot-4 cells (`011111` -> unknown `011011`) and demonstrates the 2-neighbour Hamming-1 tie resolved by `src/data/ngram_hi.json.gz` under Safe (1A); Rules leaves the cells unknown. If that model is absent, Safe falls back to Rules and cannot resolve the tie.
- IEEE benchmarks should report: dot precision/recall/F1, 6-bit cell accuracy, Devanagari CER and WER, and per-module CPU inference time (ms), saved under `tmp/`.

## 7. UI, Audio, and Keyboard Rules

### Launch and shared state

- `python -m src.m4_ui` starts in **Consumer View** (default).
- `python -m src.m4_ui --mode showcase` or `python -m src.m4_ui --showcase` starts in **Showcase (IEEE) View**.
- Both views share one state; `Ctrl+Shift+R` (or the top-bar `Research View` / `Simple View` button) toggles views live while preserving the loaded image, results, language, output font size, and theme.
- `src/m4_ui.py` orchestrates `run_pipeline_timed(...)` on a daemon worker thread and marshals widget updates with `after(0, ...)`; it must not duplicate OCR or TTS logic.
- UI code must handle missing/unreadable images, missing Piper models, or audio failures gracefully without crashing.
- Top bar provides `A-` / `A+` output font controls (12–36 px, step 2, default 24) and a Light/Dark theme toggle (initial appearance `System`).

### Consumer View

- Large primary actions: `Open Image`, `Read Page`, disabled `Audio (On Hold)`.
- Secondary actions: language dropdown, `Copy Text`, `Save Text (.txt)`, and the `Auto-fix uncertain dots` switch (default ON).
- Consumer View always forces the optimal OCR toggles ON: `use_dipole_pairing=True` and `use_physical_lattice=True` (no ablation controls).
- `Auto-fix uncertain dots` ON maps to `enable_correction=True`; OFF maps to `enable_correction=False`. Consumer View always resolves `correction_mode="safe"` and never exposes or uses another correction mode.

### Showcase (IEEE) View

- Actions: `Load Braille Image`, `Recognize Text`, disabled `Audio (On Hold)`, `Copy Text`, `Save Text (.txt)`, and `Save Overlay (.png)` (enabled only when a result exists and the active tab is `Dot Detection` or `6-Bit Grid`).
- Overlay/preview tabs: `Original Image`, `Dot Detection`, and `6-Bit Grid`; right panel also shows `Recognized Output`, `Reconstructed 6-bit Cells`, and `Unknown cells` count/preview.
- Independent live ablation checkboxes: `Dipole Highlight/Shadow Pairing (m1)`, `Physical-Pitch Lattice Grid (m2)`, and `1-Bit Hindi Context Autocorrect (m3)` (all default ON; m3 checkbox controls `enable_correction`).
- Correction mode selector exposes exactly `Rules` (`"rules"`) and `Safe (1A)` (`"safe"`), default `Safe (1A)`. The selector is disabled when the m3 checkbox is OFF.
- Per-language N-gram status badge shows `N-gram table (<code>): Installed` or `N-gram table (<code>): Rules Fallback` based on the selected language code.
- Status bar in Showcase View shows dot/cell counts, total runtime, and stage timings (`m1`, `m2`, `m3` in ms) when available; Consumer View hides the technical status block.

### Keyboard shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl+O` | Choose/open image |
| `Ctrl+Return` | Recognize page |
| `Ctrl+Shift+C` | Copy recognized text |
| `Ctrl+S` | Save recognized text (`.txt`) |
| `Ctrl+Shift+R` | Toggle Consumer / Showcase view live |

### Audio / TTS status

- Audio is **on hold**: the UI passes `skip_tts=True` to `run_pipeline_timed`, both `Audio (On Hold)` buttons stay disabled, and OCR/text output works without any Piper model.
- `src/m5_tts.py` is currently a stub: `speak_hindi()` creates parent directories and returns the output `Path` without synthesising a WAV yet; `play_wav()` is a no-op.
- Default voice files are expected at `models/hi_IN-pratham-medium.onnx` and `models/hi_IN-pratham-medium.onnx.json` (gitignored).
- When audio resumes, use offline Piper TTS only (`PiperVoice.load` and `voice.synthesize_wav`) with `sounddevice` playback. Never use `pyttsx3` or online APIs.

## 8. Portability and Git

- Never hardcode OS/user paths (`C:\Users\...`, `/home/...`); always use `pathlib.Path` and repo-relative paths.
- Pull the latest `main` before starting new work and keep commits focused.
- Do not commit generated `.wav`, `tmp/`, or model binaries; leave `samples/` PNGs and docs ready for review as requested.
