# Project Rules — Hindi Bharati Braille OCR

Repository: `https://github.com/RajatM24/braile-app.git`

Repository Owner / Maintainer: **Rajat** (manages `main`, PR merges, `AGENTS.md`, and cross-module integration)

## 1. Ownership and Locked APIs

### File Ownership

| Area | Owner | Source File | Test File |
|---|---|---|---|
| m1 dot detection | Rasika | `src/m1_dot_detect.py` | `tests/test_m1.py` |
| m2 grid/cells | Rajat | `src/m2_grid_cells.py` | `tests/test_m2.py` |
| m3 Hindi/Marathi/English/Russian mapping | Rehan | `src/m3_hindi_mapper.py` | `tests/test_m3.py` |
| m3 1-bit correction and N-gram/lexicon loader | Rehan / m3 | `src/m3_corrector.py` | `tests/test_m3_corrector.py` |
| m4 desktop UI | Riya Y | `src/m4_ui.py` | `tests/test_m4_ui.py` or `tests/test_pipeline.py` |
| Pipeline orchestration | Riya Y | `src/pipeline.py` | `tests/test_pipeline.py` |
| Shared contracts (**locked**) | Team-locked (Rajat merges) | `src/contracts.py` | exercised indirectly |
| N-gram model builder | Tooling | `scripts/build_ngram_model.py` | `tests/test_m3_corrector.py` |
| Lexicon builder | Tooling | `scripts/build_lexicon.py` | exercised via Marathi tests |
| Sample fixture generator | Tooling | `scripts/generate_samples.py` | built-in `--verify` gate |
| Generated N-gram tables | Generated/local data | `src/data/ngram_<lang>.json.gz`, `src/data/lexicon_mr.json.gz` | `tests/test_m3_corrector.py`, `tests/test_m3.py` |
| Demo Braille samples | Generated fixtures | `samples/*.png`, `samples/README.md` | `scripts/generate_samples.py --verify` |

- Teammates work on their own feature branch and edit only their assigned files.
- Cross-module integration fixes and PR merges into `main` are coordinated by **Rajat** (repo owner).
- `src/contracts.py` is shared and locked; do not modify it without explicit team agreement.
- Stable cross-module integration tests belong in `tests/test_pipeline.py` (or `tests/test_e2e.py`). One-off experiments belong in `tmp/`.

### Locked Public API

The following signatures are authoritative. `src/contracts.py` defines the shared dataclasses (`DotDetectionResult`, `GridResult`, `TranslationResult`); the functions themselves live in their module files.

```python
detect_dots(image_path: Path) -> DotDetectionResult

dots_to_cells(detection: DotDetectionResult) -> GridResult

bits_to_hindi(
    grid: GridResult,
    enable_correction: bool = True,
    language: str = "hi",
    custom_table: dict[str, str] | None = None,
    model_dir: Path | None = None,
) -> TranslationResult

launch_app() -> None

run_pipeline(
    image_path: Path,
    enable_correction: bool = True,
    language: str = "hi",
) -> tuple[DotDetectionResult, GridResult, TranslationResult]
```

`src/pipeline.py` also exposes the timed helpers used by the UI instead of duplicating pipeline logic:

```python
run_ocr_timed(
    image_path: Path,
    *,
    enable_correction: bool = True,
    language: str = "hi",
) -> tuple[
    tuple[DotDetectionResult, GridResult, TranslationResult],
    dict[str, float],
]

run_pipeline_timed(
    image_path: Path,
    enable_correction: bool = True,
    language: str = "hi",
) -> tuple[
    tuple[DotDetectionResult, GridResult, TranslationResult],
    dict[str, float],
]
```

Their timing dictionaries contain `m1_ms`, `m2_ms`, `m3_ms`, and `total_ms` as non-negative floats. `run_pipeline` and `run_pipeline_timed` return the clean 3-tuple `(DotDetectionResult, GridResult, TranslationResult)` with no extra output path slot.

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

## 3. Languages, Correction, and N-gram Guardrails

### Supported languages and decoders

`bits_to_hindi(..., language=...)` accepts exactly `"hi"`, `"mr"`, `"en"`, and `"ru"` (case/whitespace-normalised); any other code raises `ValueError`. `custom_table={cell: text}` overrides the built-in table for the selected language and decodes literally.

- `"hi"` (default): Hindi Bharati Braille Grade 1 state machine.
- `"mr"`: Marathi Bharati Braille; reuses the same parameterized Devanagari state machine and tables as Hindi, but keeps its own N-gram model and lexicon namespace.
- `"en"`: English Grade 1 (`en-us-g1`), uncontracted letters, digits after the number sign, dot-6 capital indicator, and basic punctuation.
- `"ru"`: Russian Grade 1 (`ru-litbrl` / Angelina Dataset), uncontracted 33 Cyrillic letters including `ё`, digits, capital indicator, and basic punctuation.
- Built-in decoders target **Grade 1 / uncontracted Braille**.

### Error correction

- Correction is toggled only by the boolean `enable_correction` (default `True`). Correction is always conservative Level 1A; there is no correction-mode selector or extra mode argument.
- Level 1A never changes an already-valid Hindi letter cell. Unknown/illegal cells use deterministic repair when exactly one valid Hamming-1 candidate is grammatical in the current state. When a valid active-language N-gram model is installed, ambiguous Hamming-1 candidates are scored using left/right character context (trigram -> bigram -> unigram backoff) and repaired only if the winner exceeds the runner-up by the strict natural-log margin `MIN_MARGIN = 1.0`. If the margin is not met, the original cell remains in `unknown_cells`.
- Marathi additionally uses its exact-language word-frequency lexicon and bounded `_repair_marathi_token*` path for unambiguous single-cell, single-bit valid-token repairs supported by the post-candidate decode (and by the Marathi N-gram model when installed). This path is required for the verified benchmark: without the lexicon and repair path, mean CER degrades `0.0432 -> 0.0583`.
- Clean, already-valid text decodes identically with `enable_correction` on or off.

### Five strict per-language N-gram guardrails

1. **Exact per-language file:** models are read only from `src/data/ngram_<language>.json.gz` (or the explicit `model_dir` equivalent). Each payload must have `schema_version == 1` and its `"language"` metadata equal to the exact requested language code; malformed/corrupt/mismatched files are rejected.
2. **No cross-language fallback:** a missing, corrupt, or mismatched model yields no model and falls back to deterministic non-N-gram repair behaviour for that same language; it never borrows another language's table.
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

Use Python 3.12 with a project-local `.venv`:

```bash
uv venv --python 3.12 .venv --seed
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Run all tools and tests inside `.venv` (or `uv run ...`). Never install dependencies into system Python.

Declared runtime/dev dependencies in `requirements.txt` are limited to `opencv-python`, `numpy`, `customtkinter`, `pillow`, and `pytest`. Add any new third-party package there.

Never commit `.venv/`, caches, model binaries, or `tmp/` artifacts.

## 5. Tests and Commit Gate

- Keep comprehensive `pytest` tests in the matching `tests/test_*.py` file.
- Current full-suite baseline: **317+ passed**.

Before committing, run tests inside `.venv`:

```bash
source .venv/bin/activate
python -m pytest -q
```

Do not commit with failing tests. For UI or tooling changes, also run `python -m compileall -q src tests scripts`.

UI tests must stay headless: never call `app.mainloop()` inside pytest, and skip display-dependent checks if no GUI display is available.

## 6. Manual Artifacts, Samples, Integration, and IEEE Benchmarks

- Put ad-hoc manual scripts, debug PNGs, benchmark tables, and temporary images under `tmp/` (gitignored). Production code in `src/` must never import from `tmp/`.
- The maintained deterministic demo fixture set is the exception: five verified embossed-style PNGs live in `samples/` with `samples/README.md`, generated by `scripts/generate_samples.py`.
- End-to-end integration and benchmark scripts must run the real `detect_dots -> dots_to_cells -> bits_to_hindi` chain (and real `run_pipeline` when testing orchestration) without mocking module internals.
- Synthetic Braille fixtures must document physical geometry (2.4 mm dot spacing, 6.0 mm cell pitch, 10.0 mm line pitch) and fixed random seeds for reproducibility. The sample renderer uses 40 px per 2.4 mm, 100 px cell pitch, 166.67 px line pitch, embossed highlight/shadow dipole pairs on warm textured paper, and fixed per-sample seeds.
- `scripts/generate_samples.py`:
  - Default run generates `samples/01_hindi_clean.png`, `02_marathi_clean.png`, `03_hindi_tilted.png`, `04_hindi_1bit_demo.png`, and `05_english_grade1.png`, then runs the verification gate.
  - `--verify` verifies the existing `samples/*.png` files without rewriting them.
  - The gate runs every sample through real `src.pipeline.run_pipeline(path, language=...)` using the default `enable_correction=True` and asserts the exact expected text with no `unknown_cells`.
  - It additionally verifies `04_hindi_1bit_demo.png` fails/has unknown cells with `enable_correction=False`.
  - `04_hindi_1bit_demo.png` contains two dropped dot-4 cells (`011111` -> unknown `011011`) and demonstrates the 2-neighbour Hamming-1 tie resolved by `src/data/ngram_hi.json.gz` under Level 1A. If that model is absent, the ambiguous cells cannot be resolved and remain in `unknown_cells`.
- Core feature guardrails: keep m1 dipole pairing, deskew, and border filtering (`_hough_candidates` is the zero-candidate fallback); m2 bilinear `_PageWarp` unwarp and physical-pitch lattice; m3 rub-out (`111111`) stripping, Level 1A N-gram tie-breaking, and the Marathi lexicon + `_repair_marathi_token*` path.
- Verified baseline: WhatsApp 5-photo mean CER **0.0432** (`dots=1223`, `unknown=5`); BrailleDoc 14-photo totals `dots=14081`, `unknown=71`. Without the Marathi lexicon and `_repair_marathi_token*`, mean CER degrades to `0.0583`.
- IEEE benchmarks should report: dot precision/recall/F1, 6-bit cell accuracy, Devanagari CER and WER, and per-module CPU inference time (ms), saved under `tmp/`.

## 7. UI and Keyboard Rules

### Launch and state

- `python -m src.m4_ui` launches the Consumer desktop application (default view).
- `python -m src.m4_ui --mode showcase` (or `--showcase`) launches the Showcase View.
- Both views share one state; `Ctrl+Shift+R` (or the top-bar `Research View` / `Simple View` button) toggles views live while preserving the loaded image, results, language, output font size, and theme.
- `src/m4_ui.py` orchestrates `run_pipeline_timed(...)` on a daemon worker thread and marshals widget updates with `after(0, ...)`; it must not duplicate OCR logic.
- UI code must handle missing/unreadable images gracefully without crashing.
- Top bar provides `A-` / `A+` output font controls (12–36 px, step 2, default 24) and a Light/Dark theme toggle (initial appearance `System`).

### Consumer View

- Large primary actions: `Open Image` and `Read Page`.
- Secondary actions: language dropdown, `Copy Text`, `Save Text (.txt)`, and the `Auto-fix uncertain dots` switch (default ON).
- Detection stages always use the optimal settings: highlight/shadow dipole pairing and the physical-pitch lattice are always enabled, with no ablation controls.
- `Auto-fix uncertain dots` ON maps to `enable_correction=True`; OFF maps to `enable_correction=False`. Correction is always conservative Level 1A and no mode selector is exposed.

### Showcase (IEEE) View

- Actions: `Load Braille Image`, `Recognize Text`, `Copy Text`, `Save Text (.txt)`, and `Save Overlay (.png)` (enabled when a result exists and the active tab is `Dot Detection` or `6-Bit Grid`).
- Overlay/preview tabs: `Original Image`, `Dot Detection`, and `6-Bit Grid`; right panel also shows `Recognized Output`, `Reconstructed 6-bit Cells`, and `Unknown cells` count/preview.
- Read-only algorithm notes confirm Dipole Pairing (m1), Physical Lattice (m2), and Level 1A N-gram + Marathi Lexicon Repair (m3) are always active.
- `Auto-fix uncertain dots` switch maps to `enable_correction`; no ablation checkboxes or correction-mode selector.
- Status bar shows dot/cell counts, total runtime, and stage timings (`m1`, `m2`, `m3` in ms).

### Keyboard shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl+O` | Choose/open image |
| `Ctrl+Return` | Recognize page |
| `Ctrl+Shift+C` | Copy recognized text |
| `Ctrl+S` | Save recognized text (`.txt`) |
| `Ctrl+Shift+R` | Toggle Consumer / Showcase view live |

## 8. Portability and Git

- Never hardcode OS/user paths (`C:\Users\...`, `/home/...`); always use `pathlib.Path` and repo-relative paths.
- Pull the latest `main` before starting new work and keep commits focused.
- Do not commit generated artifacts, `tmp/`, or model binaries; leave `samples/` PNGs and docs ready for review as requested.
