"""Tests for character N-gram + Hamming-1 correction (``src/m3_corrector.py``)."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import src.m3_corrector as corrector
import src.m3_hindi_mapper as mapper
from src.contracts import GridResult
from src.m3_hindi_mapper import bits_to_hindi

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "build_ngram_model.py"
_IMAGE = np.zeros((8, 8, 3), dtype=np.uint8)
_SPACE = "000000"


def cell(*dots: int) -> str:
    bits = ["0"] * 6
    for dot in dots:
        bits[dot - 1] = "1"
    return "".join(bits)


K = cell(1, 3)
L = cell(1, 2, 3)
UNKNOWN = cell(2, 3, 5, 6)  # ⠶: Hamming-1 neighbours झ, ट, फ
JH = cell(3, 5, 6)
TT = cell(2, 3, 4, 5, 6)


def _grid(cells: list[str]) -> GridResult:
    return GridResult(lines=[list(cells)], annotated_image=_IMAGE)


def _build_model(
    tmp_path: Path,
    language: str,
    corpus: str,
    *,
    filename: str | None = None,
) -> Path:
    corpus_path = tmp_path / f"corpus_{language}_{len(list(tmp_path.glob('*.txt')))}.txt"
    corpus_path.write_text(corpus, encoding="utf-8")
    output = tmp_path / (filename or f"ngram_{language}.json.gz")
    from scripts.build_ngram_model import build_ngram_model

    build_ngram_model(language, [corpus_path], output)
    return output


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    corrector.clear_model_cache()
    yield
    corrector.clear_model_cache()


# ---------------------------------------------------------------------------
# Builder and model loading / schema validation
# ---------------------------------------------------------------------------


def test_builder_cli_writes_valid_gzipped_schema(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("  कफल   कफल \n कफल  ", encoding="utf-8")
    output = tmp_path / "ngram_hi.json.gz"

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--lang",
            "hi",
            "--input",
            str(corpus),
            "--output",
            str(output),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    with gzip.open(output, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    assert payload["schema_version"] == 1
    assert payload["language"] == "hi"
    assert {"unigrams", "bigrams", "trigrams"} <= set(payload)
    assert "क" in payload["unigrams"]
    assert "कफ" in payload["bigrams"]
    assert "कफल" in payload["trigrams"]
    assert corrector.has_ngram_model("hi", tmp_path) is True
    model = corrector.load_ngram_model("hi", tmp_path)
    assert model.language == "hi"


def test_missing_or_corrupt_model_falls_back_to_rules(tmp_path: Path) -> None:
    assert corrector.has_ngram_model("hi", tmp_path) is False
    assert corrector.get_ngram_model("hi", tmp_path) is None

    corrupt = tmp_path / "ngram_hi.json.gz"
    corrupt.write_bytes(b"not gzip data")
    assert corrector.has_ngram_model("hi", tmp_path) is False
    with pytest.raises(ValueError, match="Corrupted|Invalid|language"):
        corrector.load_ngram_model("hi", tmp_path)

    result = bits_to_hindi(
        _grid([K, UNKNOWN, L]),
        correction_mode="safe",
        model_dir=tmp_path,
    )
    # Without a usable model Level 1A behaves exactly like "rules": the
    # ambiguous cell remains unknown.
    assert result.hindi_text == "कल"
    assert result.unknown_cells == [UNKNOWN]


def test_schema_version_mismatch_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "ngram_hi.json.gz"
    payload = {
        "schema_version": 2,
        "language": "hi",
        "unigrams": {"क": 0.0},
        "bigrams": {},
        "trigrams": {},
    }
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
    with pytest.raises(ValueError, match="schema_version"):
        corrector.load_ngram_model("hi", tmp_path)
    assert corrector.has_ngram_model("hi", tmp_path) is False


def test_lexicon_loader_is_frequency_backed_and_language_isolated(
    tmp_path: Path,
) -> None:
    assert corrector.has_lexicon("mr", tmp_path) is False
    valid = tmp_path / "lexicon_mr.json.gz"
    with gzip.open(valid, "wt", encoding="utf-8") as handle:
        json.dump(
            {
                "schema_version": 1,
                "language": "mr",
                "words": {"आहे": 5},
            },
            handle,
            ensure_ascii=False,
        )
    assert corrector.has_lexicon("mr", tmp_path) is True
    assert corrector.get_lexicon("mr", tmp_path) == {"आहे": 5}

    wrong = tmp_path / "mismatch"
    wrong.mkdir()
    mismatch = wrong / "lexicon_mr.json.gz"
    with gzip.open(mismatch, "wt", encoding="utf-8") as handle:
        json.dump(
            {
                "schema_version": 1,
                "language": "hi",
                "words": {"क": 1},
            },
            handle,
            ensure_ascii=False,
        )
    with pytest.raises(ValueError, match="language mismatch"):
        corrector.load_lexicon("mr", wrong)
    assert corrector.has_lexicon("mr", wrong) is False


# ---------------------------------------------------------------------------
# Level 1A ("safe")
# ---------------------------------------------------------------------------


def test_safe_breaks_multi_neighbour_tie_with_context(tmp_path: Path) -> None:
    _build_model(tmp_path, "hi", "कफल " * 20)

    repaired = bits_to_hindi(
        _grid([K, UNKNOWN, L]),
        correction_mode="safe",
        model_dir=tmp_path,
    )
    assert repaired.hindi_text == "कफल"
    assert repaired.unknown_cells == []

    rules = bits_to_hindi(
        _grid([K, UNKNOWN, L]),
        correction_mode="rules",
        model_dir=tmp_path,
    )
    assert rules.hindi_text == "कल"
    assert rules.unknown_cells == [UNKNOWN]


def test_safe_leaves_unknown_when_margin_not_met(tmp_path: Path) -> None:
    # Equal evidence for फ and ट: top candidate has zero margin over runner-up.
    _build_model(tmp_path, "hi", "कफल कटल कफल कटल")

    result = bits_to_hindi(
        _grid([K, UNKNOWN, L]),
        correction_mode="safe",
        model_dir=tmp_path,
    )
    assert result.hindi_text == "कल"
    assert result.unknown_cells == [UNKNOWN]


def test_safe_never_alters_already_valid_rare_word(tmp_path: Path) -> None:
    _build_model(tmp_path, "hi", "कफल " * 20)

    result = bits_to_hindi(
        _grid([JH, TT]),
        correction_mode="safe",
        model_dir=tmp_path,
    )
    assert result.hindi_text == "झट"
    assert result.unknown_cells == []


def test_safe_without_model_matches_rules(tmp_path: Path) -> None:
    # Reproduces the existing unique-repair case (bare candrabindu -> क).
    broken = [cell(3), cell(1, 3, 4), cell(1, 2, 3)]
    safe = bits_to_hindi(
        _grid(broken),
        correction_mode="safe",
        model_dir=tmp_path,
    )
    rules = bits_to_hindi(
        _grid(broken),
        correction_mode="rules",
        model_dir=tmp_path,
    )
    assert safe.hindi_text == rules.hindi_text == "कमल"
    assert safe.unknown_cells == rules.unknown_cells == []


# ---------------------------------------------------------------------------
# Strict cross-language isolation
# ---------------------------------------------------------------------------


def test_hi_model_renamed_to_mr_is_rejected(tmp_path: Path) -> None:
    _build_model(tmp_path, "hi", "कफल " * 10, filename="ngram_mr.json.gz")
    with pytest.raises(ValueError, match="language mismatch"):
        corrector.load_ngram_model("mr", tmp_path)
    assert corrector.has_ngram_model("mr", tmp_path) is False


def test_mr_falls_back_to_marathi_rules_and_never_touches_hi(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _build_model(tmp_path, "hi", "कफल " * 10)
    calls: list[str] = []
    original_loader = corrector.load_ngram_model

    def recording_loader(language: str, model_dir: Path | None = None):
        calls.append(language)
        return original_loader(language, model_dir)

    monkeypatch.setattr(corrector, "load_ngram_model", recording_loader)

    result = bits_to_hindi(
        _grid([K, UNKNOWN, L]),
        language="mr",
        correction_mode="safe",
        model_dir=tmp_path,
    )

    assert result.hindi_text == "कल"
    assert result.unknown_cells == [UNKNOWN]
    assert calls == ["mr"]
    assert "hi" not in calls


def test_switching_hi_mr_hi_uses_each_language_model_without_cache_bleed(
    tmp_path: Path,
) -> None:
    _build_model(tmp_path, "hi", "कफल " * 20)
    _build_model(tmp_path, "mr", "कटल " * 20)

    hi_first = bits_to_hindi(
        _grid([K, UNKNOWN, L]),
        language="hi",
        correction_mode="safe",
        model_dir=tmp_path,
    )
    mr = bits_to_hindi(
        _grid([K, UNKNOWN, L]),
        language="mr",
        correction_mode="safe",
        model_dir=tmp_path,
    )
    hi_second = bits_to_hindi(
        _grid([K, UNKNOWN, L]),
        language="hi",
        correction_mode="safe",
        model_dir=tmp_path,
    )

    assert hi_first.hindi_text == "कफल"
    assert mr.hindi_text == "कटल"
    assert hi_second.hindi_text == "कफल"

    hi_model = corrector.load_ngram_model("hi", tmp_path)
    mr_model = corrector.load_ngram_model("mr", tmp_path)
    assert hi_model is not mr_model
    assert hi_model.language == "hi"
    assert mr_model.language == "mr"


def test_custom_table_bypasses_builtin_ngram_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _build_model(tmp_path, "hi", "कफल " * 20)

    def explode(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("built-in N-gram models must not load for custom_table")

    monkeypatch.setattr(mapper, "get_ngram_model", explode)

    table = {K: "K", UNKNOWN: "X", L: "L"}
    result = bits_to_hindi(
        _grid([K, UNKNOWN, L]),
        language="hi",
        custom_table=table,
        correction_mode="safe",
        model_dir=tmp_path,
    )
    assert result.hindi_text == "KXL"
    assert result.unknown_cells == []


@pytest.mark.parametrize("mode", ["full", "aggressive"])
def test_invalid_correction_mode_raises_value_error(mode: str) -> None:
    with pytest.raises(ValueError, match="Unsupported correction mode"):
        corrector.validate_correction_mode(mode)

    with pytest.raises(ValueError, match="Unsupported correction mode"):
        bits_to_hindi(_grid([K]), correction_mode=mode)

    with pytest.raises(ValueError, match="Unsupported correction mode"):
        bits_to_hindi(
            _grid([K]),
            enable_correction=False,
            correction_mode=mode,
        )


def test_correction_modes_are_limited_to_rules_and_safe() -> None:
    assert corrector.CORRECTION_MODES == ("rules", "safe")
    assert corrector.SUPPORTED_CORRECTION_MODES == ("rules", "safe")
    assert corrector.DEFAULT_CORRECTION_MODE == "safe"
    assert not hasattr(corrector, "FULL_MARGIN")
    assert not hasattr(corrector, "correct_valid_cell")
