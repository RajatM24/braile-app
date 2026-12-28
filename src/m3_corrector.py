"""Character N-gram language models and conservative 1-bit Braille correction.

This module is intentionally lightweight: it only uses the standard library
(``gzip``, ``json``, ``math``, ``collections`` and ``pathlib``).  It provides
two correction modes for :func:`src.m3_hindi_mapper.bits_to_hindi`:

``"rules"``
    Deterministic 1-bit Hamming-distance (+ grammar) correction identical to
    the historical behaviour.  No N-gram table is loaded.

``"safe"`` (Level 1A, default)
    Never changes an already-valid letter cell.  Unknown cells follow the
    ``"rules"`` path when the exact active language has no N-gram table.  When
    a table is installed, ambiguous Hamming-1 candidates are scored with
    left/right character context and repaired only if the winner beats the
    runner-up by a strict margin (``MIN_MARGIN``).

Language isolation
------------------
A model is looked up *only* at ``data/ngram_<language>.json.gz`` for the exact
language code requested.  The payload must declare ``schema_version == 1`` and
``language == <language>``; otherwise loading is rejected.  Loaded models are
cached by ``(language, resolved_path)`` so no language can ever borrow another
language's statistics.  An optional exact-language word lexicon at
``data/lexicon_<language>.json.gz`` uses the same validation, isolation and
path-keyed caching rules.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

CORRECTION_MODES = ("rules", "safe")
SUPPORTED_CORRECTION_MODES = CORRECTION_MODES
DEFAULT_CORRECTION_MODE = "safe"

# Strict log-probability margin.  Scores are natural logs, so a margin of 1.0
# requires the top candidate to be at least e**1 ~= 2.7x more likely than the
# runner-up.
MIN_MARGIN = 1.0
SAFE_MIN_MARGIN = MIN_MARGIN

# Log-probability assigned to characters/transitions absent from a model.
UNKNOWN_LOGPROB = math.log(1e-6)
MODEL_SCHEMA_VERSION = 1
LEXICON_SCHEMA_VERSION = 1
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "data"

# Cache keyed strictly by (language, resolved model path).
_MODEL_CACHE: dict[tuple[str, Path], "NgramModel"] = {}
# Word frequencies keyed strictly by (language, resolved lexicon path).
_LEXICON_CACHE: dict[tuple[str, Path], dict[str, int]] = {}


class NgramModel:
    """Loaded character unigram/bigram/trigram log-probability model."""

    __slots__ = ("language", "path", "unigrams", "bigrams", "trigrams")

    def __init__(
        self,
        *,
        language: str,
        path: Path,
        unigrams: dict[str, float],
        bigrams: dict[str, float],
        trigrams: dict[str, float],
    ) -> None:
        self.language = language
        self.path = Path(path)
        self.unigrams = unigrams
        self.bigrams = bigrams
        self.trigrams = trigrams


__all__ = [
    "CORRECTION_MODES",
    "SUPPORTED_CORRECTION_MODES",
    "DEFAULT_CORRECTION_MODE",
    "DEFAULT_MODEL_DIR",
    "MIN_MARGIN",
    "SAFE_MIN_MARGIN",
    "MODEL_SCHEMA_VERSION",
    "LEXICON_SCHEMA_VERSION",
    "NgramModel",
    "validate_correction_mode",
    "normalise_language",
    "normalize_language",
    "ngram_model_path",
    "model_path_for",
    "lexicon_path",
    "load_ngram_model",
    "get_ngram_model",
    "has_ngram_model",
    "load_lexicon",
    "get_lexicon",
    "has_lexicon",
    "clear_lexicon_cache",
    "clear_model_cache",
    "hamming_neighbours",
    "hamming_neighbors",
    "valid_neighbours",
    "score_sequence",
    "score_candidate_text",
    "correct_unknown_cell",
]


# ---------------------------------------------------------------------------
# Validation and model loading
# ---------------------------------------------------------------------------


def validate_correction_mode(mode: str) -> str:
    """Validate and return a normalised correction mode.

    Unknown/non-string modes raise :class:`ValueError`.
    """

    if not isinstance(mode, str):
        raise ValueError(
            f"Unsupported correction mode {mode!r}. "
            f"Supported: {', '.join(CORRECTION_MODES)}."
        )
    normalised = mode.strip().lower()
    if normalised not in CORRECTION_MODES:
        raise ValueError(
            f"Unsupported correction mode {mode!r}. "
            f"Supported: {', '.join(CORRECTION_MODES)}."
        )
    return normalised


def normalise_language(language: str) -> str:
    """Validate a language code used to locate a model file."""

    if not isinstance(language, str):
        raise ValueError(f"Invalid language code for N-gram model: {language!r}")
    code = language.strip().lower()
    if not code or any(
        character not in "abcdefghijklmnopqrstuvwxyz0123456789_-"
        for character in code
    ):
        raise ValueError(f"Invalid language code for N-gram model: {language!r}")
    return code


normalize_language = normalise_language


def ngram_model_path(language: str, model_dir: Path | None = None) -> Path:
    """Return the only path a model for *language* may be loaded from."""

    code = normalise_language(language)
    directory = DEFAULT_MODEL_DIR if model_dir is None else Path(model_dir)
    return directory / f"ngram_{code}.json.gz"


model_path_for = ngram_model_path


def lexicon_path(language: str, model_dir: Path | None = None) -> Path:
    """Return the only path a word lexicon for *language* may be loaded from."""

    code = normalise_language(language)
    directory = DEFAULT_MODEL_DIR if model_dir is None else Path(model_dir)
    return directory / f"lexicon_{code}.json.gz"


def clear_lexicon_cache() -> None:
    """Clear the loaded-lexicon cache (useful for tests and tooling)."""

    _LEXICON_CACHE.clear()


def clear_model_cache() -> None:
    """Clear the loaded model and lexicon caches (useful for tests/tooling)."""

    _MODEL_CACHE.clear()
    _LEXICON_CACHE.clear()


def _table_from_payload(
    payload: dict[str, object],
    plural: str,
    singular: str,
    language: str,
    path: Path,
) -> dict[str, float]:
    candidates = (
        plural,
        singular,
        f"{plural}_logprobs",
        f"{singular}_logprobs",
    )
    raw: object = None
    for key in candidates:
        if key in payload:
            raw = payload[key]
            break
    if not isinstance(raw, dict):
        raise ValueError(
            f"Invalid N-gram model for language {language!r} at {path}: "
            f"missing or malformed '{plural}' table."
        )
    table: dict[str, float] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ValueError(
                f"Invalid N-gram model for language {language!r} at {path}: "
                "non-string N-gram key."
            )
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
        ):
            raise ValueError(
                f"Invalid N-gram model for language {language!r} at {path}: "
                f"non-numeric log-probability for {key!r}."
            )
        table[key] = float(value)
    return table


def _load_uncached(language: str, path: Path) -> NgramModel:
    if not path.is_file():
        raise FileNotFoundError(
            f"N-gram model for language {language!r} not found: {path}"
        )

    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (
        OSError,
        EOFError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        gzip.BadGzipFile,
    ) as exc:
        raise ValueError(
            f"Corrupted N-gram model for language {language!r} at {path}: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise ValueError(
            f"Invalid N-gram model for language {language!r} at {path}: "
            "top-level JSON value must be an object."
        )

    schema_version = payload.get("schema_version")
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version != MODEL_SCHEMA_VERSION
    ):
        raise ValueError(
            f"Unsupported N-gram model schema_version "
            f"{schema_version!r} for language {language!r} at {path}; "
            f"expected {MODEL_SCHEMA_VERSION}."
        )

    payload_language = payload.get("language")
    if payload_language != language:
        raise ValueError(
            f"N-gram model language mismatch at {path}: "
            f"expected {language!r}, found {payload_language!r}."
        )

    unigrams = _table_from_payload(payload, "unigrams", "unigram", language, path)
    bigrams = _table_from_payload(payload, "bigrams", "bigram", language, path)
    trigrams = _table_from_payload(payload, "trigrams", "trigram", language, path)

    return NgramModel(
        language=language,
        path=path,
        unigrams=unigrams,
        bigrams=bigrams,
        trigrams=trigrams,
    )


def load_ngram_model(
    language: str,
    model_dir: Path | None = None,
) -> NgramModel:
    """Load and validate the exact model for *language*.

    Raises:
        FileNotFoundError: If ``ngram_<language>.json.gz`` is absent.
        ValueError: If the file is corrupted, has an unsupported schema, or
            declares a different language.
    """

    code = normalise_language(language)
    path = ngram_model_path(code, model_dir)
    resolved = path.resolve()
    key = (code, resolved)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    model = _load_uncached(code, path)
    _MODEL_CACHE[key] = model
    return model


def get_ngram_model(
    language: str,
    model_dir: Path | None = None,
) -> NgramModel | None:
    """Return the exact-language model, or ``None`` on missing/corrupt files.

    Invalid or cross-language files are rejected and never replaced by another
    language's model.
    """

    try:
        return load_ngram_model(language, model_dir)
    except (OSError, ValueError):
        return None


def has_ngram_model(language: str, model_dir: Path | None = None) -> bool:
    """Return whether a valid N-gram table is installed for *language*."""

    try:
        return get_ngram_model(language, model_dir) is not None
    except (OSError, ValueError):
        return False


def _load_lexicon_uncached(language: str, path: Path) -> dict[str, int]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Lexicon for language {language!r} not found: {path}"
        )

    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (
        OSError,
        EOFError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        gzip.BadGzipFile,
    ) as exc:
        raise ValueError(
            f"Corrupted lexicon for language {language!r} at {path}: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise ValueError(
            f"Invalid lexicon for language {language!r} at {path}: "
            "top-level JSON value must be an object."
        )

    schema_version = payload.get("schema_version")
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version != LEXICON_SCHEMA_VERSION
    ):
        raise ValueError(
            f"Unsupported lexicon schema_version "
            f"{schema_version!r} for language {language!r} at {path}; "
            f"expected {LEXICON_SCHEMA_VERSION}."
        )

    payload_language = payload.get("language")
    if payload_language != language:
        raise ValueError(
            f"Lexicon language mismatch at {path}: "
            f"expected {language!r}, found {payload_language!r}."
        )

    raw_words = payload.get("words")
    if not isinstance(raw_words, dict):
        raise ValueError(
            f"Invalid lexicon for language {language!r} at {path}: "
            "missing or malformed 'words' table."
        )
    words: dict[str, int] = {}
    for word, count in raw_words.items():
        if not isinstance(word, str) or not word:
            raise ValueError(
                f"Invalid lexicon for language {language!r} at {path}: "
                "word keys must be non-empty strings."
            )
        if (
            not isinstance(count, int)
            or isinstance(count, bool)
            or count < 1
        ):
            raise ValueError(
                f"Invalid lexicon for language {language!r} at {path}: "
                f"frequency for {word!r} must be a positive integer."
            )
        words[word] = count
    return words


def load_lexicon(
    language: str,
    model_dir: Path | None = None,
) -> dict[str, int]:
    """Load and validate the exact-language word-frequency lexicon.

    Raises:
        FileNotFoundError: If ``lexicon_<language>.json.gz`` is absent.
        ValueError: If the file is corrupted, has an unsupported schema, or
            declares a different language.
    """

    code = normalise_language(language)
    path = lexicon_path(code, model_dir)
    resolved = path.resolve()
    key = (code, resolved)
    cached = _LEXICON_CACHE.get(key)
    if cached is not None:
        return cached

    words = _load_lexicon_uncached(code, path)
    _LEXICON_CACHE[key] = words
    return words


def get_lexicon(
    language: str,
    model_dir: Path | None = None,
) -> dict[str, int] | None:
    """Return the exact-language word lexicon, or ``None`` if unavailable."""

    try:
        return load_lexicon(language, model_dir)
    except (OSError, ValueError):
        return None


def has_lexicon(language: str, model_dir: Path | None = None) -> bool:
    """Return whether a valid word lexicon is installed for *language*."""

    try:
        return get_lexicon(language, model_dir) is not None
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Hamming helpers and N-gram scoring
# ---------------------------------------------------------------------------


def hamming_neighbours(cell: str) -> list[str]:
    """Return the six 6-bit patterns one bit away from *cell*."""

    if not isinstance(cell, str) or len(cell) != 6:
        return []
    neighbours: list[str] = []
    for position in range(6):
        flipped = "1" if cell[position] == "0" else "0"
        neighbours.append(cell[:position] + flipped + cell[position + 1 :])
    return neighbours


hamming_neighbors = hamming_neighbours


def valid_neighbours(cell: str, valid_cells: frozenset[str] | set[str]) -> list[str]:
    """Return Hamming-1 neighbours of *cell* that belong to *valid_cells*."""

    return [
        candidate
        for candidate in hamming_neighbours(cell)
        if candidate in valid_cells
    ]


def score_sequence(model: NgramModel, text: str) -> float:
    """Score *text* with trigram -> bigram -> unigram backoff."""

    total = 0.0
    for index, character in enumerate(text):
        if index >= 2:
            trigram = text[index - 2 : index + 1]
            value = model.trigrams.get(trigram)
            if value is not None:
                total += value
                continue
        if index >= 1:
            bigram = text[index - 1 : index + 1]
            value = model.bigrams.get(bigram)
            if value is not None:
                total += value
                continue
        total += model.unigrams.get(character, UNKNOWN_LOGPROB)
    return total


def score_candidate_text(
    model: NgramModel,
    candidate_text: str,
    left_context: str = "",
    right_context: str = "",
) -> float:
    """Score *candidate_text* inside its left/right decoded character context."""

    left = (left_context or "")[-2:]
    right = (right_context or "")[:2]
    return score_sequence(model, left + candidate_text + right)


def _matching_model(
    language: str,
    model: NgramModel | None,
) -> NgramModel | None:
    """Return *model* only when it belongs to exactly *language*."""

    if model is None:
        return None
    if not isinstance(model, NgramModel):
        return None
    try:
        code = normalise_language(language)
    except ValueError:
        return None
    if model.language != code:
        return None
    return model


# ---------------------------------------------------------------------------
# Correction decisions
# ---------------------------------------------------------------------------


def correct_unknown_cell(
    cell: str,
    *,
    language: str,
    valid_cells: frozenset[str] | set[str],
    mode: str = DEFAULT_CORRECTION_MODE,
    model: NgramModel | None = None,
    candidate_texts: dict[str, str] | None = None,
    rules_candidate: str | None = None,
    left_context: str = "",
    right_context: str = "",
    right_contexts: dict[str, str] | None = None,
    min_margin: float = MIN_MARGIN,
) -> str | None:
    """Choose a Hamming-1 repair for an unknown cell under *mode*.

    ``candidate_texts`` maps the active language's legal candidate cells to
    their decoded text; only candidates that are also Hamming-1 neighbours of
    *cell* and present in ``valid_cells`` are considered.
    """

    mode = validate_correction_mode(mode)
    if mode == "rules":
        return rules_candidate

    model = _matching_model(language, model)
    neighbours = valid_neighbours(cell, valid_cells)
    if not neighbours:
        return rules_candidate

    if candidate_texts is None:
        legal = {neighbour: neighbour for neighbour in neighbours}
    else:
        legal = {
            neighbour: candidate_texts[neighbour]
            for neighbour in neighbours
            if neighbour in candidate_texts
        }

    if not legal:
        return rules_candidate

    if len(legal) == 1:
        # A single legal Hamming-1 neighbour is always repaired, matching the
        # deterministic rules path.
        return next(iter(legal))

    if model is None:
        return rules_candidate

    scored = sorted(
        (
            (
                score_candidate_text(
                    model,
                    text,
                    left_context=left_context,
                    right_context=(
                        right_contexts.get(candidate, right_context)
                        if right_contexts is not None
                        else right_context
                    ),
                ),
                candidate,
            )
            for candidate, text in legal.items()
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    top_score, top_candidate = scored[0]
    runner_up_score = scored[1][0]
    if top_score - runner_up_score > min_margin:
        return top_candidate
    return None
