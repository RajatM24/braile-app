"""Bharati Braille (Hindi), English and Russian 6-bit cell decoder.

Turns the per-line cell lists produced by ``src/m2_grid_cells.py`` into
UTF-8 text.  The default ``language="hi"`` path follows the national Bharati
Braille standard for Hindi (the charts in UNESCO *World Braille Usage* /
IS 5017) and the project-wide cell convention documented in ``AGENTS.md``:
six characters ``"0"``/``"1"`` in standard dot order

    position : 1 2 3 4 5 6
    layout   : 1 4
               2 5
               3 6

so ``"100000"`` raises dot 1 and ``"000000"`` is a word space.

Multi-language support
----------------------
``bits_to_hindi(..., language=...)`` selects a built-in mapping table:

* ``"hi"`` (default) -- Bharati Braille Hindi Grade 1, with the full
  Devanagari state machine and 1-bit orthographic corrector described below.
* ``"mr"`` -- Marathi Devanagari using the same Bharati tables, with its own
  independent N-gram model lookup (never shared with Hindi).
* ``"en"`` -- standard English Grade 1 Braille (``en-us-g1``): letters
  ``a``-``z``, digits after the number sign ``⠼``, dot-6 capital indicator,
  basic punctuation and spaces.
* ``"ru"`` -- standard Russian Grade 1 Braille (``ru-litbrl`` / Angelina
  Dataset): the 33 Cyrillic letters including ``ё``, digits, capital
  indicator, basic punctuation and spaces.

A caller may also pass ``custom_table={cell: text}`` to decode with an
arbitrary 6-bit dictionary; it takes precedence over the built-in table for
the selected language.  Unknown language codes raise :class:`ValueError`.

Why a state machine?
--------------------
Bharati Braille linearises the Devanagari abugida:

* every consonant cell already carries the inherent vowel ``a``
  (``⠅`` = क / *ka*),
* vowels are written as full letters *after* the consonant
  (``⠅⠊`` = कि, never ``⠅`` + a print matra),
* the halant ``⠈`` (dot 4) removes the inherent vowel of the *following*
  consonant, which is how consonant clusters are written (``⠈⠎⠞`` = स्त:
  the halant precedes the consonant that loses its vowel).

The same cell therefore means different things depending on what came
before it: ``⠑`` is the independent vowel ए after a space but the
dependent matra े directly after a consonant.  ``_LineDecoder`` keeps a
single bit of context (``after_consonant``) plus a few flags (numeric
mode, dangling pointing prefix, pending prefix virama) to resolve this.

Ambiguities and how they are resolved
-------------------------------------
Bharati Braille deliberately reuses cells (a letter may also be a
punctuation mark; ``⠼`` is both ण and the number sign).  This decoder
resolves them as follows:

* ``⠼`` (3456) is a number sign only at the start of a word *and* when a
  digit cell follows; anywhere else it is the consonant ण.  This mirrors
  real usage (numbers are stand-alone tokens) and keeps words such as
  गणित (⠛⠼⠊⠞) readable.
* ``⠂`` is read as a comma rather than avagraha, ``⠒`` as ञ rather than a
  colon, ``⠴`` as झ rather than a closing quote and ``⠖`` as फ rather than
  an exclamation mark: the letters are required by the alphabet contract,
  the punctuation marks are rare.
* ``⠲`` is both the danda and the Braille full stop, so it is emitted as
  "।".  A literal "." is produced for the decimal point ``⠨`` inside
  numeric mode, and ``⠲⠲`` is emitted as the double danda "॥".

Error correction
----------------
``bits_to_hindi(grid, enable_correction=True)`` adds a conservative
orthographic corrector.  It is consulted only when a cell is unknown or when a
valid cell sits in an illegal context (for example a bare candrabindu/anusvara
or a dangling halant with no base consonant).  It generates the six
Hamming-distance-1 neighbours, scores them with the current Devanagari state,
and applies a repair only when exactly one candidate is both valid and
grammatical.  Ambiguous repairs are never guessed: the original cell stays in
``unknown_cells``.  Clean text decodes identically with the flag on or off.

``correction_mode`` selects ``"rules"`` (historical deterministic repair) or
``"safe"`` (Level 1A, default: N-gram context tie-breaking for unknown cells
only).  In Safe mode, Marathi additionally uses an optional exact-language
word-frequency lexicon for bounded single-cell, single-bit valid-token repair
when the replacement is unambiguous and supported by the fresh post-candidate
decode (and by the Marathi N-gram model when installed).  N-gram tables and
lexicons are looked up strictly per active language through
:mod:`src.m3_corrector`.
"""

import math
from pathlib import Path

from src.contracts import GridResult, TranslationResult
from src.m3_corrector import (
    DEFAULT_CORRECTION_MODE,
    MIN_MARGIN,
    NgramModel,
    correct_unknown_cell,
    get_lexicon,
    get_ngram_model,
    hamming_neighbours,
    score_sequence,
    validate_correction_mode,
)


# ---------------------------------------------------------------------------
# Cell construction helpers
# ---------------------------------------------------------------------------
def _cell(*dots: int) -> str:
    """Return the 6-character bit string for the given standard dot numbers.

    Dot numbers use the universal Braille numbering (1 top-left ... 6
    bottom-right), matching ``AGENTS.md``.  ``_cell()`` is a blank cell.
    """
    bits = ["0"] * 6
    for dot in dots:
        bits[dot - 1] = "1"
    return "".join(bits)


def _is_cell(value: object) -> bool:
    """True when *value* is a well-formed 6-bit cell string."""
    return (
        isinstance(value, str)
        and len(value) == 6
        and all(bit in "01" for bit in value)
    )


# ---------------------------------------------------------------------------
# Structural cells
# ---------------------------------------------------------------------------
SPACE = _cell()                     # ⠀ word separator (contract: "000000")
HALANT = _cell(4)                   # ⠈ virama / halant
ANUSVARA = _cell(5, 6)              # ⠰ anusvara (ं) - also the letter sign
VISARGA = _cell(6)                  # ⠠ visarga (ः)
CHANDRABINDU = _cell(3)             # ⠄ candrabindu (ँ)
POINTING = _cell(5)                 # ⠐ pointing / nukta prefix
NUMBER_SIGN = _cell(3, 4, 5, 6)     # ⠼ numeric indicator
DECIMAL_POINT = _cell(4, 6)         # ⠨ decimal point inside numeric mode
DANDA = _cell(2, 5, 6)              # ⠲ danda, the Hindi full stop
LETTER_SIGN = ANUSVARA              # ⠰ ends numeric mode (same cell)

VIRAMA = "\u094D"                   # ्
NUKTA = "\u093C"                    # ़ (combining nukta)


# ---------------------------------------------------------------------------
# Vowels: independent letters and dependent matras share the same cells
# ---------------------------------------------------------------------------
VOWEL_A = _cell(1)                  # ⠁ अ / inherent vowel after a consonant

INDEPENDENT_VOWELS: dict[str, str] = {
    VOWEL_A: "अ",
    _cell(3, 4, 5): "आ",
    _cell(2, 4): "इ",
    _cell(3, 5): "ई",
    _cell(1, 3, 6): "उ",
    _cell(1, 2, 5, 6): "ऊ",
    _cell(2, 6): "ऎ",              # short e, kept for completeness
    _cell(1, 5): "ए",
    _cell(3, 4): "ऐ",
    _cell(1, 3, 4, 6): "ऒ",        # short o, kept for completeness
    _cell(1, 3, 5): "ओ",
    _cell(2, 4, 6): "औ",
}

MATRAS: dict[str, str] = {
    _cell(3, 4, 5): "\u093E",       # ा
    _cell(2, 4): "\u093F",          # ि
    _cell(3, 5): "\u0940",          # ी
    _cell(1, 3, 6): "\u0941",       # ु
    _cell(1, 2, 5, 6): "\u0942",    # ू
    _cell(2, 6): "\u0946",          # ॆ
    _cell(1, 5): "\u0947",          # े
    _cell(3, 4): "\u0948",          # ै
    _cell(1, 3, 4, 6): "\u094A",    # ॊ
    _cell(1, 3, 5): "\u094B",       # ो
    _cell(2, 4, 6): "\u094C",       # ौ
}

# Marathi uses candra-o (ॉ / ऑ) for the 101101 cell rather than short o.
MARATHI_INDEPENDENT_VOWELS: dict[str, str] = {
    **INDEPENDENT_VOWELS,
    _cell(1, 3, 4, 6): "\u0911",    # ऑ
}
MARATHI_MATRAS: dict[str, str] = {
    **MATRAS,
    _cell(1, 3, 4, 6): "\u0949",    # ॉ
}


# ---------------------------------------------------------------------------
# Consonants (क ... ह, plus the Bharati single-cell letters)
# ---------------------------------------------------------------------------
CONSONANTS: dict[str, str] = {
    _cell(1, 3): "क",
    _cell(4, 6): "ख",
    _cell(1, 2, 4, 5): "ग",
    _cell(1, 2, 6): "घ",
    _cell(3, 4, 6): "ङ",
    _cell(1, 4): "च",
    _cell(1, 6): "छ",
    _cell(2, 4, 5): "ज",
    _cell(3, 5, 6): "झ",
    _cell(2, 5): "ञ",
    _cell(2, 3, 4, 5, 6): "ट",
    _cell(2, 4, 5, 6): "ठ",
    _cell(1, 2, 4, 6): "ड",
    _cell(1, 2, 3, 4, 5, 6): "ढ",
    _cell(3, 4, 5, 6): "ण",         # same cell as the number sign
    _cell(2, 3, 4, 5): "त",
    _cell(1, 4, 5, 6): "थ",
    _cell(1, 4, 5): "द",
    _cell(2, 3, 4, 6): "ध",
    _cell(1, 3, 4, 5): "न",
    _cell(1, 2, 3, 4): "प",
    _cell(2, 3, 5): "फ",
    _cell(1, 2): "ब",
    _cell(4, 5): "भ",
    _cell(1, 3, 4): "म",
    _cell(1, 3, 4, 5, 6): "य",
    _cell(1, 2, 3, 5): "र",
    _cell(1, 2, 3): "ल",
    _cell(4, 5, 6): "ळ",
    _cell(1, 2, 3, 6): "व",
    _cell(1, 4, 6): "श",
    _cell(1, 2, 3, 4, 6): "ष",
    _cell(2, 3, 4): "स",
    _cell(1, 2, 5): "ह",
    # letters with a dedicated Bharati cell
    _cell(1, 2, 3, 4, 5): "क्ष",
    _cell(1, 5, 6): "ज्ञ",
    _cell(1, 2, 4, 5, 6): "ड" + NUKTA,   # ड़
    _cell(1, 3, 5, 6): "ज" + NUKTA,      # ज़
    _cell(1, 2, 4): "फ" + NUKTA,         # फ़
}


# ---------------------------------------------------------------------------
# Two-cell sequences: pointing prefix ⠐ / ⠠
# ---------------------------------------------------------------------------
PREFIX_VOWELS: dict[tuple[str, str], tuple[str, str]] = {
    # (prefix, vowel cell) -> (independent vowel, matra)
    (POINTING, _cell(1, 2, 3, 5)): ("ऋ", "\u0943"),      # ऋ / ृ
    (POINTING, _cell(1, 2, 3)): ("ऌ", "\u0962"),         # ऌ / ॢ
    (VISARGA, _cell(1, 2, 3, 5)): ("ॠ", "\u0944"),       # ॠ / ॄ
    (VISARGA, _cell(1, 2, 3)): ("ॡ", "\u0963"),          # ॡ / ॣ
}

PREFIX_CONSONANTS: dict[tuple[str, str], str] = {
    # print letters formed by adding a nukta: pointing + base consonant
    (POINTING, _cell(1, 3)): "क" + NUKTA,                # क़
    (POINTING, _cell(4, 6)): "ख" + NUKTA,                # ख़
    (POINTING, _cell(1, 2, 4, 5)): "ग" + NUKTA,          # ग़
    (POINTING, _cell(1, 2, 4, 5, 6)): "ढ" + NUKTA,       # ढ़
    (POINTING, _cell(1, 3, 4, 5, 6)): "य" + NUKTA,       # य़
    (POINTING, _cell(2, 4, 5)): "ज" + NUKTA,             # ज़ (alias of ⠵)
}


# ---------------------------------------------------------------------------
# Digits (international convention: ⠼ then the cells of a-j) and punctuation
# ---------------------------------------------------------------------------
DIGITS: dict[str, str] = {
    _cell(1): "1",
    _cell(1, 2): "2",
    _cell(1, 4): "3",
    _cell(1, 4, 5): "4",
    _cell(1, 5): "5",
    _cell(1, 2, 4): "6",
    _cell(1, 2, 4, 5): "7",
    _cell(1, 2, 5): "8",
    _cell(2, 4): "9",
    _cell(2, 4, 5): "0",
}

PUNCTUATION: dict[str, str] = {
    _cell(2): ",",          # ⠂ comma (also avagraha; comma wins)
    _cell(2, 3, 6): "?",    # ⠦ question mark
    _cell(2, 3): ";",       # ⠆ semicolon
    _cell(3, 6): "-",       # ⠤ hyphen
}


# ---------------------------------------------------------------------------
# English Grade 1 (en-us-g1) and Russian Grade 1 (ru-litbrl) tables
# ---------------------------------------------------------------------------
# Both alphabets use the international 6-bit assignments.  Digits are the
# a-j cells after the shared number sign ⠼ (``NUMBER_SIGN``), and dot 6 is
# the capital indicator.
CAPITAL_SIGN = _cell(6)             # ⠠ capitalises the next letter

ENGLISH_LETTERS: dict[str, str] = {
    _cell(1): "a",
    _cell(1, 2): "b",
    _cell(1, 4): "c",
    _cell(1, 4, 5): "d",
    _cell(1, 5): "e",
    _cell(1, 2, 4): "f",
    _cell(1, 2, 4, 5): "g",
    _cell(1, 2, 5): "h",
    _cell(2, 4): "i",
    _cell(2, 4, 5): "j",
    _cell(1, 3): "k",
    _cell(1, 2, 3): "l",
    _cell(1, 3, 4): "m",
    _cell(1, 3, 4, 5): "n",
    _cell(1, 3, 5): "o",
    _cell(1, 2, 3, 4): "p",
    _cell(1, 2, 3, 4, 5): "q",
    _cell(1, 2, 3, 5): "r",
    _cell(2, 3, 4): "s",
    _cell(2, 3, 4, 5): "t",
    _cell(1, 3, 6): "u",
    _cell(1, 2, 3, 6): "v",
    _cell(2, 4, 5, 6): "w",
    _cell(1, 3, 4, 6): "x",
    _cell(1, 3, 4, 5, 6): "y",
    _cell(1, 3, 5, 6): "z",
}

RUSSIAN_LETTERS: dict[str, str] = {
    _cell(1): "а",
    _cell(1, 2): "б",
    _cell(2, 4, 5, 6): "в",
    _cell(1, 2, 4, 5): "г",
    _cell(1, 4, 5): "д",
    _cell(1, 5): "е",
    _cell(1, 6): "ё",
    _cell(2, 4, 5): "ж",
    _cell(1, 3, 5, 6): "з",
    _cell(2, 4): "и",
    _cell(1, 2, 3, 4, 6): "й",
    _cell(1, 3): "к",
    _cell(1, 2, 3): "л",
    _cell(1, 3, 4): "м",
    _cell(1, 3, 4, 5): "н",
    _cell(1, 3, 5): "о",
    _cell(1, 2, 3, 4): "п",
    _cell(1, 2, 3, 5): "р",
    _cell(2, 3, 4): "с",
    _cell(2, 3, 4, 5): "т",
    _cell(1, 3, 6): "у",
    _cell(1, 2, 4): "ф",
    _cell(1, 2, 5): "х",
    _cell(1, 4): "ц",
    _cell(1, 2, 3, 4, 5): "ч",
    _cell(1, 5, 6): "ш",
    _cell(1, 3, 4, 6): "щ",
    _cell(1, 2, 3, 5, 6): "ъ",
    _cell(2, 3, 4, 6): "ы",
    _cell(2, 3, 4, 5, 6): "ь",
    _cell(2, 4, 6): "э",
    _cell(1, 2, 5, 6): "ю",
    _cell(1, 2, 4, 6): "я",
}

# Basic punctuation shared by the English and Russian Grade 1 tables.
ALPHABETIC_PUNCTUATION: dict[str, str] = {
    _cell(2, 5, 6): ".",    # ⠲ full stop
    _cell(2): ",",          # ⠂ comma
    _cell(2, 3, 6): "?",    # ⠦ question mark
    _cell(2, 3, 5): "!",    # ⠖ exclamation mark
    _cell(3, 6): "-",       # ⠤ hyphen
    _cell(3): "'",          # ⠄ apostrophe
}

_SUPPORTED_LANGUAGES = frozenset({"hi", "mr", "en", "ru"})



# ---------------------------------------------------------------------------
# Conservative 1-bit Hamming-distance error correction
# ---------------------------------------------------------------------------
# Every 6-bit pattern that the decoder can legitimately produce.  Correction
# candidates must belong to this set, so a "repair" can never invent a cell
# that the Bharati Braille tables do not define.
_ALL_VALID_CELLS: frozenset[str] = frozenset(
    {
        *INDEPENDENT_VOWELS,
        *MATRAS,
        *CONSONANTS,
        *DIGITS,
        *PUNCTUATION,
        SPACE,
        HALANT,
        ANUSVARA,
        VISARGA,
        CHANDRABINDU,
        POINTING,
        NUMBER_SIGN,
        DECIMAL_POINT,
        DANDA,
    }
)

_PREFIX_VOWEL_FOLLOWERS: frozenset[str] = frozenset(
    following for (_prefix, following) in PREFIX_VOWELS
)
_PREFIX_CONSONANT_FOLLOWERS: frozenset[str] = frozenset(
    following for (_prefix, following) in PREFIX_CONSONANTS
)


def _as_cell_list(cells: object) -> list[object]:
    """Return cells as a list, wrapping non-iterable values as one cell."""

    try:
        return list(cells)  # type: ignore[arg-type]
    except TypeError:
        return [cells]


def _cell_dot_count(value: object) -> int:
    """Return raised-dot count for a well-formed cell, else ``-1``."""

    if isinstance(value, str) and _is_cell(value):
        return value.count("1")
    return -1


def _strip_erasure_runs(items: list[object]) -> list[object]:
    """Remove Braille strike-out / rub-out cell runs from a line.

    A run is treated as an erasure when it contains three or more consecutive
    high-density (5-6 raised dots) cells and at least one full ``111111``
    cell.  Requiring a full cell keeps legitimate 5-dot Marathi clusters from
    being mistaken for strike-outs.  The run is then extended over immediately
    adjacent 4+ dot cells in the same word so a dense struck-out cluster like
    ``गपपढढढणक्षढष`` is removed as a whole rather than leaving surrounding
    fragments.  Spaces adjacent to a removed span are trimmed only at line
    edges or when duplicated, preserving a single boundary between surviving
    tokens on both sides.
    """

    count = len(items)
    if count < 3:
        return items
    dot_counts = [_cell_dot_count(item) for item in items]
    drop = [False] * count

    index = 0
    while index < count:
        if dot_counts[index] < 5:
            index += 1
            continue
        run_end = index
        while run_end < count and dot_counts[run_end] >= 5:
            run_end += 1
        if run_end - index < 3 or not any(
            items[position] == "111111" for position in range(index, run_end)
        ):
            index = run_end
            continue

        span_start = index
        span_end = run_end
        while span_start > 0 and dot_counts[span_start - 1] >= 4:
            span_start -= 1
        while span_end < count and dot_counts[span_end] >= 4:
            span_end += 1
        for position in range(span_start, span_end):
            drop[position] = True
        index = run_end

    if not any(drop):
        return items

    def _surviving_token(start: int, end: int) -> bool:
        return any(
            not drop[position] and items[position] != SPACE
            for position in range(start, end)
        )

    drop_separator = [False] * count
    position = 0
    while position < count:
        if not drop[position]:
            position += 1
            continue
        span_start = position
        while position < count and drop[position]:
            position += 1
        span_end = position

        survives_before = _surviving_token(0, span_start)
        survives_after = _surviving_token(span_end, count)
        prev_is_space = (
            span_start > 0
            and items[span_start - 1] == SPACE
            and dot_counts[span_start - 1] == 0
        )
        next_is_space = (
            span_end < count
            and items[span_end] == SPACE
            and dot_counts[span_end] == 0
        )

        if not survives_before and prev_is_space:
            drop_separator[span_start - 1] = True
        if not survives_after and next_is_space:
            drop_separator[span_end] = True
        if not survives_before and next_is_space:
            drop_separator[span_end] = True
        if not survives_after and prev_is_space:
            drop_separator[span_start - 1] = True
        if survives_before and survives_after and prev_is_space and next_is_space:
            drop_separator[span_end] = True

    return [
        item
        for position, item in enumerate(items)
        if not drop[position] and not drop_separator[position]
    ]


def _is_devanagari_word(text: str) -> bool:
    """True when *text* is a plain Devanagari word (no danda or digits)."""

    if not text:
        return False
    for character in text:
        codepoint = ord(character)
        if not 0x0900 <= codepoint <= 0x097F:
            return False
        if codepoint in (0x0964, 0x0965) or 0x0966 <= codepoint <= 0x096F:
            return False
    return True


def _hamming_neighbours(cell: str) -> list[str]:
    """Return all 6-bit patterns exactly one bit away from ``cell``."""

    return hamming_neighbours(cell)


def _unique_valid_neighbour(cell: str, valid_cells: frozenset[str]) -> str | None:
    """Return the only Hamming-1 neighbour in ``valid_cells``, or ``None``."""

    matches = [
        candidate
        for candidate in _hamming_neighbours(cell)
        if candidate in valid_cells
    ]
    return matches[0] if len(matches) == 1 else None


def _context_score(
    cell: str,
    *,
    after_consonant: bool,
    word_start: bool,
    numeric: bool,
    following: str | None,
) -> int | None:
    """Score how grammatical ``cell`` is in the current decoder context.

    ``None`` means the cell cannot legally appear here at all.  Higher scores
    are stronger fits.  The scorer is intentionally coarse: it only models the
    Devanagari categories the state machine actually distinguishes
    (consonants, independent vowels/matras, halant, nasal signs, numeric mode
    and punctuation).
    """

    if numeric and cell in DIGITS:
        return 4
    if cell in CONSONANTS:
        return 3
    if cell == VOWEL_A:
        return 3
    if cell in MATRAS:
        return 3 if after_consonant else 2
    if cell == HALANT:
        if following is not None and (
            following in CONSONANTS
            or following in _PREFIX_CONSONANT_FOLLOWERS
        ):
            return 3
        return None
    # Vowel cells double as independent letters at a word boundary, so they
    # are legal there.  Only a bare combining sign with no base consonant
    # (anusvara / candrabindu / visarga) is illegal at a word start.
    if cell in (ANUSVARA, CHANDRABINDU, VISARGA):
        return 2 if (after_consonant or not word_start) else 1
    if cell == POINTING:
        if following is not None and (
            following in _PREFIX_VOWEL_FOLLOWERS
            or following in _PREFIX_CONSONANT_FOLLOWERS
        ):
            return 2
        return None
    if cell == NUMBER_SIGN:
        if word_start and following in DIGITS:
            return 3
        return 1
    if cell == DECIMAL_POINT:
        return 3 if numeric else None
    if cell in DIGITS:
        return 1
    if cell == DANDA or cell in PUNCTUATION:
        return 1
    return None


def _correct_cell(
    cell: str,
    *,
    after_consonant: bool,
    word_start: bool,
    numeric: bool,
    following: str | None,
) -> str | None:
    """Return a single unambiguous 1-bit repair for ``cell``, or ``None``.

    A repair is accepted only when exactly one Hamming-distance-1 candidate is
    both valid Bharati Braille and legal in the current context, and it scores
    above punctuation.  Ambiguous or two-bit-away cases are never guessed, so
    the caller keeps the original cell in ``unknown_cells``.
    """

    if len(cell) != 6 or any(bit not in "01" for bit in cell):
        return None

    best_score = -1
    winners: list[str] = []
    for candidate in _hamming_neighbours(cell):
        if candidate not in _ALL_VALID_CELLS:
            continue
        score = _context_score(
            candidate,
            after_consonant=after_consonant,
            word_start=word_start,
            numeric=numeric,
            following=following,
        )
        if score is None:
            continue
        if score > best_score:
            best_score = score
            winners = [candidate]
        elif score == best_score:
            winners.append(candidate)

    if best_score < 2 or len(winners) != 1:
        return None
    return winners[0]


# ---------------------------------------------------------------------------
# Line decoder
# ---------------------------------------------------------------------------
class _LineDecoder:
    """Decode a single Braille line, carrying the state the cells depend on.

    State:
        after_consonant -- last output was a consonant, so a vowel cell is a
                           dependent matra and ⠁ is the inherent vowel.
        pending_virama  -- a halant was read and applies as a prefix to the
                           next consonant (Bharati order: ⠈⠎ = स्).
        numeric         -- inside a ⠼ ... number run.
        word_start      -- at a word boundary, the only place ⠼ is a number
                           sign.
    """

    __slots__ = (
        "_out",
        "_unknown",
        "_enable_correction",
        "_corrected_indices",
        "_language",
        "_correction_mode",
        "_model",
        "_lexicon",
        "_line_index",
        "_valid_cells",
        "_independent_vowels",
        "_matras",
        "after_consonant",
        "pending_virama",
        "numeric",
        "word_start",
    )

    def __init__(
        self,
        unknown: list[str],
        enable_correction: bool = True,
        *,
        language: str = "hi",
        correction_mode: str = DEFAULT_CORRECTION_MODE,
        model: NgramModel | None = None,
        lexicon: dict[str, int] | None = None,
        line_index: int = 0,
    ) -> None:
        self._out: list[str] = []
        self._unknown = unknown
        self._enable_correction = enable_correction
        self._corrected_indices: set[int] = set()
        self._language = language
        self._correction_mode = validate_correction_mode(correction_mode)
        self._model = (
            model
            if (model is not None and getattr(model, "language", None) == language)
            else None
        )
        self._lexicon = lexicon
        self._line_index = line_index
        self._valid_cells = _ALL_VALID_CELLS
        if language == "mr":
            self._independent_vowels = MARATHI_INDEPENDENT_VOWELS
            self._matras = MARATHI_MATRAS
        else:
            self._independent_vowels = INDEPENDENT_VOWELS
            self._matras = MATRAS
        self.after_consonant = False
        self.pending_virama = False
        self.numeric = False
        self.word_start = True

    # -- error correction -------------------------------------------------
    def _candidate_text(self, cell: str, following: str | None) -> str:
        """Return the decoded text *cell* would produce in the current state."""

        if self.numeric:
            if cell in DIGITS:
                return DIGITS[cell]
            if cell == DECIMAL_POINT:
                return "."
        if cell == SPACE:
            return " "
        if cell == HALANT:
            return VIRAMA
        if cell == NUMBER_SIGN:
            if self.word_start and following in DIGITS:
                return ""
            return CONSONANTS.get(cell, "")
        if cell == POINTING or cell == VISARGA:
            if following is not None:
                vowel = PREFIX_VOWELS.get((cell, following))
                if vowel is not None:
                    independent, matra = vowel
                    return matra if self.after_consonant else independent
                consonant = PREFIX_CONSONANTS.get((cell, following))
                if consonant is not None:
                    return consonant
            return "ः" if cell == VISARGA else ""
        if cell == ANUSVARA:
            return "ं"
        if cell == CHANDRABINDU:
            return "ँ"
        if cell == DANDA:
            return "।"
        if cell in PUNCTUATION:
            return PUNCTUATION[cell]
        if cell in CONSONANTS:
            return CONSONANTS[cell]
        if cell == VOWEL_A:
            return "" if self.after_consonant else "अ"
        if cell in self._matras:
            return (
                self._matras[cell]
                if self.after_consonant
                else self._independent_vowels[cell]
            )
        return ""

    def _apply_cell_to_preview(
        self,
        preview: "_LineDecoder",
        cell: str,
        following: str | None,
    ) -> int:
        """Apply one candidate cell's state transition to *preview*.

        Returns the number of cells consumed (2 for a two-cell prefix such as
        a nukta letter, otherwise 1).  Output is discarded; only the decoder
        state is needed before previewing right context.
        """

        if not _is_cell(cell):
            return 1
        if preview.numeric:
            if cell == SPACE:
                preview._finish_word()
                return 1
            if cell in DIGITS:
                preview._write(DIGITS[cell])
                return 1
            if cell == DECIMAL_POINT:
                preview._write(".")
                return 1
            if cell == LETTER_SIGN:
                preview.numeric = False
                return 1
            preview.numeric = False

        if cell == SPACE:
            preview._finish_word()
            return 1
        if cell == HALANT:
            preview.pending_virama = True
            preview.after_consonant = False
            preview.word_start = False
            return 1
        if cell == NUMBER_SIGN:
            if preview.word_start and following in DIGITS:
                preview.numeric = True
                preview.after_consonant = False
                return 1
        if cell == POINTING or cell == VISARGA:
            if following is not None:
                vowel = PREFIX_VOWELS.get((cell, following))
                if vowel is not None:
                    independent, matra = vowel
                    preview._write_coda(
                        matra if preview.after_consonant else independent
                    )
                    return 2
                consonant = PREFIX_CONSONANTS.get((cell, following))
                if consonant is not None:
                    preview._write_consonant(consonant)
                    return 2
            if cell == VISARGA:
                preview._write_coda("ः")
                return 1
            return 1
        if cell in (ANUSVARA, CHANDRABINDU):
            preview._write_coda("ं" if cell == ANUSVARA else "ँ")
            return 1
        if cell == DANDA:
            preview._write_punctuation("।")
            return 2 if following == DANDA else 1
        if cell in PUNCTUATION:
            preview._write_punctuation(PUNCTUATION[cell])
            return 1
        consonant = CONSONANTS.get(cell)
        if consonant is not None:
            preview._write_consonant(consonant)
            return 1
        if cell == VOWEL_A:
            if preview.after_consonant:
                preview.after_consonant = False
                preview.word_start = False
            else:
                preview._write("अ")
            return 1
        matra = preview._matras.get(cell)
        if matra is not None:
            if preview.after_consonant:
                preview._write_coda(matra)
            else:
                preview._write_coda(preview._independent_vowels[cell])
            return 1
        return 1

    def _right_context(
        self,
        items: list[object],
        start_index: int,
        max_chars: int = 2,
        *,
        candidate_cell: str | None = None,
    ) -> str:
        """Decode a short lookahead for N-gram right context.

        When *candidate_cell* is supplied it is assumed to replace the cell
        immediately before *start_index*, so the preview starts from the
        post-candidate state (for example, a repaired ``क`` makes the next
        ``ए`` cell preview as the dependent matra ``े`` rather than ``ए``).
        """

        if start_index > len(items):
            start_index = len(items)
        if start_index >= len(items) and candidate_cell is None:
            return ""
        preview = _LineDecoder(
            [],
            enable_correction=False,
            language=self._language,
            correction_mode="rules",
        )
        preview.after_consonant = self.after_consonant
        preview.pending_virama = self.pending_virama
        preview.numeric = self.numeric
        preview.word_start = self.word_start
        remaining_start = start_index
        if candidate_cell is not None:
            following: str | None = None
            if start_index < len(items):
                raw = items[start_index]
                if isinstance(raw, str) and _is_cell(raw):
                    following = raw
            consumed = self._apply_cell_to_preview(
                preview, candidate_cell, following
            )
            preview._out.clear()
            remaining_start = start_index + (consumed - 1)
        if remaining_start >= len(items):
            return ""
        try:
            return preview.decode(
                items[remaining_start : remaining_start + 8]
            )[:max_chars]
        except Exception:  # pragma: no cover - defensive context preview
            return ""

    def _correction_candidates(
        self,
        cell: str,
        following: str | None,
    ) -> tuple[dict[str, str], str | None]:
        """Build grammar-legal candidate texts and the deterministic pick."""

        candidate_texts: dict[str, str] = {}
        best_score = -1
        winners: list[str] = []
        for candidate in hamming_neighbours(cell):
            if candidate not in self._valid_cells:
                continue
            score = _context_score(
                candidate,
                after_consonant=self.after_consonant,
                word_start=self.word_start,
                numeric=self.numeric,
                following=following,
            )
            if score is None or score < 2:
                continue
            candidate_texts[candidate] = self._candidate_text(candidate, following)
            if score > best_score:
                best_score = score
                winners = [candidate]
            elif score == best_score:
                winners.append(candidate)
        rules_candidate = winners[0] if len(winners) == 1 else None
        return candidate_texts, rules_candidate

    def _try_correction(
        self,
        items: list[object],
        index: int,
        cell: str,
        following: str | None,
    ) -> bool:
        """Replace ``items[index]`` with a 1-bit repair when safe.

        Returns ``True`` when the cell was repaired.  The caller then re-runs
        the main loop at the same index so the repaired cell is decoded with
        the normal state machine.
        """

        if not self._enable_correction or index in self._corrected_indices:
            return False

        self._corrected_indices.add(index)
        candidate_texts, rules_candidate = self._correction_candidates(
            cell, following
        )
        right_contexts = {
            candidate_cell: self._right_context(
                items,
                index + 1,
                candidate_cell=candidate_cell,
            )
            for candidate_cell in candidate_texts
        }
        candidate = correct_unknown_cell(
            cell,
            language=self._language,
            valid_cells=self._valid_cells,
            mode=self._correction_mode,
            model=self._model,
            candidate_texts=candidate_texts,
            rules_candidate=rules_candidate,
            left_context="".join(self._out)[-2:],
            right_context=self._right_context(items, index + 1),
            right_contexts=right_contexts,
        )
        if candidate is None or candidate == cell:
            return False
        items[index] = candidate
        return True

    # -- Marathi valid-token 1-bit repair ---------------------------------
    def _token_cells_are_word_like(self, token: list[object]) -> bool:
        """Whether *token* is a pure Devanagari word (no numeric/punctuation)."""

        if not token:
            return False
        for raw in token:
            if not isinstance(raw, str) or not _is_cell(raw):
                return False
            if raw not in self._valid_cells:
                return False
            if raw in (SPACE, DANDA, "010010", "010001"):
                return False
            if raw in PUNCTUATION:
                return False
        if (
            token[0] == NUMBER_SIGN
            and len(token) > 1
            and isinstance(token[1], str)
            and token[1] in DIGITS
        ):
            return False
        return True

    def _decode_clean_token(
        self, cells: list[object]
    ) -> tuple[str, "_LineDecoder", list[str]]:
        """Decode a token with correction disabled and return state + unknown."""

        unknown: list[str] = []
        decoder = _LineDecoder(
            unknown,
            enable_correction=False,
            language=self._language,
            correction_mode="rules",
            line_index=1,
        )
        return decoder.decode(cells), decoder, unknown

    def _flag_uncertain_token(self, token: list[object]) -> None:
        """Report every cell of an uncertain token in ``unknown_cells``."""

        self._unknown.extend(str(cell) for cell in token)

    def _repair_marathi_token(
        self,
        items: list[object],
        start: int,
        end: int,
    ) -> None:
        """Apply bounded 1-bit Marathi token repair when confident."""

        if self._lexicon is None:
            return
        token = list(items[start:end])
        if not self._token_cells_are_word_like(token):
            return

        original_text, original_state, original_unknown = self._decode_clean_token(
            token
        )
        if (
            original_unknown
            or original_state.pending_virama
            or original_state.numeric
            or not _is_devanagari_word(original_text)
        ):
            # Illegal cells are handled by the normal unknown-cell repair
            # path; valid-token repair only considers cleanly decoded words.
            return
        if original_text in self._lexicon:
            return

        original_ngram = (
            score_sequence(self._model, original_text)
            if self._model is not None
            else None
        )
        candidates: dict[str, tuple[tuple[object, ...], int]] = {}
        saw_plausible_candidate = False
        for position, cell in enumerate(token):
            if not isinstance(cell, str):
                continue
            for neighbour in hamming_neighbours(cell):
                if neighbour not in self._valid_cells:
                    continue
                trial = list(token)
                trial[position] = neighbour
                text, state, unknown = self._decode_clean_token(trial)
                if text == original_text or not _is_devanagari_word(text):
                    continue
                frequency = self._lexicon.get(text)
                if frequency is None:
                    continue
                if unknown:
                    continue
                if state.pending_virama or state.numeric:
                    # A lexicon word whose cells end in an incomplete state
                    # (for example a dangling halant) is uncertain, not a
                    # valid replacement.
                    saw_plausible_candidate = True
                    continue
                prefix_text, _, _ = self._decode_clean_token(trial[:-1])
                if (
                    len(text) <= len(prefix_text)
                    or (
                        len(text) < len(original_text)
                        and original_text.startswith(text)
                    )
                ):
                    # Reject silent-tail or truncating candidates such as a
                    # swallowed final vowel or deletion of a trailing matra.
                    continue
                if (
                    original_ngram is not None
                    and self._model is not None
                    and score_sequence(self._model, text) < original_ngram
                ):
                    # Never replace a token with a form the active-language
                    # N-gram model considers less likely than the original.
                    continue
                saw_plausible_candidate = True
                candidates.setdefault(text, (tuple(trial), frequency))

        if not candidates:
            if saw_plausible_candidate:
                self._flag_uncertain_token(token)
            return

        if len(candidates) == 1:
            chosen_cells = next(iter(candidates.values()))[0]
        else:
            def candidate_score(item: tuple[str, tuple[tuple[object, ...], int]]) -> float:
                text, (_cells, frequency) = item
                value = math.log(frequency)
                if self._model is not None:
                    value += score_sequence(self._model, text)
                return value

            ranked = sorted(
                candidates.items(),
                key=lambda item: (-candidate_score(item), item[0]),
            )
            top_score = candidate_score(ranked[0])
            runner_up_score = candidate_score(ranked[1])
            if top_score - runner_up_score <= MIN_MARGIN:
                self._flag_uncertain_token(token)
                return
            chosen_cells = ranked[0][1][0]

        for offset, cell in enumerate(chosen_cells):
            items[start + offset] = cell

    def _repair_marathi_tokens(self, items: list[object]) -> list[object]:
        """Run bounded token repair on word runs between separators."""

        repaired = list(items)
        separators = {
            SPACE,
            DANDA,
            *PUNCTUATION,
        }
        start = 0
        for position in range(len(repaired) + 1):
            at_end = position == len(repaired)
            item = None if at_end else repaired[position]
            if at_end or (isinstance(item, str) and item in separators):
                if position > start:
                    self._repair_marathi_token(repaired, start, position)
                start = position + 1
        return repaired

    # -- output helpers ---------------------------------------------------
    def _write(self, text: str) -> None:
        """Append plain text that does not change the consonant state."""
        self._out.append(text)
        self.pending_virama = False
        self.word_start = False

    def _write_consonant(self, text: str) -> None:
        """Append a consonant, honouring a pending prefix virama."""
        self._out.append(text)
        if self.pending_virama:
            self._out.append(VIRAMA)
            self.pending_virama = False
            self.after_consonant = False
        else:
            self.after_consonant = True
        self.word_start = False

    def _write_coda(self, text: str) -> None:
        """Append a vowel / matra / nasal sign, ending consonant context."""
        self._out.append(text)
        self.after_consonant = False
        self.pending_virama = False
        self.word_start = False

    def _write_punctuation(self, text: str) -> None:
        self._out.append(text)
        self.after_consonant = False
        self.pending_virama = False
        self.word_start = True

    def _finish_word(self) -> None:
        """Reset all per-word state (word space or end of line)."""
        self.after_consonant = False
        self.pending_virama = False
        self.numeric = False
        self.word_start = True

    def _is_token_end(self, items: list[object], index: int) -> bool:
        """Whether cell *index* ends a token or line."""

        next_index = index + 1
        if next_index >= len(items):
            return True
        following = items[next_index]
        if not isinstance(following, str) or not _is_cell(following):
            return True
        return (
            following == SPACE
            or following == DANDA
            or following in PUNCTUATION
        )

    def _is_single_token_heading_line(
        self, items: list[object], index: int
    ) -> bool:
        """Whether this is the final cell of a one-token first-line heading."""

        if self._line_index != 0 or index != len(items) - 1:
            return False
        return not any(
            isinstance(item, str) and item == SPACE for item in items
        )

    # -- main loop --------------------------------------------------------
    def decode(self, cells: object) -> str:
        """Decode one line of cells and return the Devanagari string."""
        items = _strip_erasure_runs(_as_cell_list(cells))
        if (
            self._language == "mr"
            and self._enable_correction
            and self._correction_mode == "safe"
            and self._lexicon
        ):
            items = self._repair_marathi_tokens(items)

        count = len(items)
        index = 0

        def peek(offset: int) -> str | None:
            """Next well-formed cell at *offset*, or None."""
            position = index + offset
            if position >= count:
                return None
            value = items[position]
            if isinstance(value, str) and _is_cell(value):
                return value
            return None

        while index < count:
            raw = items[index]
            cell = raw if isinstance(raw, str) else str(raw)

            # Malformed cells are reported and skipped, never fatal.
            if not _is_cell(cell):
                self._unknown.append(cell)
                index += 1
                continue

            # ---- 0. Marathi contextual danda / heading colon -----------
            # Resolve ञ (010010) / ऎ (010001) before numeric/vowel branches
            # so numeric digit neighbours can never win at token end.
            if (
                self._language == "mr"
                and cell in ("010010", "010001")
                and self._is_token_end(items, index)
            ):
                was_numeric = self.numeric
                if (
                    cell == "010010"
                    and not was_numeric
                    and self._is_single_token_heading_line(items, index)
                ):
                    self._write_punctuation(":")
                else:
                    self._write_punctuation("।")
                self.numeric = False
                index += 1
                continue

            # ---- 1. numeric mode ---------------------------------------
            if self.numeric:
                if cell == SPACE:
                    self._out.append(" ")
                    self._finish_word()
                    index += 1
                    continue
                if cell in DIGITS:
                    self._write(DIGITS[cell])
                    index += 1
                    continue
                if cell == DECIMAL_POINT:
                    self._write(".")
                    index += 1
                    continue
                if cell == LETTER_SIGN:
                    # Braille letter sign: leave numeric mode, emit nothing.
                    self.numeric = False
                    index += 1
                    continue
                self.numeric = False  # any other cell ends the number run

            # ---- 2. word space -----------------------------------------
            if cell == SPACE:
                self._out.append(" ")
                self._finish_word()
                index += 1
                continue

            # ---- 3. halant / virama ------------------------------------
            if cell == HALANT:
                # Bharati halant is always a prefix for the NEXT consonant:
                # श + ⠈ + ब = श + ब्, never श् + ब.  A following unknown cell
                # may still be repaired into that half consonant.
                self.pending_virama = True
                self.after_consonant = False
                self.word_start = False
                index += 1
                continue

            # ---- 4. number sign (or the consonant ण) -------------------
            if cell == NUMBER_SIGN:
                if self.word_start and peek(1) in DIGITS:
                    self.numeric = True
                    self.after_consonant = False
                    index += 1
                    continue
                # no digit follows / mid-word: fall through, it is ण

            # ---- 5. two-cell prefixes (nukta letters, ऋ ॠ ऌ ॡ) ---------
            if cell == POINTING or cell == VISARGA:
                following = peek(1)
                if following is not None:
                    vowel = PREFIX_VOWELS.get((cell, following))
                    if vowel is not None:
                        independent, matra = vowel
                        self._write_coda(
                            matra if self.after_consonant else independent
                        )
                        index += 2
                        continue
                    consonant = PREFIX_CONSONANTS.get((cell, following))
                    if consonant is not None:
                        self._write_consonant(consonant)
                        index += 2
                        continue
                if cell == VISARGA:
                    if self.word_start and not self.after_consonant:
                        if self._try_correction(items, index, cell, peek(1)):
                            continue
                    self._write_coda("ः")
                    index += 1
                    continue
                # dangling pointing prefix
                if self._try_correction(items, index, cell, peek(1)):
                    continue
                self._unknown.append(cell)
                index += 1
                continue

            # ---- 6. codas: anusvara / candrabindu ----------------------
            if cell in (ANUSVARA, CHANDRABINDU):
                if self.word_start and not self.after_consonant:
                    if self._try_correction(items, index, cell, peek(1)):
                        continue
                self._write_coda("ं" if cell == ANUSVARA else "ँ")
                index += 1
                continue

            # ---- 7. punctuation ----------------------------------------
            if cell == DANDA:
                if peek(1) == DANDA:
                    self._write_punctuation("॥")
                    index += 2
                else:
                    self._write_punctuation("।")
                    index += 1
                continue
            if cell in PUNCTUATION:
                self._write_punctuation(PUNCTUATION[cell])
                index += 1
                continue

            # ---- 8. consonants (including क्ष, ज्ञ, ड़, ज़, फ़) ----------
            consonant = CONSONANTS.get(cell)
            if consonant is not None:
                self._write_consonant(consonant)
                index += 1
                continue

            # ---- 9. vowels: independent or dependent -------------------
            if cell == VOWEL_A:
                if self.after_consonant:
                    # Inherent vowel: the consonant already carries it.
                    self.after_consonant = False
                    self.word_start = False
                else:
                    self._write("अ")
                index += 1
                continue
            matra = self._matras.get(cell)
            if matra is not None:
                if self.after_consonant:
                    self._write_coda(matra)
                else:
                    self._write_coda(self._independent_vowels[cell])
                index += 1
                continue

            # ---- 10. anything else is an unknown (but valid) cell ------
            if self._try_correction(items, index, cell, peek(1)):
                continue
            self._unknown.append(cell)
            index += 1

        return "".join(self._out)


# ---------------------------------------------------------------------------
# Alphabetic Grade 1 decoders (English / Russian) and custom tables
# ---------------------------------------------------------------------------
class _AlphabeticLineDecoder:
    """Decode one line with a letter/punctuation table and numeric state.

    English and Russian Grade 1 Braille share the same structural rules:
    letters map directly to cells, the number sign ``⠼`` switches the
    following a-j cells to digits, and the dot-6 capital sign upper-cases the
    next letter.  Only the letter and punctuation tables differ.
    """

    __slots__ = (
        "_out",
        "_unknown",
        "_enable_correction",
        "_corrected_indices",
        "_letters",
        "_punctuation",
        "_valid_cells",
        "_language",
        "_correction_mode",
        "_model",
        "numeric",
        "capitalize_next",
    )

    def __init__(
        self,
        unknown: list[str],
        enable_correction: bool,
        letters: dict[str, str],
        punctuation: dict[str, str],
        *,
        language: str = "en",
        correction_mode: str = DEFAULT_CORRECTION_MODE,
        model: NgramModel | None = None,
    ) -> None:
        self._out: list[str] = []
        self._unknown = unknown
        self._enable_correction = enable_correction
        self._corrected_indices: set[int] = set()
        self._letters = letters
        self._punctuation = punctuation
        self._valid_cells = frozenset({*letters, *punctuation})
        self._language = language
        self._correction_mode = validate_correction_mode(correction_mode)
        self._model = (
            model
            if (model is not None and getattr(model, "language", None) == language)
            else None
        )
        self.numeric = False
        self.capitalize_next = False

    def _symbol_text(self, cell: str) -> str:
        letter = self._letters.get(cell)
        if letter is not None:
            return letter
        return self._punctuation.get(cell, "")

    def _right_context(
        self,
        items: list[object],
        start_index: int,
        max_chars: int = 2,
    ) -> str:
        """Decode a short lookahead for N-gram right context."""

        if start_index >= len(items):
            return ""
        preview = _AlphabeticLineDecoder(
            [],
            False,
            self._letters,
            self._punctuation,
            language=self._language,
            correction_mode="rules",
        )
        preview.numeric = self.numeric
        preview.capitalize_next = self.capitalize_next
        try:
            return preview.decode(items[start_index : start_index + 8])[:max_chars]
        except Exception:  # pragma: no cover - defensive context preview
            return ""

    def _try_correction(
        self,
        items: list[object],
        index: int,
        cell: str,
    ) -> bool:
        """Try a 1-bit repair for an unknown cell under the active mode."""

        if not self._enable_correction or index in self._corrected_indices:
            return False

        self._corrected_indices.add(index)
        neighbours = [
            candidate
            for candidate in hamming_neighbours(cell)
            if candidate in self._valid_cells
        ]
        rules_candidate = neighbours[0] if len(neighbours) == 1 else None
        candidate_texts = {
            neighbour: self._symbol_text(neighbour) for neighbour in neighbours
        }
        candidate = correct_unknown_cell(
            cell,
            language=self._language,
            valid_cells=self._valid_cells,
            mode=self._correction_mode,
            model=self._model,
            candidate_texts=candidate_texts,
            rules_candidate=rules_candidate,
            left_context="".join(self._out)[-2:],
            right_context=self._right_context(items, index + 1),
        )
        if candidate is None or candidate == cell:
            return False
        items[index] = candidate
        return True

    def decode(self, cells: object) -> str:
        """Decode one line of cells into text."""

        items = _as_cell_list(cells)

        count = len(items)
        index = 0

        while index < count:
            raw = items[index]
            cell = raw if isinstance(raw, str) else str(raw)

            if not _is_cell(cell):
                self._unknown.append(cell)
                index += 1
                continue

            # ---- numeric mode ------------------------------------------
            if self.numeric:
                if cell == SPACE:
                    self._out.append(" ")
                    self.numeric = False
                    self.capitalize_next = False
                    index += 1
                    continue
                digit = DIGITS.get(cell)
                if digit is not None:
                    self._out.append(digit)
                    index += 1
                    continue
                self.numeric = False  # any other cell ends the number run

            # ---- word space --------------------------------------------
            if cell == SPACE:
                self._out.append(" ")
                self.numeric = False
                self.capitalize_next = False
                index += 1
                continue

            # ---- number sign -------------------------------------------
            if cell == NUMBER_SIGN:
                self.numeric = True
                self.capitalize_next = False
                index += 1
                continue

            # ---- capital indicator -------------------------------------
            if cell == CAPITAL_SIGN:
                self.capitalize_next = True
                index += 1
                continue

            # ---- letters -----------------------------------------------
            letter = self._letters.get(cell)
            if letter is not None:
                self._out.append(
                    letter.upper() if self.capitalize_next else letter
                )
                self.capitalize_next = False
                index += 1
                continue

            # ---- punctuation -------------------------------------------
            mark = self._punctuation.get(cell)
            if mark is not None:
                self._out.append(mark)
                self.capitalize_next = False
                index += 1
                continue

            # ---- unknown but well-formed cell: try a safe repair --------
            if self._try_correction(items, index, cell):
                continue
            self._unknown.append(cell)
            index += 1

        return "".join(self._out)


class _TableLineDecoder:
    """Decode one line with a caller-supplied ``{cell: text}`` table."""

    __slots__ = ("_out", "_unknown", "_table")

    def __init__(self, unknown: list[str], table: dict[str, str]) -> None:
        self._out: list[str] = []
        self._unknown = unknown
        self._table = table

    def decode(self, cells: object) -> str:
        """Decode one line of cells using the custom table literally."""

        items = _as_cell_list(cells)

        for raw in items:
            cell = raw if isinstance(raw, str) else str(raw)

            if not _is_cell(cell):
                self._unknown.append(cell)
                continue

            text = self._table.get(cell)
            if text is not None:
                self._out.append(text)
            elif cell == SPACE:
                # The project-wide word-space contract applies even when the
                # custom table does not mention "000000".
                self._out.append(" ")
            else:
                self._unknown.append(cell)

        return "".join(self._out)


# ---------------------------------------------------------------------------
# Public entry point (signature locked by src/contracts.py)
# ---------------------------------------------------------------------------
def _normalise_language(language: object) -> str:
    """Validate and canonicalise a built-in language code."""

    if not isinstance(language, str):
        raise ValueError(
            "Unsupported language code: "
            f"{language!r}. Supported: 'hi', 'mr', 'en', 'ru'."
        )
    code = language.strip().lower()
    if code not in _SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language code: {language!r}. "
            "Supported: 'hi', 'mr', 'en', 'ru'."
        )
    return code


def _prepare_custom_table(custom_table: object) -> dict[str, str]:
    """Validate a caller-supplied ``{6-bit cell: text}`` mapping."""

    if not isinstance(custom_table, dict):
        raise TypeError(
            "custom_table must be a dict mapping 6-bit cells to strings, "
            f"got {type(custom_table).__name__}"
        )

    prepared: dict[str, str] = {}
    for key, value in custom_table.items():
        if not _is_cell(key):
            raise ValueError(
                "custom_table keys must be 6-bit '0'/'1' strings, "
                f"got {key!r}"
            )
        if not isinstance(value, str):
            raise ValueError(
                "custom_table values must be strings, "
                f"got {value!r} for cell {key!r}"
            )
        prepared[key] = value
    return prepared


def bits_to_hindi(
    grid: GridResult,
    enable_correction: bool = True,
    language: str = "hi",
    custom_table: dict[str, str] | None = None,
    correction_mode: str = DEFAULT_CORRECTION_MODE,
    model_dir: Path | None = None,
) -> TranslationResult:
    """Convert 6-bit Braille cell lines into UTF-8 text.

    Args:
        grid: Cell lines produced by :func:`src.m2_grid_cells.dots_to_cells`.
        enable_correction: When ``True`` (default) apply conservative 1-bit
            Hamming-distance orthographic correction to unknown cells and
            illegal sequences.  When ``False`` decode exactly what is present,
            reporting every unmapped cell in ``unknown_cells`` (ablation mode).
            Clean, uncorrupted text is identical under both settings.
        language: Built-in table to use: ``"hi"`` (default, Bharati Braille
            Hindi Grade 1), ``"mr"`` (Marathi Devanagari), ``"en"`` (English
            Grade 1) or ``"ru"`` (Russian Grade 1).  Any other value raises
            :class:`ValueError`.
        custom_table: Optional ``{6-bit cell: text}`` mapping.  When given it
            overrides the built-in table for ``language``, decodes cells
            literally and never consults built-in N-gram models.
        correction_mode: ``"rules"`` or ``"safe"`` (Level 1A, default).
            Invalid values raise :class:`ValueError`.
        model_dir: Optional override for the directory containing
            ``ngram_<language>.json.gz`` tables (defaults to ``src/data``).

    Returns:
        :class:`TranslationResult` whose ``hindi_text`` holds the decoded text
        for the selected language.
    """

    mode = validate_correction_mode(correction_mode)
    code = _normalise_language(language)
    table = (
        _prepare_custom_table(custom_table)
        if custom_table is not None
        else None
    )

    model: NgramModel | None = None
    if enable_correction and table is None and mode == "safe":
        # Strictly keyed to the exact active language; never falls back to
        # another language's table.
        model = get_ngram_model(code, model_dir)

    lexicon: dict[str, int] | None = None
    if enable_correction and table is None and code == "mr" and mode == "safe":
        # Exact-language token lexicon only; absence simply disables the
        # Safe-mode bounded valid-token repair path.
        lexicon = get_lexicon(code, model_dir)

    unknown: list[str] = []
    lines = getattr(grid, "lines", None) or []

    decoded_lines: list[str] = []
    for line_index, line in enumerate(lines):
        # Each line gets a fresh decoder while sharing the unknown-cell log.
        decoder: _LineDecoder | _AlphabeticLineDecoder | _TableLineDecoder
        if table is not None:
            decoder = _TableLineDecoder(unknown, table)
        elif code in ("hi", "mr"):
            decoder = _LineDecoder(
                unknown,
                enable_correction,
                language=code,
                correction_mode=mode,
                model=model,
                lexicon=lexicon,
                line_index=line_index,
            )
        elif code == "en":
            decoder = _AlphabeticLineDecoder(
                unknown,
                enable_correction,
                ENGLISH_LETTERS,
                ALPHABETIC_PUNCTUATION,
                language="en",
                correction_mode=mode,
                model=model,
            )
        else:
            decoder = _AlphabeticLineDecoder(
                unknown,
                enable_correction,
                RUSSIAN_LETTERS,
                ALPHABETIC_PUNCTUATION,
                language="ru",
                correction_mode=mode,
                model=model,
            )
        decoded_lines.append(decoder.decode(line or []))

    return TranslationResult(
        hindi_text="\n".join(decoded_lines),
        unknown_cells=unknown,
    )
