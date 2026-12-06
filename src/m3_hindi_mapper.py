"""Bharati Braille (Hindi / Devanagari) 6-bit cell decoder.

Turns the per-line cell lists produced by ``src/m2_grid_cells.py`` into
UTF-8 Devanagari text.  The mapping follows the national Bharati Braille
standard for Hindi (the charts in UNESCO *World Braille Usage* / IS 5017)
and the project-wide cell convention documented in ``AGENTS.md``: six
characters ``"0"``/``"1"`` in standard dot order

    position : 1 2 3 4 5 6
    layout   : 1 4
               2 5
               3 6

so ``"100000"`` raises dot 1 and ``"000000"`` is a word space.

Why a state machine?
--------------------
Bharati Braille linearises the Devanagari abugida:

* every consonant cell already carries the inherent vowel ``a``
  (``⠅`` = क / *ka*),
* vowels are written as full letters *after* the consonant
  (``⠅⠊`` = कि, never ``⠅`` + a print matra),
* the halant ``⠈`` (dot 4) removes the inherent vowel, which is how
  consonant clusters are written (``⠎⠈⠞`` = स्त, i.e. halant after the
  consonant that loses its vowel).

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
"""

from src.contracts import GridResult, TranslationResult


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
# Line decoder
# ---------------------------------------------------------------------------
class _LineDecoder:
    """Decode a single Braille line, carrying the state the cells depend on.

    State:
        after_consonant -- last output was a consonant, so a vowel cell is a
                           dependent matra and ⠁ is the inherent vowel.
        pending_virama  -- a halant appeared where no consonant preceded it,
                           so it applies as a prefix to the next consonant
                           (classical Bharati order: ⠈⠎ = स्).
        numeric         -- inside a ⠼ ... number run.
        word_start      -- at a word boundary, the only place ⠼ is a number
                           sign.
    """

    __slots__ = (
        "_out",
        "_unknown",
        "after_consonant",
        "pending_virama",
        "numeric",
        "word_start",
    )

    def __init__(self, unknown: list[str]) -> None:
        self._out: list[str] = []
        self._unknown = unknown
        self.after_consonant = False
        self.pending_virama = False
        self.numeric = False
        self.word_start = True

    # -- output helpers ---------------------------------------------------
    def _write(self, text: str) -> None:
        """Append plain text that does not change the consonant state."""
        self._out.append(text)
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

    # -- main loop --------------------------------------------------------
    def decode(self, cells: object) -> str:
        """Decode one line of cells and return the Devanagari string."""
        try:
            items = list(cells)  # type: ignore[arg-type]
        except TypeError:        # defensive: a bare string is one cell list
            items = [cells]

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
                if self.after_consonant:
                    self._out.append(VIRAMA)   # postfix: स + ्
                    self.after_consonant = False
                else:
                    self.pending_virama = True  # prefix: ⠈⠎ = स्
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
                    self._write_coda("ः")
                    index += 1
                    continue
                # dangling pointing prefix
                self._unknown.append(cell)
                index += 1
                continue

            # ---- 6. codas: anusvara / candrabindu ----------------------
            if cell == ANUSVARA:
                self._write_coda("ं")
                index += 1
                continue
            if cell == CHANDRABINDU:
                self._write_coda("ँ")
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
            matra = MATRAS.get(cell)
            if matra is not None:
                if self.after_consonant:
                    self._write_coda(matra)
                else:
                    self._write_coda(INDEPENDENT_VOWELS[cell])
                index += 1
                continue

            # ---- 10. anything else is an unknown (but valid) cell ------
            self._unknown.append(cell)
            index += 1

        return "".join(self._out)


# ---------------------------------------------------------------------------
# Public entry point (signature locked by src/contracts.py)
# ---------------------------------------------------------------------------
def bits_to_hindi(grid: GridResult) -> TranslationResult:
    """Convert 6-bit Bharati Braille cell lines into UTF-8 Devanagari text."""
    unknown: list[str] = []
    lines = getattr(grid, "lines", None) or []

    decoded_lines: list[str] = []
    for line in lines:
        decoded_lines.append(_LineDecoder(unknown).decode(line or []))

    return TranslationResult(
        hindi_text="\n".join(decoded_lines),
        unknown_cells=unknown,
    )
