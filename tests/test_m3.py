"""Unit tests for the Bharati Braille -> Devanagari decoder (`src/m3_hindi_mapper.py`).

The helper ``cell()`` below is an independent re-implementation of the
project's 6-bit convention (dot numbers 1-6 -> "0"/"1"), so the expected
values are written in terms of standard dot numbers rather than in terms
of the module's own tables.
"""

import numpy as np
import pytest

from src.contracts import GridResult, TranslationResult
from src.m3_hindi_mapper import bits_to_hindi

_IMAGE = np.zeros((8, 8, 3), dtype=np.uint8)
_SPACE = "000000"


def cell(*dots: int) -> str:
    """Build a 6-bit cell from standard Braille dot numbers (1-6)."""
    bits = ["0"] * 6
    for dot in dots:
        bits[dot - 1] = "1"
    return "".join(bits)


def translate(*lines: list[str]) -> TranslationResult:
    """Run the decoder over a sequence of cell lines."""
    return bits_to_hindi(
        GridResult(lines=[list(line) for line in lines], annotated_image=_IMAGE)
    )


# ---------------------------------------------------------------------------
# Contract / empty input
# ---------------------------------------------------------------------------
def test_empty_lines_returns_empty_result() -> None:
    result = translate()
    assert isinstance(result, TranslationResult)
    assert result.hindi_text == ""
    assert result.unknown_cells == []


def test_single_empty_line_returns_empty_result() -> None:
    result = translate([])
    assert result.hindi_text == ""
    assert result.unknown_cells == []


def test_contract_keeps_public_types() -> None:
    result = bits_to_hindi(GridResult(lines=[], annotated_image=_IMAGE))
    assert isinstance(result, TranslationResult)
    assert isinstance(result.hindi_text, str)
    assert isinstance(result.unknown_cells, list)


# ---------------------------------------------------------------------------
# The reference word from the specification: नमस्ते
# ---------------------------------------------------------------------------
def test_namaste_exact_sequence() -> None:
    """न म स ् त े -> "नमस्ते" (the literal cells from the spec)."""
    result = translate(["101110", "101100", "011100", "000100", "011110", "100010"])
    assert result.hindi_text == "नमस्ते"
    assert result.unknown_cells == []


# ---------------------------------------------------------------------------
# Independent vowels at word start
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("dots", "expected"),
    [
        ((1,), "अ"),
        ((3, 4, 5), "आ"),
        ((2, 4), "इ"),
        ((3, 5), "ई"),
        ((1, 3, 6), "उ"),
        ((1, 2, 5, 6), "ऊ"),
        ((2, 6), "ऎ"),
        ((1, 5), "ए"),
        ((3, 4), "ऐ"),
        ((1, 3, 4, 6), "ऒ"),
        ((1, 3, 5), "ओ"),
        ((2, 4, 6), "औ"),
    ],
)
def test_independent_vowels(dots: tuple[int, ...], expected: str) -> None:
    assert translate([cell(*dots)]).hindi_text == expected


def test_independent_vowels_after_space() -> None:
    """A space resets the decoder to word-start vowel mode."""
    result = translate([cell(1, 3), _SPACE, cell(1, 5)])  # क + space + ए
    assert result.hindi_text == "क ए"


# ---------------------------------------------------------------------------
# Dependent matras after a consonant
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("dots", "matra"),
    [
        ((3, 4, 5), "\u093E"),   # ा
        ((2, 4), "\u093F"),      # ि
        ((3, 5), "\u0940"),      # ी
        ((1, 3, 6), "\u0941"),   # ु
        ((1, 2, 5, 6), "\u0942"),  # ू
        ((2, 6), "\u0946"),      # ॆ
        ((1, 5), "\u0947"),      # े
        ((3, 4), "\u0948"),      # ै
        ((1, 3, 4, 6), "\u094A"),  # ॊ
        ((1, 3, 5), "\u094B"),   # ो
        ((2, 4, 6), "\u094C"),   # ौ
    ],
)
def test_matras_after_consonant(dots: tuple[int, ...], matra: str) -> None:
    result = translate([cell(1, 3), cell(*dots)])  # क + vowel
    assert result.hindi_text == "क" + matra


def test_inherent_a_is_not_duplicated() -> None:
    """⠅⠁ is just "क", not "कअ"."""
    assert translate([cell(1, 3), cell(1)]).hindi_text == "क"


def test_inherent_a_kept_before_another_vowel() -> None:
    """क + अ + इ spells कइ (two syllables), as in the Bharati standard."""
    assert translate([cell(1, 3), cell(1), cell(2, 4)]).hindi_text == "कइ"


# ---------------------------------------------------------------------------
# Full consonant coverage
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("dots", "letter"),
    [
        ((1, 3), "क"),
        ((4, 6), "ख"),
        ((1, 2, 4, 5), "ग"),
        ((1, 2, 6), "घ"),
        ((3, 4, 6), "ङ"),
        ((1, 4), "च"),
        ((1, 6), "छ"),
        ((2, 4, 5), "ज"),
        ((3, 5, 6), "झ"),
        ((2, 5), "ञ"),
        ((2, 3, 4, 5, 6), "ट"),
        ((2, 4, 5, 6), "ठ"),
        ((1, 2, 4, 6), "ड"),
        ((1, 2, 3, 4, 5, 6), "ढ"),
        ((3, 4, 5, 6), "ण"),
        ((2, 3, 4, 5), "त"),
        ((1, 4, 5, 6), "थ"),
        ((1, 4, 5), "द"),
        ((2, 3, 4, 6), "ध"),
        ((1, 3, 4, 5), "न"),
        ((1, 2, 3, 4), "प"),
        ((2, 3, 5), "फ"),
        ((1, 2), "ब"),
        ((4, 5), "भ"),
        ((1, 3, 4), "म"),
        ((1, 3, 4, 5, 6), "य"),
        ((1, 2, 3, 5), "र"),
        ((1, 2, 3), "ल"),
        ((4, 5, 6), "ळ"),
        ((1, 2, 3, 6), "व"),
        ((1, 4, 6), "श"),
        ((1, 2, 3, 4, 6), "ष"),
        ((2, 3, 4), "स"),
        ((1, 2, 5), "ह"),
    ],
)
def test_every_consonant(dots: tuple[int, ...], letter: str) -> None:
    assert translate([cell(*dots)]).hindi_text == letter


@pytest.mark.parametrize(
    ("dots", "letter"),
    [
        ((1, 2, 3, 4, 5), "क्ष"),
        ((1, 5, 6), "ज्ञ"),
        ((1, 2, 4, 5, 6), "ड\u093C"),   # ड़
        ((1, 3, 5, 6), "ज\u093C"),      # ज़
        ((1, 2, 4), "फ\u093C"),         # फ़
    ],
)
def test_special_consonants(dots: tuple[int, ...], letter: str) -> None:
    assert translate([cell(*dots)]).hindi_text == letter


# ---------------------------------------------------------------------------
# Halant: postfix (project order) and prefix (classical Bharati order)
# ---------------------------------------------------------------------------
def test_halant_builds_conjunct_sa_ta() -> None:
    """स + ् + त = स्त."""
    result = translate([cell(2, 3, 4), cell(4), cell(2, 3, 4, 5)])
    assert result.hindi_text == "स्त"


def test_halant_builds_ksha_tra_jnya() -> None:
    assert translate([cell(1, 3), cell(4), cell(1, 2, 3, 4, 6)]).hindi_text == "क्ष"
    assert translate([cell(2, 3, 4, 5), cell(4), cell(1, 2, 3, 5)]).hindi_text == "त्र"
    assert translate([cell(2, 4, 5), cell(4), cell(2, 5)]).hindi_text == "ज्ञ"


def test_prefix_virama_order_is_accepted() -> None:
    """⠈⠎⠞ (virama before स) also spells स्त."""
    result = translate([cell(4), cell(2, 3, 4), cell(2, 3, 4, 5)])
    assert result.hindi_text == "स्त"


def test_halant_at_end_of_word() -> None:
    assert translate([cell(1, 3), cell(4)]).hindi_text == "क्"


# ---------------------------------------------------------------------------
# Codas: anusvara, candrabindu, visarga (and avagraha collision handling)
# ---------------------------------------------------------------------------
def test_anusvara_after_consonant() -> None:
    assert translate([cell(1, 3), cell(5, 6)]).hindi_text == "कं"


def test_candrabindu_after_vowel() -> None:
    assert translate([cell(1), cell(3)]).hindi_text == "अँ"


def test_visarga_after_vowel() -> None:
    assert translate([cell(1), cell(6)]).hindi_text == "अः"


def test_all_codas_in_one_word() -> None:
    cells = [cell(1, 3), cell(5, 6), cell(3), cell(1, 3), cell(6)]
    assert translate(cells).hindi_text == "कंँकः"


# ---------------------------------------------------------------------------
# Nukta and the two-cell pointing prefixes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("base_dots", "letter"),
    [
        ((1, 3), "क\u093C"),             # क़
        ((4, 6), "ख\u093C"),             # ख़
        ((1, 2, 4, 5), "ग\u093C"),       # ग़
        ((1, 2, 4, 5, 6), "ढ\u093C"),    # ढ़
        ((1, 3, 4, 5, 6), "य\u093C"),    # य़
    ],
)
def test_pointing_prefix_makes_nukta_letters(
    base_dots: tuple[int, ...], letter: str
) -> None:
    result = translate([cell(5), cell(*base_dots)])
    assert result.hindi_text == letter


def test_pointing_prefix_with_vowel_sign() -> None:
    """क + ⠐⠗ (ृ) -> कृ."""
    assert translate([cell(1, 3), cell(5), cell(1, 2, 3, 5)]).hindi_text == "कृ"


def test_vocalic_r_independent_and_dependent() -> None:
    assert translate([cell(5), cell(1, 2, 3, 5)]).hindi_text == "ऋ"
    assert translate([cell(1, 3), cell(5), cell(1, 2, 3, 5)]).hindi_text == "कृ"


def test_dangling_pointing_prefix_is_reported() -> None:
    result = translate([cell(5)])
    assert result.hindi_text == ""
    assert result.unknown_cells == [cell(5)]


# ---------------------------------------------------------------------------
# Numeric mode
# ---------------------------------------------------------------------------
def test_numeric_indicator_switches_to_digits() -> None:
    """⠼ ⠃ ⠚ ⠃ ⠙ -> "2024"."""
    cells = [cell(3, 4, 5, 6), cell(1, 2), cell(2, 4, 5), cell(1, 2), cell(1, 4, 5)]
    assert translate(cells).hindi_text == "2024"


@pytest.mark.parametrize(
    ("dots", "digit"),
    [
        ((1,), "1"),
        ((1, 2), "2"),
        ((1, 4), "3"),
        ((1, 4, 5), "4"),
        ((1, 5), "5"),
        ((1, 2, 4), "6"),
        ((1, 2, 4, 5), "7"),
        ((1, 2, 5), "8"),
        ((2, 4), "9"),
        ((2, 4, 5), "0"),
    ],
)
def test_every_digit(dots: tuple[int, ...], digit: str) -> None:
    result = translate([cell(3, 4, 5, 6), cell(*dots)])
    assert result.hindi_text == digit


def test_numeric_mode_resets_on_word_space() -> None:
    cells = [cell(3, 4, 5, 6), cell(1, 2), _SPACE, cell(1)]
    assert translate(cells).hindi_text == "2 अ"


def test_numeric_mode_resets_on_letter_sign() -> None:
    """⠰ is the Braille letter sign and ends a number run without output."""
    cells = [cell(3, 4, 5, 6), cell(1), cell(5, 6), cell(1)]
    assert translate(cells).hindi_text == "1अ"


def test_decimal_point_inside_numeric_mode() -> None:
    cells = [cell(3, 4, 5, 6), cell(1), cell(4, 6), cell(1, 2)]
    assert translate(cells).hindi_text == "1.2"


def test_number_sign_alone_is_letter_na() -> None:
    assert translate([cell(3, 4, 5, 6)]).hindi_text == "ण"


def test_number_sign_mid_word_is_letter_na() -> None:
    """गणित = ⠛ ⠼ ⠊ ⠞: ⠊ is a digit cell, but ⠼ is mid-word here."""
    cells = [cell(1, 2, 4, 5), cell(3, 4, 5, 6), cell(2, 4), cell(2, 3, 4, 5)]
    result = translate(cells)
    assert result.hindi_text == "गणित"


# ---------------------------------------------------------------------------
# Punctuation
# ---------------------------------------------------------------------------
def test_danda_is_full_stop() -> None:
    cells = [cell(1, 2, 3, 5), cell(3, 4, 5), cell(1, 3, 4), cell(2, 5, 6)]
    assert translate(cells).hindi_text == "राम।"


def test_double_danda() -> None:
    cells = [cell(1, 2, 3, 5), cell(3, 4, 5), cell(1, 3, 4), cell(2, 5, 6), cell(2, 5, 6)]
    assert translate(cells).hindi_text == "राम॥"


def test_comma_and_question_mark() -> None:
    cells = [
        cell(1, 2, 3, 5), cell(3, 4, 5), cell(1, 3, 4),  # राम
        cell(2),                                         # ,
        _SPACE,
        cell(1, 3), cell(3, 4),                          # कै
        cell(2, 3, 4), cell(1, 5),                       # से
        _SPACE,
        cell(1, 2, 5), cell(1, 3, 5),                    # हो
        cell(2, 3, 6),                                   # ?
    ]
    result = translate(cells)
    assert result.hindi_text == "राम, कैसे हो?"


def test_semicolon_and_hyphen() -> None:
    cells = [cell(1, 3), cell(2, 3), cell(1, 3), cell(3, 6), cell(1, 3)]
    assert translate(cells).hindi_text == "क;क-क"


# ---------------------------------------------------------------------------
# Multiple lines and word spacing
# ---------------------------------------------------------------------------
def test_multiple_lines_joined_with_newline() -> None:
    lines = [
        [cell(1, 3), cell(1, 3, 4), cell(1, 2, 3)],        # कमल
        [cell(1, 2, 3, 5), cell(3, 4, 5), cell(1, 3, 4)],  # राम
    ]
    assert translate(*lines).hindi_text == "कमल\nराम"


def test_spaces_between_words_are_preserved() -> None:
    cells = [cell(1, 3), _SPACE, _SPACE, cell(1, 3)]
    assert translate(cells).hindi_text == "क  क"


# ---------------------------------------------------------------------------
# Robustness: unknown and malformed cells
# ---------------------------------------------------------------------------
def test_unknown_cells_are_logged_and_decoding_continues() -> None:
    result = translate([cell(1, 3), "abc123", "111", cell(1, 3, 4)])
    assert result.hindi_text == "कम"
    assert result.unknown_cells == ["abc123", "111"]


def test_valid_but_unmapped_cell_is_logged() -> None:
    unmapped = cell(2, 3, 5, 6)  # ⠶: not used by Hindi Bharati Braille
    result = translate([cell(1, 3), unmapped, cell(1, 3, 4)])
    assert result.hindi_text == "कम"
    assert result.unknown_cells == [unmapped]


def test_unknown_cell_keeps_consonant_state() -> None:
    """A bad cell between a consonant and a matra must not break the matra."""
    result = translate([cell(1, 3), "xxxxxx", cell(3, 4, 5)])
    assert result.hindi_text == "का"
    assert result.unknown_cells == ["xxxxxx"]


def test_never_raises_on_garbage() -> None:
    garbage = ["", "0", "10101", "1010101", "abcde1", "11111x", "\u0915"]
    result = translate(garbage)
    assert result.hindi_text == ""
    assert result.unknown_cells == garbage


@pytest.mark.parametrize("bad", [None, 5, 3.5, True, ["101010"]])
def test_non_string_cells_do_not_crash(bad: object) -> None:
    result = bits_to_hindi(GridResult(lines=[[bad]], annotated_image=_IMAGE))
    assert result.hindi_text == ""
    assert len(result.unknown_cells) == 1
