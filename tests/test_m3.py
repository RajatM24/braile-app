"""Unit tests for the Bharati Braille -> Devanagari decoder (`src/m3_hindi_mapper.py`).

The helper ``cell()`` below is an independent re-implementation of the
project's 6-bit convention (dot numbers 1-6 -> "0"/"1"), so the expected
values are written in terms of standard dot numbers rather than in terms
of the module's own tables.
"""

import numpy as np
import pytest

from src.contracts import GridResult, TranslationResult
from src.m3_hindi_mapper import _LineDecoder, bits_to_hindi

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
    """न म ् स त े -> "नमस्ते" (halant prefixes the half consonant)."""
    result = translate(["101110", "101100", "000100", "011100", "011110", "100010"])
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
# Halant: always prefixes and halves the FOLLOWING consonant
# ---------------------------------------------------------------------------
def test_halant_builds_conjunct_sa_ta() -> None:
    """⠈ + स + त = स्त."""
    result = translate([cell(4), cell(2, 3, 4), cell(2, 3, 4, 5)])
    assert result.hindi_text == "स्त"


def test_halant_builds_ksha_tra_jnya() -> None:
    assert translate([cell(4), cell(1, 3), cell(1, 2, 3, 4, 6)]).hindi_text == "क्ष"
    assert translate([cell(4), cell(2, 3, 4, 5), cell(1, 2, 3, 5)]).hindi_text == "त्र"
    assert translate([cell(4), cell(2, 4, 5), cell(2, 5)]).hindi_text == "ज्ञ"


def test_halant_never_modifies_preceding_consonant() -> None:
    """A trailing ⠈ with no following consonant must not add ् to क."""
    assert translate([cell(1, 3), cell(4)]).hindi_text == "क"


def test_halant_applies_to_following_consonant_shabdacha() -> None:
    cells = "100101 000100 110000 100110 001110 100100 001110".split()
    result = translate(cells)
    assert result.hindi_text == "शब्दाचा"
    assert result.unknown_cells == []


def test_halant_applies_to_following_consonant_ranya() -> None:
    cells = "111010 000100 001111 101111 001110".split()
    result = translate(cells)
    assert result.hindi_text == "रण्या"
    assert result.unknown_cells == []


def test_halant_applies_to_following_consonant_olandlya() -> None:
    cells = (
        "101010 111000 001110 000011 110101 "
        "000100 111000 101111 001110"
    ).split()
    result = translate(cells)
    assert result.hindi_text == "ओलांडल्या"
    assert result.unknown_cells == []


@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        (
            "000100 101100 110010 001111 010100".split(),
            "म्हणि",
        ),
        (
            "100101 110010 001110 000100 001111 101111 001110 111000 001110".split(),
            "शहाण्याला",
        ),
        (
            "111100 101001 000100 011100 011110 101000".split(),
            "पुस्तक",
        ),
        (
            "000100 011110 101111 001110 111000 001110".split(),
            "त्याला",
        ),
    ],
)
def test_halant_keeps_working_prefix_words(
    cells: list[str], expected: str
) -> None:
    result = translate(cells)
    assert result.hindi_text == expected
    assert result.unknown_cells == []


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


# ---------------------------------------------------------------------------
# 1-bit Hamming-distance orthographic correction (IEEE ablation toggle)
# ---------------------------------------------------------------------------


def translate_with_correction(
    enable: bool, *lines: list[str]
) -> TranslationResult:
    """Run the decoder with an explicit correction flag."""

    return bits_to_hindi(
        GridResult(lines=[list(line) for line in lines], annotated_image=_IMAGE),
        enable_correction=enable,
    )


def test_correction_default_matches_explicit_true() -> None:
    cells = [
        cell(1, 3, 4, 5), cell(1, 3, 4), cell(4), cell(2, 3, 4),
        cell(2, 3, 4, 5), cell(1, 5),
    ]
    default = bits_to_hindi(
        GridResult(lines=[cells], annotated_image=_IMAGE)
    )
    explicit = translate_with_correction(True, cells)

    assert default.hindi_text == explicit.hindi_text == "नमस्ते"
    assert default.unknown_cells == explicit.unknown_cells == []


@pytest.mark.parametrize(
    "cells",
    [
        # नमस्ते
        [cell(1, 3, 4, 5), cell(1, 3, 4), cell(4), cell(2, 3, 4),
         cell(2, 3, 4, 5), cell(1, 5)],
        # हिन्दी अमर किताब कोयल
        [
            cell(1, 2, 5), cell(2, 4), cell(4), cell(1, 3, 4, 5),
            cell(1, 4, 5), cell(3, 5), _SPACE,
            cell(1), cell(1, 3, 4), cell(1, 2, 3, 5), _SPACE,
            cell(1, 3), cell(2, 4), cell(2, 3, 4, 5), cell(3, 4, 5),
            cell(1, 2), _SPACE,
            cell(1, 3), cell(1, 3, 5), cell(1, 3, 4, 5, 6), cell(1, 2, 3),
        ],
        # numeric mode: 2024
        [cell(3, 4, 5, 6), cell(1, 2), cell(2, 4, 5), cell(1, 2), cell(1, 4, 5)],
    ],
)
def test_clean_text_is_identical_with_and_without_correction(
    cells: list[str],
) -> None:
    corrected = translate_with_correction(True, cells)
    baseline = translate_with_correction(False, cells)

    assert corrected.hindi_text == baseline.hindi_text
    assert corrected.unknown_cells == baseline.unknown_cells == []


def test_one_bit_shadow_drop_is_repaired_to_consonant() -> None:
    # क (dots 1+3) loses dot 1, leaving only dot 3 — the candrabindu cell.
    # Bare candrabindu at word start is illegal, and exactly one Hamming-1
    # candidate (क) is grammatical, so the corrector repairs it.
    broken = [cell(3), cell(1, 3, 4), cell(1, 2, 3)]

    repaired = translate_with_correction(True, broken)
    ablated = translate_with_correction(False, broken)

    assert repaired.hindi_text == "कमल"
    assert repaired.unknown_cells == []
    assert ablated.hindi_text == "ँमल"
    assert ablated.unknown_cells == []


def test_matra_at_word_start_stays_an_independent_vowel() -> None:
    # A vowel cell has a legitimate independent-letter reading at word start,
    # so it is not an illegal sequence and the corrector must not touch it.
    corrected = translate_with_correction(True, [cell(3, 4, 5)])
    baseline = translate_with_correction(False, [cell(3, 4, 5)])

    assert corrected.hindi_text == baseline.hindi_text == "आ"
    assert corrected.unknown_cells == baseline.unknown_cells == []


def test_ambiguous_one_bit_unknown_is_not_guessed() -> None:
    # ⠶ (dots 2,3,5,6) is not in the Hindi table and has several equally
    # grammatical Hamming-1 neighbours (झ, ट, फ), so no repair is allowed.
    unmapped = cell(2, 3, 5, 6)

    corrected = translate_with_correction(True, [unmapped])
    baseline = translate_with_correction(False, [unmapped])

    assert corrected.hindi_text == baseline.hindi_text == ""
    assert corrected.unknown_cells == [unmapped]
    assert baseline.unknown_cells == [unmapped]


def test_dangling_halant_is_not_guessed() -> None:
    corrected = translate_with_correction(True, [cell(4)])
    baseline = translate_with_correction(False, [cell(4)])

    assert corrected.hindi_text == baseline.hindi_text == ""
    assert corrected.unknown_cells == baseline.unknown_cells == []


def test_correction_keeps_consonant_state_for_following_matra() -> None:
    # Repaired क must still accept the following ा as a dependent matra.
    broken = [cell(3), cell(3, 4, 5)]

    result = translate_with_correction(True, broken)

    assert result.hindi_text == "का"
    assert result.unknown_cells == []


# ---------------------------------------------------------------------------
# Pluggable language tables: Hindi (default), English, Russian, custom
# ---------------------------------------------------------------------------


def translate_lang(
    *lines: list[str],
    language: str = "hi",
    enable_correction: bool = True,
    custom_table: dict[str, str] | None = None,
    correction_mode: str = "safe",
) -> TranslationResult:
    """Run the decoder with an explicit language or custom table."""

    return bits_to_hindi(
        GridResult(lines=[list(line) for line in lines], annotated_image=_IMAGE),
        enable_correction=enable_correction,
        language=language,
        custom_table=custom_table,
        correction_mode=correction_mode,
    )


def test_hindi_is_still_the_default_language() -> None:
    cells = [cell(1, 3), cell(1, 3, 4), cell(1, 2, 3)]

    assert translate_lang(cells).hindi_text == "कमल"
    assert translate_lang(cells, language="hi").hindi_text == "कमल"


def test_unsupported_language_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported language"):
        translate_lang([cell(1, 3)], language="fr")


# -- English Grade 1 --------------------------------------------------------

_EN_HELLO = [cell(1, 2, 5), cell(1, 5), cell(1, 2, 3), cell(1, 2, 3), cell(1, 3, 5)]


def test_english_letters_decode_to_lowercase() -> None:
    result = translate_lang(_EN_HELLO, language="en")

    assert result.hindi_text == "hello"
    assert result.unknown_cells == []


def test_english_capital_indicator_uppercases_next_letter() -> None:
    result = translate_lang([cell(6)] + _EN_HELLO, language="en")

    assert result.hindi_text == "Hello"
    assert result.unknown_cells == []


def test_english_capital_indicator_can_capitalize_each_letter() -> None:
    cells: list[str] = []
    for letter in _EN_HELLO:
        cells.extend([cell(6), letter])

    assert translate_lang(cells, language="en").hindi_text == "HELLO"


def test_english_numeric_mode_decodes_all_digits() -> None:
    cells = [
        cell(3, 4, 5, 6),  # number sign
        cell(1), cell(1, 2), cell(1, 4), cell(1, 4, 5), cell(1, 5),
        cell(1, 2, 4), cell(1, 2, 4, 5), cell(1, 2, 5), cell(2, 4),
        cell(2, 4, 5),
    ]

    assert translate_lang(cells, language="en").hindi_text == "1234567890"


def test_english_numeric_mode_ends_at_space() -> None:
    cells = [cell(3, 4, 5, 6), cell(1), _SPACE, cell(1, 2, 5), cell(2, 4)]

    assert translate_lang(cells, language="en").hindi_text == "1 hi"


def test_english_basic_punctuation() -> None:
    cells = [
        cell(1, 2, 5), cell(2, 4), cell(2),  # hi,
        _SPACE,
        cell(1, 3, 5), cell(1, 3), cell(2, 3, 6),  # ok?
    ]

    assert translate_lang(cells, language="en").hindi_text == "hi, ok?"


def test_english_apostrophe_and_hyphen() -> None:
    cells = [
        cell(1, 4, 5), cell(1, 3, 5), cell(1, 3, 4, 5), cell(3),
        cell(2, 3, 4, 5),  # don't
        _SPACE,
        cell(2, 4, 5, 6), cell(1, 5), cell(1, 2, 3), cell(1, 2, 3),
        cell(3, 6),  # well-
        cell(1, 2), cell(1, 5), cell(2, 4), cell(1, 3, 4, 5), cell(1, 2, 4, 5),
        # being
    ]

    assert translate_lang(cells, language="en").hindi_text == "don't well-being"


def test_english_unique_one_bit_unknown_is_repaired() -> None:
    # ⠵-like pattern (dots 1,2,4,6) is not an English symbol; its only
    # Hamming-1 neighbour in the English table is f (dots 1,2,4).
    broken = cell(1, 2, 4, 6)

    corrected = translate_lang([broken], language="en", enable_correction=True)
    baseline = translate_lang([broken], language="en", enable_correction=False)

    assert corrected.hindi_text == "f"
    assert corrected.unknown_cells == []
    assert baseline.hindi_text == ""
    assert baseline.unknown_cells == [broken]


def test_english_ambiguous_one_bit_unknown_is_not_guessed() -> None:
    # All six dots raised is one bit away from both q and y in English.
    unmapped = cell(1, 2, 3, 4, 5, 6)

    corrected = translate_lang([unmapped], language="en", enable_correction=True)

    assert corrected.hindi_text == ""
    assert corrected.unknown_cells == [unmapped]


# -- Russian Grade 1 --------------------------------------------------------

_RUSSIAN_ALPHABET = [
    ((1,), "а"),
    ((1, 2), "б"),
    ((2, 4, 5, 6), "в"),
    ((1, 2, 4, 5), "г"),
    ((1, 4, 5), "д"),
    ((1, 5), "е"),
    ((1, 6), "ё"),
    ((2, 4, 5), "ж"),
    ((1, 3, 5, 6), "з"),
    ((2, 4), "и"),
    ((1, 2, 3, 4, 6), "й"),
    ((1, 3), "к"),
    ((1, 2, 3), "л"),
    ((1, 3, 4), "м"),
    ((1, 3, 4, 5), "н"),
    ((1, 3, 5), "о"),
    ((1, 2, 3, 4), "п"),
    ((1, 2, 3, 5), "р"),
    ((2, 3, 4), "с"),
    ((2, 3, 4, 5), "т"),
    ((1, 3, 6), "у"),
    ((1, 2, 4), "ф"),
    ((1, 2, 5), "х"),
    ((1, 4), "ц"),
    ((1, 2, 3, 4, 5), "ч"),
    ((1, 5, 6), "ш"),
    ((1, 3, 4, 6), "щ"),
    ((1, 2, 3, 5, 6), "ъ"),
    ((2, 3, 4, 6), "ы"),
    ((2, 3, 4, 5, 6), "ь"),
    ((2, 4, 6), "э"),
    ((1, 2, 5, 6), "ю"),
    ((1, 2, 4, 6), "я"),
]


@pytest.mark.parametrize(("dots", "letter"), _RUSSIAN_ALPHABET)
def test_russian_every_letter(dots: tuple[int, ...], letter: str) -> None:
    assert translate_lang([cell(*dots)], language="ru").hindi_text == letter


_RU_PRIVET = [
    cell(1, 2, 3, 4), cell(1, 2, 3, 5), cell(2, 4),
    cell(2, 4, 5, 6), cell(1, 5), cell(2, 3, 4, 5),
]


def test_russian_word_and_capital_indicator() -> None:
    assert translate_lang(_RU_PRIVET, language="ru").hindi_text == "привет"
    assert (
        translate_lang([cell(6)] + _RU_PRIVET, language="ru").hindi_text
        == "Привет"
    )


def test_russian_digits_and_period() -> None:
    cells = [cell(3, 4, 5, 6), cell(1), cell(1, 2), cell(1, 4), cell(2, 5, 6)]

    assert translate_lang(cells, language="ru").hindi_text == "123."


def test_russian_basic_punctuation() -> None:
    cells = [
        cell(1, 2, 3, 4), cell(1, 2, 3, 5), cell(2, 4),
        cell(2, 4, 5, 6), cell(1, 5), cell(2, 3, 4, 5),  # привет
        cell(2),  # ,
        _SPACE,
        cell(1, 2, 5), cell(1, 3, 5), cell(1, 2, 3, 5),
        cell(1, 3, 5), cell(1, 5, 6), cell(1, 3, 5),  # хорошо
        cell(2, 3, 6),  # ?
    ]

    assert translate_lang(cells, language="ru").hindi_text == "привет, хорошо?"


# -- Marathi-specific mapping and Braille rub-out erasure -------------------


def test_marathi_cell_101101_maps_to_candra_o_matra() -> None:
    result = translate_lang(
        ["110101", "101101", "010011"],
        language="mr",
    )
    assert result.hindi_text == "डॉ।"
    assert result.unknown_cells == []


def test_hindi_cell_101101_keeps_short_o_matra() -> None:
    result = translate_lang(
        ["110101", "101101", "010011"],
        language="hi",
    )
    assert result.hindi_text == "डॊ।"
    assert result.unknown_cells == []


def test_three_consecutive_full_cells_are_stripped_as_erasure() -> None:
    cells = [cell(1, 3), "111111", "111111", "111111", cell(1, 3, 4)]
    result = translate(cells)
    assert result.hindi_text == "कम"
    assert result.unknown_cells == []


def test_dense_5_to_6_dot_run_is_stripped_as_erasure() -> None:
    cells = ["111110", "111111", "111101", _SPACE, cell(1, 3)]
    result = translate(cells)
    assert result.hindi_text == "क"
    assert result.unknown_cells == []


def test_dense_rubout_run_at_start_of_marathi_line_is_stripped() -> None:
    cells = (
        "110110 111100 111100 111111 111111 111111 "
        "001111 111110 111111 111101 000000 "
        "001111 100000 010011"
    ).split()
    result = translate_lang(cells, language="mr")
    assert result.hindi_text == "1।"
    assert result.unknown_cells == []
    assert "ढ" not in result.hindi_text
    assert "क्ष" not in result.hindi_text


def test_erasure_between_words_keeps_single_separator() -> None:
    cells = [
        cell(1, 3), _SPACE,
        "111111", "111111", "111111",
        _SPACE, cell(1, 3, 4),
    ]
    result = translate(cells)
    assert result.hindi_text == "क म"
    assert result.unknown_cells == []


def test_erasure_preserves_space_boundary_between_surviving_tokens() -> None:
    cells = (
        "100110 111111 101100 111111 111111 111110 "
        "001111 111110 111110 111101 000000 "
        "001110 100000 010011"
    ).split()
    result = translate_lang(cells, language="mr")
    assert result.hindi_text == "दढम आअ।"
    assert result.unknown_cells == []


def test_dense_five_dot_run_without_full_cell_is_not_stripped() -> None:
    cells = ["111110", "111110", "111110"]
    result = translate_lang(cells, language="mr")
    assert result.hindi_text == "क्षक्षक्ष"
    assert result.unknown_cells == []


# -- Marathi deterministic punctuation context and 1-bit token repair -------

_MR_NAHAHMI = "101110 110010 110010 101100 001010".split()
_MR_BAMLAVE = "110000 101100 111000 001110 111001 100010".split()
_MR_AARE = "001110 111010 100010".split()
_MR_BOLAGYAN = "110000 101010 111000 100011 101110".split()
_MR_LARANYAPEKSHA = (
    "111000 111010 000100 001111 101111 001110 111100 100010 111110 001110"
).split()
_MR_DUKHACHI = "100110 110011 000100 000101 001110 100100 001010".split()
_MR_DIAIT = "100110 010100 001100 011110".split()
_MR_MAHANI = "000100 101100 110010 001111 010100".split()
_MR_KON = "101000 101010 101110".split()


@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        (["001111", "100000", "010010"], "1।"),
        (["001111", "110000", "010010"], "2।"),
        (["001111", "110000", "010001"], "2।"),
        (
            "011100 101001 111001 010100 100100 001110 111010 010010".split(),
            "सुविचार:",
        ),
        (
            "110000 101100 111000 001110 111001 100010 010001".split(),
            "बमलावे।",
        ),
    ],
)
def test_marathi_context_rules_resolve_danda_and_heading_colon(
    cells: list[str], expected: str
) -> None:
    result = translate_lang(cells, language="mr")
    assert result.hindi_text == expected
    assert result.unknown_cells == []


@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        ("110000 010010 111000".split(), "बञल"),
        ("010001 101000".split(), "ऎक"),
    ],
)
def test_marathi_context_rules_keep_midword_nya_and_short_e(
    cells: list[str], expected: str
) -> None:
    result = translate_lang(cells, language="mr")
    assert result.hindi_text == expected


def test_marathi_context_rules_also_run_when_correction_is_off() -> None:
    result = translate_lang(
        ["001111", "110000", "010001"],
        language="mr",
        enable_correction=False,
    )
    assert result.hindi_text == "2।"


@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        (_MR_NAHAHMI, "नेहमी"),
        (_MR_AARE, "आहे"),
        (_MR_BOLAGYAN, "बोलून"),
        (_MR_LARANYAPEKSHA, "करण्यापेक्षा"),
        (_MR_DIAIT, "दिसत"),
    ],
)
def test_marathi_valid_token_1bit_repair(
    cells: list[str], expected: str
) -> None:
    result = translate_lang(cells, language="mr")
    assert result.hindi_text == expected
    assert result.unknown_cells == []


def test_marathi_valid_token_1bit_repair_requires_correction_on() -> None:
    result = translate_lang(
        _MR_NAHAHMI,
        language="mr",
        enable_correction=False,
    )
    assert result.hindi_text == "नहहमी"


def test_marathi_valid_token_1bit_repair_is_safe_mode_only() -> None:
    result = translate_lang(
        _MR_NAHAHMI,
        language="mr",
        correction_mode="rules",
    )
    assert result.hindi_text == "नहहमी"
    assert result.unknown_cells == []


def test_marathi_valid_token_repair_preserves_trailing_danda() -> None:
    result = translate_lang([*_MR_AARE, "010011"], language="mr")
    assert result.hindi_text == "आहे।"
    assert result.unknown_cells == []


@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        (_MR_BAMLAVE, "बमलावे"),
        (_MR_DUKHACHI, "दूख्आची"),
        (_MR_KON, "कोन"),
    ],
)
def test_marathi_1bit_repair_does_not_blindly_change_tokens(
    cells: list[str], expected: str
) -> None:
    result = translate_lang(cells, language="mr")
    assert result.hindi_text == expected


def test_marathi_uncertain_token_is_flagged_not_changed() -> None:
    result = translate_lang(_MR_MAHANI, language="mr")
    assert result.hindi_text == "म्हणि"
    assert result.unknown_cells == _MR_MAHANI


def test_right_context_preview_uses_post_candidate_state() -> None:
    decoder = _LineDecoder(
        [],
        True,
        language="mr",
        correction_mode="safe",
    )
    # अएलर: replacing अ (100000) with क (101000) makes the following
    # ए cell preview as the dependent matra े rather than independent ए.
    items = ["100000", "100010", "111000", "111010"]
    assert decoder._right_context(items, 1) == "एल"
    assert decoder._right_context(
        items,
        1,
        candidate_cell="101000",
    ) == "ेल"
    repaired = translate_lang(
        ["101000", *items[1:]],
        language="mr",
    )
    assert repaired.hindi_text == "केलर"


# -- Custom tables ----------------------------------------------------------

_CUSTOM_TABLE = {
    cell(1): "A",
    cell(1, 2): "B",
    cell(1, 4): "C",
}


def test_custom_table_decodes_literally() -> None:
    result = translate_lang(
        [cell(1), cell(1, 2), _SPACE, cell(1, 4)],
        custom_table=_CUSTOM_TABLE,
    )

    assert result.hindi_text == "AB C"
    assert result.unknown_cells == []


def test_custom_table_reports_unmapped_cells() -> None:
    unmapped = cell(2, 3, 5, 6)

    result = translate_lang([cell(1), unmapped], custom_table=_CUSTOM_TABLE)

    assert result.hindi_text == "A"
    assert result.unknown_cells == [unmapped]


def test_custom_table_overrides_the_builtin_language_table() -> None:
    result = translate_lang(
        [cell(1, 3)],
        language="hi",
        custom_table={cell(1, 3): "X"},
    )

    assert result.hindi_text == "X"


def test_custom_table_rejects_malformed_keys() -> None:
    with pytest.raises(ValueError, match="6-bit"):
        translate_lang([cell(1)], custom_table={"1000": "A"})


def test_custom_table_rejects_non_string_values() -> None:
    with pytest.raises(ValueError, match="values must be strings"):
        translate_lang(
            [cell(1)],
            custom_table={cell(1): 1},  # type: ignore[dict-item]
        )


def test_custom_table_must_be_a_mapping() -> None:
    with pytest.raises(TypeError, match="custom_table must be a dict"):
        translate_lang(
            [cell(1)],
            custom_table=[(cell(1), "A")],  # type: ignore[arg-type]
        )


# -- Correction modes and language isolation --------------------------------


@pytest.mark.parametrize("mode", ["full", "unknown-mode"])
def test_invalid_correction_mode_raises_value_error(mode: str) -> None:
    with pytest.raises(ValueError, match="Unsupported correction mode"):
        bits_to_hindi(
            GridResult(lines=[[cell(1, 3)]], annotated_image=_IMAGE),
            correction_mode=mode,
        )


def test_marathi_without_model_falls_back_to_rules(tmp_path) -> None:
    unknown = cell(2, 3, 5, 6)
    result = bits_to_hindi(
        GridResult(
            lines=[[cell(1, 3), unknown, cell(1, 2, 3)]],
            annotated_image=_IMAGE,
        ),
        language="mr",
        correction_mode="safe",
        model_dir=tmp_path,
    )

    assert result.hindi_text == "कल"
    assert result.unknown_cells == [unknown]
