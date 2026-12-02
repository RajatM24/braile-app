import numpy as np
from src.contracts import GridResult, TranslationResult
from src.m3_hindi_mapper import bits_to_hindi


def test_bits_to_hindi_contract() -> None:
    dummy_img = np.zeros((50, 50, 3), dtype=np.uint8)
    grid = GridResult(lines=[], annotated_image=dummy_img)
    result = bits_to_hindi(grid)
    assert isinstance(result, TranslationResult)
    assert isinstance(result.hindi_text, str)
