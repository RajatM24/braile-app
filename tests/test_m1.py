from pathlib import Path
from src.contracts import DotDetectionResult
from src.m1_dot_detect import detect_dots


def test_detect_dots_contract() -> None:
    result = detect_dots(Path("dummy.png"))
    assert isinstance(result, DotDetectionResult)
    assert isinstance(result.dots, list)
