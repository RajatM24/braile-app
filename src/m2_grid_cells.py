from src.contracts import DotDetectionResult, GridResult


def dots_to_cells(detection: DotDetectionResult) -> GridResult:
    """Group detected (x, y) dots into horizontal lines of 6-bit Braille cells."""
    return GridResult(lines=[], annotated_image=detection.debug_image.copy())
