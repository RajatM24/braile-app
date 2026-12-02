from pathlib import Path
import numpy as np
from src.contracts import DotDetectionResult


def detect_dots(image_path: Path) -> DotDetectionResult:
    """Detect raised Braille dots from an image file."""
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    return DotDetectionResult(dots=[], avg_radius=0.0, debug_image=blank)
