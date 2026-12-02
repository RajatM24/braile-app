from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

DEFAULT_MODEL_PATH = Path("models/hi_IN-pratham-medium.onnx")


@dataclass
class DotDetectionResult:
    """Output of src/m1_dot_detect.py -> detect_dots()."""

    dots: list[tuple[int, int]]
    avg_radius: float
    debug_image: np.ndarray


@dataclass
class GridResult:
    """Output of src/m2_grid_cells.py -> dots_to_cells()."""

    lines: list[list[str]]
    annotated_image: np.ndarray


@dataclass
class TranslationResult:
    """Output of src/m3_hindi_mapper.py -> bits_to_hindi()."""

    hindi_text: str
    unknown_cells: list[str] = field(default_factory=list)
