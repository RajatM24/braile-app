import numpy as np
from src.contracts import DotDetectionResult, GridResult
from src.m2_grid_cells import dots_to_cells


def test_dots_to_cells_contract() -> None:
    dummy_img = np.zeros((50, 50, 3), dtype=np.uint8)
    detection = DotDetectionResult(dots=[], avg_radius=3.0, debug_image=dummy_img)
    result = dots_to_cells(detection)
    assert isinstance(result, GridResult)
    assert isinstance(result.lines, list)
