from pathlib import Path

import cv2
import numpy as np

from src.contracts import DotDetectionResult, GridResult, TranslationResult
from src.pipeline import run_pipeline


def test_pipeline_contract(tmp_path: Path) -> None:
    image_path = tmp_path / "blank.png"
    cv2.imwrite(str(image_path), np.full((80, 120), 255, dtype=np.uint8))
    out_wav = tmp_path / "pipeline.wav"

    dots, grid, text, wav = run_pipeline(image_path, output_wav=out_wav)

    assert isinstance(dots, DotDetectionResult)
    assert isinstance(grid, GridResult)
    assert isinstance(text, TranslationResult)
    assert isinstance(wav, Path)
