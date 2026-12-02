from pathlib import Path
from src.contracts import (
    DEFAULT_MODEL_PATH,
    DotDetectionResult,
    GridResult,
    TranslationResult,
)
from src.m1_dot_detect import detect_dots
from src.m2_grid_cells import dots_to_cells
from src.m3_hindi_mapper import bits_to_hindi
from src.m5_tts import speak_hindi


def run_pipeline(
    image_path: Path,
    output_wav: Path = Path("tmp/output.wav"),
    model_path: Path = DEFAULT_MODEL_PATH,
) -> tuple[DotDetectionResult, GridResult, TranslationResult, Path]:
    """Run end-to-end Hindi Braille OCR and offline speech generation."""
    dots_res = detect_dots(image_path)
    grid_res = dots_to_cells(dots_res)
    text_res = bits_to_hindi(grid_res)
    wav_path = speak_hindi(text_res.hindi_text, output_wav, model_path)
    return dots_res, grid_res, text_res, wav_path
