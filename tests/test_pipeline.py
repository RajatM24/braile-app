from pathlib import Path
from src.contracts import DotDetectionResult, GridResult, TranslationResult
from src.pipeline import run_pipeline


def test_pipeline_contract(tmp_path: Path) -> None:
    out_wav = tmp_path / "pipeline.wav"
    dots, grid, text, wav = run_pipeline(Path("dummy.png"), output_wav=out_wav)
    assert isinstance(dots, DotDetectionResult)
    assert isinstance(grid, GridResult)
    assert isinstance(text, TranslationResult)
    assert isinstance(wav, Path)
