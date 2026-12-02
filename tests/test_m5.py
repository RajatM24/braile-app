from pathlib import Path
from src.m5_tts import speak_hindi


def test_speak_hindi_contract(tmp_path: Path) -> None:
    out_wav = tmp_path / "sample.wav"
    result = speak_hindi("नमस्ते", out_wav)
    assert isinstance(result, Path)
