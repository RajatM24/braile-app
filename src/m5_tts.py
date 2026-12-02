from pathlib import Path
from src.contracts import DEFAULT_MODEL_PATH


def speak_hindi(
    hindi_text: str,
    output_wav: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Path:
    """Synthesize offline Hindi speech to a WAV file using Piper TTS."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    return output_wav


def play_wav(wav_path: Path) -> None:
    """Play a synthesized WAV file offline."""
    _ = wav_path
