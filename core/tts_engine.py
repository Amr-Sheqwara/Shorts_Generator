"""Text-to-Speech engine using edge-tts with WordBoundary timestamp capture."""

import asyncio
import inspect
from pathlib import Path
from typing import Any

import edge_tts

VOICE_CONFIG: dict[str, dict[str, str]] = {
    "NOOB": {
        "voice": "en-US-BrianNeural",
        "rate": "+12%",
        "pitch": "+10Hz",
        "kokoro_voice": "am_puck",
        "kokoro_speed": "1.12",
    },
    "PROF": {
        "voice": "en-US-AndrewNeural",
        "rate": "-2%",
        "pitch": "-6Hz",
        "kokoro_voice": "am_michael",
        "kokoro_speed": "0.98",
    },
}

_KOKORO_INSTANCE = None
_KOKORO_MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
_KOKORO_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"


def _ensure_kokoro_models(models_dir: Path) -> tuple[Path, Path]:
    """Download kokoro-v1.0 ONNX model and voices bundle once if missing."""
    import urllib.request

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "kokoro-v1.0.onnx"
    voices_path = models_dir / "voices-v1.0.bin"
    if not model_path.exists():
        print(f"[tts_engine] Downloading Kokoro ONNX model to {model_path}...")
        urllib.request.urlretrieve(_KOKORO_MODEL_URL, model_path)
    if not voices_path.exists():
        print(f"[tts_engine] Downloading Kokoro voices to {voices_path}...")
        urllib.request.urlretrieve(_KOKORO_VOICES_URL, voices_path)
    return model_path, voices_path


def _run_kokoro_tts(text: str, speaker_key: str, output_audio: Path) -> list[dict[str, Any]]:
    """Synthesize speech locally using kokoro-onnx (Python 3.14 compatible)."""
    global _KOKORO_INSTANCE
    import soundfile as sf
    from kokoro_onnx import Kokoro

    if _KOKORO_INSTANCE is None:
        models_dir = Path(__file__).resolve().parent.parent / "build" / "models"
        model_path, voices_path = _ensure_kokoro_models(models_dir)
        _KOKORO_INSTANCE = Kokoro(str(model_path), str(voices_path))

    cfg = VOICE_CONFIG[speaker_key]
    samples, sample_rate = _KOKORO_INSTANCE.create(
        text,
        voice=cfg["kokoro_voice"],
        speed=float(cfg["kokoro_speed"]),
        lang="en-us",
    )

    wav_tmp = output_audio.with_suffix(".wav")
    sf.write(str(wav_tmp), samples, sample_rate)

    # Convert to MP3 so mutagen.mp3.MP3 and FFmpeg pipeline stay uniform
    if output_audio.suffix.lower() == ".mp3":
        import subprocess

        subprocess.run(
            ["ffmpeg", "-y", "-i", str(wav_tmp), "-codec:a", "libmp3lame", "-b:a", "192k", str(output_audio)],
            capture_output=True,
            check=True,
        )
        wav_tmp.unlink(missing_ok=True)
    else:
        wav_tmp.replace(output_audio)

    # Extract word timestamps via faster-whisper
    from faster_whisper import WhisperModel

    model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(output_audio), word_timestamps=True)
    timings: list[dict[str, Any]] = []
    for seg in segments:
        for w in seg.words or []:
            start_ms = int(round(w.start * 1000))
            end_ms = max(start_ms + 1, int(round(w.end * 1000)))
            timings.append(
                {
                    "word": w.word.strip(),
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                }
            )
    return timings


def _supports_boundary_param() -> bool:
    sig = inspect.signature(edge_tts.Communicate.__init__)
    return "boundary" in sig.parameters


async def synthesize_line(
    text: str,
    speaker: str,
    output_mp3: Path,
) -> list[dict[str, Any]]:
    """Synthesize a dialogue line to MP3 and return word-level millisecond timestamps.

    Args:
        text: Dialogue text to synthesize.
        speaker: Character identifier ("NOOB" or "PROF").
        output_mp3: Destination path for the generated MP3 file.

    Returns:
        List of dicts with keys: "word" (str), "start_ms" (int), "end_ms" (int).
    """
    speaker_key = speaker.upper()
    if speaker_key not in VOICE_CONFIG:
        raise ValueError(f"Unsupported speaker '{speaker}'. Expected one of {list(VOICE_CONFIG)}.")

    cfg = VOICE_CONFIG[speaker_key]
    output_mp3 = Path(output_mp3)
    output_mp3.parent.mkdir(parents=True, exist_ok=True)

    kwargs: dict[str, Any] = {
        "text": text,
        "voice": cfg["voice"],
        "rate": cfg["rate"],
        "pitch": cfg["pitch"],
    }
    if _supports_boundary_param():
        kwargs["boundary"] = "WordBoundary"

    last_exc: Exception | None = None
    for attempt in range(1, 4):
        word_timings: list[dict[str, Any]] = []
        try:
            communicate = edge_tts.Communicate(**kwargs)
            with output_mp3.open("wb") as audio_file:
                async for chunk in communicate.stream():
                    chunk_type = chunk.get("type")
                    if chunk_type == "audio":
                        audio_file.write(chunk["data"])
                    elif chunk_type == "WordBoundary":
                        offset_sec = chunk["offset"] / 10_000_000
                        duration_sec = chunk["duration"] / 10_000_000
                        start_ms = int(round(offset_sec * 1000))
                        end_ms = int(round((offset_sec + duration_sec) * 1000))
                        word_timings.append(
                            {
                                "word": chunk["text"],
                                "start_ms": start_ms,
                                "end_ms": max(start_ms + 1, end_ms),
                            }
                        )
            return word_timings
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                await asyncio.sleep(1.5 * attempt)

    raise RuntimeError(f"edge-tts failed after 3 attempts for speaker '{speaker_key}': {last_exc}") from last_exc


def run_tts(
    text: str,
    speaker: str,
    output_mp3: Path,
    backend: str = "edge",
) -> list[dict[str, Any]]:
    """Synchronous wrapper supporting 'edge' (default) and 'kokoro' (offline) backends."""
    speaker_key = speaker.upper()
    if speaker_key not in VOICE_CONFIG:
        raise ValueError(f"Unsupported speaker '{speaker}'. Expected one of {list(VOICE_CONFIG)}.")

    output_mp3 = Path(output_mp3)
    output_mp3.parent.mkdir(parents=True, exist_ok=True)

    if backend == "kokoro":
        return _run_kokoro_tts(text=text, speaker_key=speaker_key, output_audio=output_mp3)
    return asyncio.run(synthesize_line(text=text, speaker=speaker, output_mp3=output_mp3))
