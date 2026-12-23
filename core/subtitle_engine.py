"""ASS subtitle generator for 1080x1920 kid-friendly Roblox story Shorts."""

from pathlib import Path
from typing import Any

ASS_HEADER = """[Script Info]
Title: AI Shorts Studio Subtitles
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: NOOB,Arial Black,86,&H0000FFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,7,3,2,40,40,520,1
Style: PROF,Arial Black,86,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,7,3,2,40,40,520,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _format_ass_time(ms: int) -> str:
    """Format milliseconds as ASS timestamp H:MM:SS.cc."""
    ms = max(0, int(ms))
    total_cs = ms // 10
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _fallback_word_timings(text: str, audio_dur_ms: int) -> list[dict[str, Any]]:
    """Evenly distribute words across audio_dur_ms when WordBoundary events are unavailable."""
    words = text.strip().split()
    if not words:
        return []
    step = max(1, audio_dur_ms // len(words))
    timings: list[dict[str, Any]] = []
    for idx, word in enumerate(words):
        start_ms = idx * step
        end_ms = audio_dur_ms if idx == len(words) - 1 else (idx + 1) * step
        timings.append({"word": word, "start_ms": start_ms, "end_ms": max(start_ms + 1, end_ms)})
    return timings


def _chunk_words(words: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group word timing entries into punchy 1-2 word bursts."""
    chunks: list[list[dict[str, Any]]] = []
    i = 0
    n = len(words)
    while i < n:
        size = 2 if (n - i) >= 2 else 1
        chunks.append(words[i : i + size])
        i += size
    return chunks


def _escape_ass_text(text: str) -> str:
    """Escape ASS override braces."""
    return text.replace("{", r"\{").replace("}", r"\}")


def build_ass_subtitles(
    timeline_entries: list[dict[str, Any]],
    output_ass_path: Path,
) -> Path:
    """Build an .ass subtitle file from per-line timeline entries.

    Each entry in timeline_entries must contain:
        - speaker: "NOOB" or "PROF"
        - text: original dialogue string
        - start_offset_ms: segment start offset in milliseconds
        - audio_dur_ms: spoken audio duration in milliseconds
        - word_timings: list of {"word", "start_ms", "end_ms"} relative to segment start

    Returns:
        Path to the written .ass file.
    """
    output_ass_path = Path(output_ass_path)
    output_ass_path.parent.mkdir(parents=True, exist_ok=True)

    dialogue_lines: list[str] = []

    for entry in timeline_entries:
        speaker = str(entry["speaker"]).upper()
        style = speaker if speaker in {"NOOB", "PROF"} else "PROF"
        offset_ms = int(entry["start_offset_ms"])
        audio_dur_ms = int(entry["audio_dur_ms"])
        word_timings = entry.get("word_timings") or _fallback_word_timings(
            entry["text"], audio_dur_ms
        )

        for chunk in _chunk_words(word_timings):
            chunk_start = offset_ms + int(chunk[0]["start_ms"])
            chunk_end = offset_ms + int(chunk[-1]["end_ms"])
            if chunk_end <= chunk_start:
                chunk_end = chunk_start + 100
            chunk_text = " ".join(str(w["word"]).strip() for w in chunk).upper()
            chunk_text = _escape_ass_text(chunk_text)
            dialogue_lines.append(
                f"Dialogue: 0,{_format_ass_time(chunk_start)},{_format_ass_time(chunk_end)},"
                f"{style},,0,0,0,,{chunk_text}"
            )

    content = ASS_HEADER + "\n".join(dialogue_lines) + "\n"
    output_ass_path.write_text(content, encoding="utf-8")
    return output_ass_path
