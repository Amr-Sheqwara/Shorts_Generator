"""FFmpeg-based segment renderer, SFX mixer, concatenator, and subtitle burner."""

import subprocess
from pathlib import Path


def _run_ffmpeg(cmd: list[str]) -> None:
    """Execute an FFmpeg command and raise a descriptive error on failure."""
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg command failed (exit {result.returncode}):\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDERR:\n{result.stderr}"
        )


def _escape_ass_path_for_windows(ass_path: Path) -> str:
    """Convert an .ass Path to a POSIX string with Windows drive colons escaped for FFmpeg."""
    return ass_path.resolve().as_posix().replace(":", r"\:")


def render_segment(
    image_path: Path,
    audio_path: Path,
    target_duration: float,
    zoom_mode: str,
    output_path: Path,
    sfx_path: Path | None = None,
) -> Path:
    """Render a single 1080x1920 30fps video segment with zoompan and optional SFX."""
    image_path = Path(image_path).resolve()
    audio_path = Path(audio_path).resolve()
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fps = 30
    total_frames = max(1, int(round(target_duration * fps)))

    if zoom_mode == "snap":
        zoom_expr = "if(lte(on,6),1.08-0.08*(on/6),1.0)"
    else:
        zoom_expr = f"1+0.08*(on/{total_frames})"

    video_filter = (
        "scale=2160:3840:force_original_aspect_ratio=increase,"
        "crop=2160:3840,"
        f"zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d={total_frames}:s=1080x1920:fps={fps}"
    )

    cmd: list[str] = [
        "ffmpeg",
        "-y",
        "-i",
        str(image_path),
        "-i",
        str(audio_path),
    ]

    has_sfx = sfx_path is not None and Path(sfx_path).exists()
    if has_sfx:
        sfx_resolved = Path(sfx_path).resolve()
        cmd.extend(["-i", str(sfx_resolved)])
        filter_complex = (
            f"[0:v]{video_filter}[vout];"
            "[1:a]aresample=44100[voice];"
            "[2:a]aresample=44100,volume=0.45[sfx];"
            "[voice][sfx]amix=inputs=2:duration=longest:normalize=0,apad[aout]"
        )
        cmd.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
            ]
        )
    else:
        cmd.extend(
            [
                "-vf",
                video_filter,
                "-af",
                "apad",
            ]
        )

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-r",
            str(fps),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-t",
            f"{target_duration:.3f}",
            str(output_path),
        ]
    )

    _run_ffmpeg(cmd)
    return output_path


def concat_and_burn_subs(
    segment_paths: list[Path],
    ass_path: Path,
    output_path: Path,
    build_dir: Path,
    bgm_path: Path | None = None,
    bgm_volume: float = 0.12,
) -> Path:
    """Concatenate rendered segments, optionally mix looping BGM, and burn .ass subtitles."""
    if not segment_paths:
        raise ValueError("No segment paths provided for concatenation.")

    build_dir = Path(build_dir).resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    concat_txt = build_dir / "concat.txt"
    concat_lines = [f"file '{Path(p).resolve().as_posix()}'" for p in segment_paths]
    concat_txt.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    raw_concat = build_dir / f"{output_path.stem}_raw.mp4"
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-c",
            "copy",
            str(raw_concat),
        ]
    )

    ass_escaped = _escape_ass_path_for_windows(Path(ass_path))
    has_bgm = bgm_path is not None and Path(bgm_path).exists()

    if has_bgm:
        bgm_resolved = Path(bgm_path).resolve()
        _run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_concat),
                "-stream_loop",
                "-1",
                "-i",
                str(bgm_resolved),
                "-filter_complex",
                (
                    f"[0:v]ass='{ass_escaped}'[vout];"
                    f"[1:a]aresample=44100,volume={bgm_volume:.3f}[bgm];"
                    "[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
                ),
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-crf",
                "20",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(output_path),
            ]
        )
    else:
        _run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_concat),
                "-vf",
                f"ass='{ass_escaped}'",
                "-c:v",
                "libx264",
                "-crf",
                "20",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                str(output_path),
            ]
        )

    return output_path

