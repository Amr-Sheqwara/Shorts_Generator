"""CLI orchestrator for rendering ai-shorts-studio episodes."""

import argparse
import json
import sys
from pathlib import Path

from mutagen.mp3 import MP3

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.renderer import concat_and_burn_subs, render_segment
from core.subtitle_engine import build_ass_subtitles
from core.tts_engine import run_tts

ASSETS_SCENES_DIR = ROOT_DIR / "assets" / "scenes"
ASSETS_SFX_DIR = ROOT_DIR / "assets" / "sfx"
ASSETS_BGM_DIR = ROOT_DIR / "assets" / "bgm"
BUILD_ROOT = ROOT_DIR / "build"
OUTPUT_DIR = ROOT_DIR / "output"
EPISODES_DIR = ROOT_DIR / "episodes"


def _resolve_scene_image(line: dict) -> Path:
    """Resolve image_override or scene expression PNG with speaker fallback."""
    override = line.get("image_override")
    if override:
        override_path = Path(override)
        if not override_path.is_absolute():
            override_path = ROOT_DIR / override_path
        if override_path.exists():
            return override_path

    speaker = str(line["speaker"]).lower()
    emotion = str(line.get("emotion", "calm")).lower()
    candidate = ASSETS_SCENES_DIR / f"{speaker}_{emotion}.png"
    if candidate.exists():
        return candidate

    fallback_name = "noob_worried.png" if speaker == "noob" else "prof_calm.png"
    fallback = ASSETS_SCENES_DIR / fallback_name
    if not fallback.exists():
        raise FileNotFoundError(
            f"Missing scene asset '{candidate}' and fallback '{fallback}'."
        )
    return fallback


def _resolve_sfx(sfx_name: str | None) -> Path | None:
    if not sfx_name:
        return None
    sfx_path = ASSETS_SFX_DIR / sfx_name
    return sfx_path if sfx_path.exists() else None


def _resolve_default_bgm() -> Path | None:
    """Return the first audio file in assets/bgm/ if present."""
    if not ASSETS_BGM_DIR.exists():
        return None
    for ext in ("*.mp3", "*.wav", "*.ogg", "*.m4a"):
        matches = sorted(ASSETS_BGM_DIR.glob(ext))
        if matches:
            return matches[0]
    return None


def render_episode(
    episode_path: Path,
    tts_backend: str = "edge",
    bgm_path: Path | None = None,
    gen_images: bool = False,
) -> Path:
    """Run optional image gen, TTS, subtitles, segment rendering, and final assembly."""
    episode_path = Path(episode_path)
    if not episode_path.is_absolute():
        episode_path = (ROOT_DIR / episode_path).resolve()

    if gen_images:
        from core.image_gen import populate_episode_images

        print(f"[pipeline] Generating Cloudflare FLUX scenes for {episode_path.name}...")
        populate_episode_images(episode_path)

    data = json.loads(episode_path.read_text(encoding="utf-8"))
    episode_id = data["episode_id"]
    lines = data["lines"]

    ep_build_dir = BUILD_ROOT / episode_id
    ep_build_dir.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    resolved_bgm = bgm_path if bgm_path is not None else _resolve_default_bgm()
    print(f"[pipeline] Starting episode '{episode_id}' ({len(lines)} lines, tts={tts_backend})...")

    timeline_entries: list[dict] = []
    segment_paths: list[Path] = []
    current_offset_ms = 0

    for idx, line in enumerate(lines):
        speaker = str(line["speaker"]).upper()
        text = str(line["text"])
        pause_after = float(line.get("pause_after", 0.15))
        zoom_mode = str(line.get("zoom", "slow_in"))

        mp3_path = ep_build_dir / f"line_{idx:03d}.mp3"
        seg_path = ep_build_dir / f"seg_{idx:03d}.mp4"

        print(f"[pipeline] [{idx + 1}/{len(lines)}] TTS ({speaker}): {text}")
        word_timings = run_tts(
            text=text,
            speaker=speaker,
            output_mp3=mp3_path,
            backend=tts_backend,
        )

        audio_dur_sec = float(MP3(str(mp3_path)).info.length)
        audio_dur_ms = int(round(audio_dur_sec * 1000))
        target_dur_sec = audio_dur_sec + pause_after
        target_dur_ms = int(round(target_dur_sec * 1000))

        timeline_entries.append(
            {
                "speaker": speaker,
                "text": text,
                "start_offset_ms": current_offset_ms,
                "audio_dur_ms": audio_dur_ms,
                "word_timings": word_timings,
            }
        )
        current_offset_ms += target_dur_ms

        image_path = _resolve_scene_image(line)
        sfx_path = _resolve_sfx(line.get("sfx"))

        print(
            f"[pipeline] [{idx + 1}/{len(lines)}] Rendering {seg_path.name} "
            f"(dur={target_dur_sec:.2f}s, zoom={zoom_mode}, img={image_path.name})"
        )
        render_segment(
            image_path=image_path,
            audio_path=mp3_path,
            target_duration=target_dur_sec,
            zoom_mode=zoom_mode,
            output_path=seg_path,
            sfx_path=sfx_path,
        )
        segment_paths.append(seg_path)

    ass_path = ep_build_dir / f"{episode_id}.ass"
    print(f"[pipeline] Building subtitles: {ass_path}")
    build_ass_subtitles(timeline_entries=timeline_entries, output_ass_path=ass_path)

    final_mp4 = OUTPUT_DIR / f"{episode_id}.mp4"
    print(
        f"[pipeline] Concatenating and burning subtitles -> {final_mp4}"
        + (f" (bgm={resolved_bgm.name})" if resolved_bgm else "")
    )
    concat_and_burn_subs(
        segment_paths=segment_paths,
        ass_path=ass_path,
        output_path=final_mp4,
        build_dir=ep_build_dir,
        bgm_path=resolved_bgm,
    )

    print(f"[pipeline] Done! Output saved to: {final_mp4}")
    return final_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Render AI Shorts episodes.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("episode", nargs="?", type=Path, help="Path to a single episode JSON.")
    group.add_argument("--all", action="store_true", help="Render all episodes in episodes/.")
    parser.add_argument(
        "--tts",
        choices=["edge", "kokoro"],
        default="edge",
        help="TTS backend: 'edge' (default, cloud) or 'kokoro' (offline local).",
    )
    parser.add_argument(
        "--bgm",
        type=Path,
        default=None,
        help="Optional background music audio path (defaults to first file in assets/bgm/).",
    )
    parser.add_argument(
        "--gen-images",
        action="store_true",
        help="Auto-generate 9:16 scene images via Cloudflare FLUX.1-schnell before rendering.",
    )
    args = parser.parse_args()

    if args.all:
        episode_files = sorted(EPISODES_DIR.glob("*.json"))
        if not episode_files:
            print(f"[pipeline] No JSON files found in {EPISODES_DIR}")
            sys.exit(1)
        for ep_file in episode_files:
            render_episode(
                ep_file,
                tts_backend=args.tts,
                bgm_path=args.bgm,
                gen_images=args.gen_images,
            )
    else:
        render_episode(
            args.episode,
            tts_backend=args.tts,
            bgm_path=args.bgm,
            gen_images=args.gen_images,
        )


if __name__ == "__main__":
    main()
