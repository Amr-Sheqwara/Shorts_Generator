"""Gemini API script generator for kid-friendly Roblox-style comedy Shorts."""

import argparse
import json
import os
from pathlib import Path
from typing import Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

DEFAULT_MODEL = "gemini-2.5-flash"


class DialogueLine(BaseModel):
    speaker: Literal["NOOB", "PROF"]
    emotion: Literal[
        "worried",
        "excited",
        "shocked",
        "sneezing",
        "laughing",
        "nervous",
        "proud",
        "calm",
        "confused",
        "annoyed",
        "facepalm",
    ]
    text: str = Field(description="Short, punchy subtitle-friendly dialogue line.")
    pause_after: float = Field(default=0.15, ge=0.05, le=0.5)
    sfx: Literal["pop.wav", "teleport_whoosh.wav"] | None = None
    zoom: Literal["slow_in", "snap"]


class EpisodeScript(BaseModel):
    episode_id: str = Field(description="Snake-case filename-safe ID like ep02_gravity_flips")
    title: str
    lines: list[DialogueLine] = Field(min_length=6, max_length=10)


class EpisodeBatch(BaseModel):
    episodes: list[EpisodeScript]


SYSTEM_INSTRUCTION = """You write 15-30 second vertical YouTube Shorts comedy scripts for two blocky 3D Roblox-style friends:
- NOOB: Upbeat, youthful, chaotic, gets into absurd situations. Allowed emotions: worried, excited, shocked, sneezing, laughing, nervous, proud.
- PROF: Calm, slightly dramatic, deadpan voice of reason. Allowed emotions: calm, confused, annoyed, shocked, facepalm, proud.

Rules:
1. Completely kid-safe, wholesome, bright, and funny. No violence, scary themes, or profanity.
2. Line 1 MUST be a scroll-stopping "In This World..." hook in the first 1.5 seconds.
3. Keep total duration 15-30 seconds (6-9 short, punchy lines, under 14 words each).
4. Escalate absurdity rapidly across the episode.
5. End on a sharp, loopable punchline.
6. Use "snap" for high-energy/shock moments and "slow_in" for calm/confused reactions.
7. Optionally attach "pop.wav" or "teleport_whoosh.wav" to comedic beats.
"""


def generate_episodes(
    count: int = 1,
    topic: str | None = None,
    output_dir: Path = Path("episodes"),
    model: str = DEFAULT_MODEL,
) -> list[Path]:
    """Generate 1 or N kid-friendly episode JSON scripts using Gemini API."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable is not set. "
            "Set it before running script_gen.py."
        )

    client = genai.Client(api_key=api_key)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    topic_clause = (
        f"Focus on this premise: {topic}."
        if topic
        else "Pick absurd, kid-friendly 'In This World...' premises (e.g., gravity flips when you blink, floors turn into trampolines, pets talk back)."
    )
    prompt = (
        f"Generate {count} distinct kid-friendly Roblox-style Shorts comedy episode(s). "
        f"{topic_clause} "
        "Ensure each episode_id is unique and snake_case (e.g., ep02_gravity_blinks)."
    )

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=EpisodeBatch,
            temperature=0.9,
        ),
    )

    batch = EpisodeBatch.model_validate_json(response.text)
    written_paths: list[Path] = []
    for ep in batch.episodes:
        out_path = output_dir / f"{ep.episode_id}.json"
        out_path.write_text(json.dumps(ep.model_dump(), indent=2) + "\n", encoding="utf-8")
        written_paths.append(out_path)

    return written_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate kid-friendly Roblox-style Shorts scripts.")
    parser.add_argument("--count", type=int, default=1, help="Number of episodes to generate.")
    parser.add_argument("--topic", type=str, default=None, help="Optional premise or topic.")
    parser.add_argument("--out-dir", type=Path, default=Path("episodes"), help="Output directory.")
    args = parser.parse_args()

    paths = generate_episodes(count=args.count, topic=args.topic, output_dir=args.out_dir)
    for p in paths:
        print(f"[script_gen] Generated {p}")


if __name__ == "__main__":
    main()
