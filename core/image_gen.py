"""Free-tier Cloudflare Workers AI FLUX.1-schnell scene image generator."""

import argparse
import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

CF_MODEL = "@cf/black-forest-labs/flux-1-schnell"


def generate_scene_image(
    prompt: str,
    output_path: Path,
    width: int = 576,
    height: int = 1024,
    num_steps: int = 4,
) -> Path:
    """Generate a 9:16 scene image using Cloudflare Workers AI FLUX.1-schnell.

    Requires CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN environment variables.
    """
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    api_token = os.environ.get("CLOUDFLARE_API_TOKEN")
    if not account_id or not api_token:
        raise EnvironmentError(
            "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be set to generate images."
        )

    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{CF_MODEL}"
    payload = json.dumps(
        {
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_steps": num_steps,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Cloudflare AI HTTP {exc.code}: {detail}") from exc

    if not body.get("success") or "image" not in body.get("result", {}):
        raise RuntimeError(f"Cloudflare AI generation failed: {body}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(base64.b64decode(body["result"]["image"]))
    return output_path


def build_roblox_prompt(speaker: str, emotion: str, text: str, title: str = "") -> str:
    """Build a kid-friendly blocky 3D Roblox-style prompt from a dialogue line."""
    char_desc = (
        "bright yellow blocky 3D Roblox-style noob character with blue shirt and green pants"
        if speaker.upper() == "NOOB"
        else "calm blocky 3D Roblox-style professor character with red shirt and glasses"
    )
    return (
        f"Bright colorful blocky 3D Roblox-style game screenshot, vertical 9:16 framing, "
        f"{char_desc}, {emotion} expression, scene context: {title} - {text}. "
        f"Vibrant lighting, clean 3D render, kid-friendly, no text, no watermarks."
    )


def populate_episode_images(episode_path: Path, out_dir: Path | None = None) -> list[Path]:
    """Generate per-line scene PNGs for an episode JSON and return their paths."""
    episode_path = Path(episode_path)
    data = json.loads(episode_path.read_text(encoding="utf-8"))
    episode_id = data["episode_id"]
    title = data.get("title", "")

    dest_dir = out_dir or (episode_path.parent.parent / "build" / episode_id / "scenes")
    dest_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []
    for idx, line in enumerate(data["lines"]):
        img_path = dest_dir / f"scene_{idx:03d}.png"
        if not img_path.exists():
            prompt = build_roblox_prompt(
                speaker=line["speaker"],
                emotion=line.get("emotion", "calm"),
                text=line["text"],
                title=title,
            )
            print(f"[image_gen] [{idx + 1}/{len(data['lines'])}] Generating {img_path.name}...")
            generate_scene_image(prompt=prompt, output_path=img_path)
        line["image_override"] = str(img_path)
        generated.append(img_path)

    episode_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 9:16 scenes via Cloudflare FLUX.1-schnell.")
    parser.add_argument("episode", type=Path, help="Path to episode JSON.")
    args = parser.parse_args()
    paths = populate_episode_images(args.episode)
    print(f"[image_gen] Generated {len(paths)} scene(s).")


if __name__ == "__main__":
    main()
