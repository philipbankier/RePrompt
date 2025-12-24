from __future__ import annotations

import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import typer
from tqdm import tqdm

from .image_utils import resize_and_encode_base64, smart_bucket, sha256_file, VALID_EXTS
from .vlm_client import LMStudioClient
from .prompting import build_system_prompt, build_user_prompt_for_reprompt_v1
from .json_utils import gentle_repair
from .prompt_schema import RepromptV1
from .adapters import to_banana_pro, banana_text_fallback
from .cache import JsonlCache


app = typer.Typer(add_completion=False, help="Local image-to-prompt CLI using LM Studio + Qwen VL.")


def collect_images(paths: List[Path], recursive: bool) -> List[Path]:
    out: List[Path] = []
    for p in paths:
        if p.is_dir():
            if recursive:
                for root, _, files in os.walk(p):
                    for f in files:
                        fp = Path(root) / f
                        if fp.suffix.lower() in VALID_EXTS:
                            out.append(fp)
            else:
                for f in p.iterdir():
                    if f.is_file() and f.suffix.lower() in VALID_EXTS:
                        out.append(f)
        elif p.is_file() and p.suffix.lower() in VALID_EXTS:
            out.append(p)
    # stable but randomized order
    random.shuffle(out)
    return out


@app.command(context_settings={"allow_extra_args": False, "ignore_unknown_options": False})
def main(
    paths: List[Path] = typer.Argument(..., help="Image files or folders"),
    target: str = typer.Option("banana-pro", "--target", help="Target generator adapter"),
    lm_url: str = typer.Option("http://127.0.0.1:1234/v1/chat/completions", "--lm-url", help="LM Studio OpenAI-style endpoint"),
    vlm_model: str = typer.Option("qwen/qwen3-vl-8b-instruct", "--vlm-model", help="Vision model ID loaded in LM Studio"),
    out: Path = typer.Option(Path("prompts.jsonl"), "--out", help="Write JSONL results here"),
    cache_path: Optional[Path] = typer.Option(Path("reprompt_cache.jsonl"), "--cache", help="Path to cache JSONL; set empty to disable"),
    max_side: int = typer.Option(1024, "--max-side", help="Resize longest side before VLM analysis"),
    recursive: bool = typer.Option(False, "--recursive", help="Recurse into folders"),
    temperature: float = typer.Option(0.1, "--temperature", help="VLM temperature"),
):
    """Analyze images with a local VLM and emit JSON prompts to recreate them."""
    images = collect_images(paths, recursive)
    if not images:
        typer.echo("No images found.")
        raise typer.Exit(code=1)

    client = LMStudioClient(base_url=lm_url, model=vlm_model, timeout=90, temperature=temperature)
    cache = JsonlCache(str(cache_path)) if cache_path else None

    system = build_system_prompt()
    user = build_user_prompt_for_reprompt_v1(target_model_label="Gemini Nano Banana Pro")

    with open(out, "a", encoding="utf-8") as outf:
        for img_path in tqdm(images, desc="reprompt", unit="img"):
            img_path = img_path.resolve()
            sha = sha256_file(str(img_path))

            # Check cache
            if cache:
                hit = cache.find(sha, target)
                if hit:
                    obj = {
                        "ts": datetime.utcnow().isoformat(),
                        "image": str(img_path),
                        "target": target,
                        "prompt_json": hit.prompt_json,
                        "text_fallback": hit.text_fallback,
                        "meta": {"sha256": sha},
                        "vlm": {"model": vlm_model, "url": lm_url},
                        "cached": True,
                    }
                    outf.write(json.dumps(obj, ensure_ascii=False) + "\n")
                    continue

            enc = resize_and_encode_base64(str(img_path), max_side=max_side)
            bw, bh, bucket_label = smart_bucket(enc.width, enc.height)

            raw = client.describe_image(enc.b64, system, user, max_tokens=1200)
            parsed = gentle_repair(raw)
            if not isinstance(parsed, dict):
                # Fall back to empty object with subject-only text
                parsed = {"version": "reprompt.v1", "subject": "image"}

            # Ensure minimal fields
            if "version" not in parsed:
                parsed["version"] = "reprompt.v1"

            # Fill in technical defaults
            tech = parsed.setdefault("technical", {})
            if "aspect_ratio" not in tech:
                # derive coarse AR label
                ar = "1:1"
                if bucket_label == "landscape":
                    ar = "4:3"
                elif bucket_label == "portrait":
                    ar = "3:4"
                tech["aspect_ratio"] = ar
            tech.setdefault("resolution", "2K")

            # Output defaults
            outblk = parsed.setdefault("output", {"num_images": 1})
            outblk.setdefault("num_images", 1)

            # Validate against our model (best-effort)
            try:
                rep = RepromptV1.model_validate(parsed)
            except Exception:
                # If validation fails, keep a coarse shim
                rep = RepromptV1(subject=str(parsed.get("subject", "image")))

            if target.lower() == "banana-pro":
                prompt_json = to_banana_pro(rep)
                text_fb = banana_text_fallback(rep)
            else:
                prompt_json = {"task": "image_generation", "preset": target, "version": "1", "prompt": rep.model_dump()}
                text_fb = banana_text_fallback(rep)

            record = {
                "ts": datetime.utcnow().isoformat(),
                "image": str(img_path),
                "target": target,
                "prompt_json": prompt_json,
                "text_fallback": text_fb,
                "meta": {
                    "width": enc.width,
                    "height": enc.height,
                    "bucket": bucket_label,
                    "bucket_size": f"{bw}x{bh}",
                    "sha256": sha,
                },
                "vlm": {"model": vlm_model, "url": lm_url},
                "cached": False,
            }

            outf.write(json.dumps(record, ensure_ascii=False) + "\n")
            if cache:
                cache.append(record)


if __name__ == "__main__":
    app()

