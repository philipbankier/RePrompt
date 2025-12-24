# RePrompt (CLI)

Local VLM-powered image-to-prompt tool that analyzes one or more images with a local Vision LLM (via LM Studio) and emits model-aware prompts to recreate the images using your target image generator. First adapter targets Google "Gemini Nano Banana Pro" with a JSON-style prompt (plus a text fallback).

## Highlights

- Works fully local with LM Studio (OpenAI-compatible API).
- Uses Qwen VL (7B/8B) by default; configurable.
- Outputs a structured JSON prompt tailored for Banana Pro and a compact text fallback for other models.
- Smart aspect ratio bucketing and minimal metadata extraction.
- Caches results (image hash → prompt) to avoid repeated VLM calls.

## Requirements

- Python 3.10+
- LM Studio running locally with a Vision model loaded (e.g., `qwen3-vl-8b-instruct`).

Install deps:

```bash
pip install -e .
# or
pip install -r requirements.txt
```

## Quick Start

```bash
# Analyze one or more images and write JSONL
reprompt ./image1.jpg ./image2.png \
  --target banana-pro \
  --out prompts.jsonl \
  --lm-url http://127.0.0.1:1234/v1/chat/completions \
  --vlm-model qwen/qwen3-vl-8b-instruct

# Recursively analyze a folder
reprompt ./folder --recursive --out prompts.jsonl
```

Each output line in `prompts.jsonl` contains:

```json
{
  "image": "path/to/image.jpg",
  "target": "banana-pro",
  "prompt_json": { /* JSON to paste into Banana Pro */ },
  "text_fallback": "...", 
  "meta": { "width": 1024, "height": 1024, "aspect": "square", "sha256": "..." },
  "vlm": { "model": "qwen/qwen3-vl-8b-instruct" }
}
```

Paste `prompt_json` directly into Banana Pro’s prompt box (it is robust to JSON-structured prompts). Use `text_fallback` for non-JSON-friendly models.

## Notes

- This repository contains no ComfyUI integration; the focus is core prompt extraction and formatting.
- The CLI never uploads images; only your local LM Studio instance is contacted.
- NSFW content: the CLI performs no content filtering by default and is intended for local use only.

## License

MIT

## Web App

Launch a small local web UI:

```bash
reprompt-web
# open http://127.0.0.1:8765
```

- Paste your LM Studio URL and model if different from defaults.
- Drop one or more images; get JSON prompt (Banana Pro) and a text fallback.

