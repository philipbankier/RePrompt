from __future__ import annotations

from textwrap import dedent


def build_system_prompt() -> str:
    return (
        "You are a precise Vision assistant. Return ONLY strict JSON. "
        "No prose, no comments, no markdown."
    )


def build_user_prompt_for_reprompt_v1(target_model_label: str = "Gemini Nano Banana Pro") -> str:
    """Instruction that asks the VLM to produce a RepromptV1 JSON object.

    We embed the JSON schema verbally to improve adherence without requiring tool mode.
    """
    return dedent(
        f"""
        Analyze the attached image and emit a single JSON object following this shape. 
        The output will be pasted into {target_model_label}, which follows JSON-style prompts well.

        Rules:
        - Output a SINGLE JSON object only.
        - Use concise phrases; avoid long sentences.
        - If unsure, omit the field.
        - Prefer concrete visual facts over guesses.

        Required top-level keys and types (RepromptV1):
        {{
          "version": "reprompt.v1",
          "subject": str,
          "scene": {{"environment"?: str, "location"?: str, "time_of_day"?: str, "weather"?: str}},
          "composition": {{
            "shot"?: str, "framing"?: str, "pose"?: str, "expression"?: str,
            "camera"?: {{"lens_mm"?: int, "angle"?: str, "distance"?: str, "f_stop"?: float}}
          }},
          "style": {{"category"?: "photorealistic"|"illustration"|"anime"|"3d-render"|"mixed", "art_styles"?: [str], "influences"?: [str], "postprocess"?: [str]}},
          "lighting": {{"style"?: str, "source"?: str, "temperature"?: str}},
          "colors": {{"palette"?: [str], "dominant"?: str, "contrast"?: str}},
          "characters"?: [{{"role"?: str, "gender"?: str, "age"?: str, "ethnicity"?: str, "body"?: str, "hair"?: str, "eyes"?: str, "clothing"?: str, "accessories"?: str}}],
          "text_overlay"?: {{"enabled"?: bool, "content"?: str, "font"?: str, "placement"?: str}},
          "negatives"?: [str],
          "technical"?: {{"aspect_ratio"?: str, "resolution"?: "1K"|"2K"|"4K", "sharpness"?: str, "detail_level"?: str}},
          "output"?: {{"num_images": int, "seed"?: int, "guidance"?: number, "steps"?: int}}
        }}

        Guidance:
        - subject: the core concept in 1 short line.
        - characters: list only if there are people or creatures. Keep factual.
        - composition.camera.lens_mm: 24–85 for photos; omit if illustration.
        - technical.aspect_ratio: one of "1:1", "3:4", "4:3", "16:9", "9:16" (choose the closest).
        - technical.resolution: choose "2K" for most cases; "4K" if the image appears highly detailed.
        - negatives: include common artifacts to avoid (e.g., "blurry", "watermark").
        - output.num_images: 1.

        Return only the JSON object.
        """
    ).strip()

