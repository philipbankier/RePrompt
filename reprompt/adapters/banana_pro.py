from __future__ import annotations

from typing import Dict, Any

from ..prompt_schema import RepromptV1, BananaProPrompt


def to_banana_pro(reprompt: RepromptV1) -> Dict[str, Any]:
    """Wrap RepromptV1 into a Banana Pro JSON-style prompt object."""
    prompt = BananaProPrompt(prompt=reprompt)
    return prompt.model_dump()


def banana_text_fallback(rep: RepromptV1) -> str:
    """Compact text prompt from the structured object for non-JSON-friendly models."""
    parts = []
    parts.append(rep.subject)

    if rep.characters:
        for c in rep.characters:
            frag = []
            if c.gender: frag.append(c.gender)
            if c.age: frag.append(c.age)
            if c.ethnicity: frag.append(c.ethnicity)
            if c.body: frag.append(c.body)
            if c.hair: frag.append(c.hair)
            if c.eyes: frag.append(c.eyes)
            if c.clothing: frag.append(c.clothing)
            if c.accessories: frag.append(c.accessories)
            if frag:
                parts.append(", ".join(frag))

    if rep.scene:
        scene_bits = []
        if rep.scene.environment: scene_bits.append(rep.scene.environment)
        if rep.scene.location: scene_bits.append(rep.scene.location)
        if rep.scene.time_of_day: scene_bits.append(rep.scene.time_of_day)
        if rep.scene.weather: scene_bits.append(rep.scene.weather)
        if scene_bits:
            parts.append("scene: " + ", ".join(scene_bits))

    if rep.composition:
        comp_bits = []
        if rep.composition.shot: comp_bits.append(rep.composition.shot)
        if rep.composition.framing: comp_bits.append(rep.composition.framing)
        if rep.composition.pose: comp_bits.append(rep.composition.pose)
        if rep.composition.expression: comp_bits.append(rep.composition.expression)
        if rep.composition.camera:
            cam = rep.composition.camera
            cam_bits = []
            if cam.lens_mm: cam_bits.append(f"{cam.lens_mm}mm")
            if cam.angle: cam_bits.append(cam.angle)
            if cam.distance: cam_bits.append(cam.distance)
            if cam.f_stop: cam_bits.append(f"f/{cam.f_stop}")
            if cam_bits:
                comp_bits.append("camera: " + ", ".join(cam_bits))
        if comp_bits:
            parts.append("composition: " + ", ".join(comp_bits))

    if rep.style:
        style_bits = []
        if rep.style.category: style_bits.append(rep.style.category)
        if rep.style.art_styles: style_bits += rep.style.art_styles
        if rep.style.influences: style_bits += [f"influence: {x}" for x in rep.style.influences]
        if rep.style.postprocess: style_bits += rep.style.postprocess
        if style_bits:
            parts.append("style: " + ", ".join(style_bits))

    if rep.lighting:
        light_bits = []
        if rep.lighting.style: light_bits.append(rep.lighting.style)
        if rep.lighting.source: light_bits.append(rep.lighting.source)
        if rep.lighting.temperature: light_bits.append(rep.lighting.temperature)
        if light_bits:
            parts.append("lighting: " + ", ".join(light_bits))

    if rep.colors:
        col_bits = []
        if rep.colors.dominant: col_bits.append("dominant " + rep.colors.dominant)
        if rep.colors.palette: col_bits += rep.colors.palette
        if rep.colors.contrast: col_bits.append(rep.colors.contrast)
        if col_bits:
            parts.append("colors: " + ", ".join(col_bits))

    if rep.text_overlay and rep.text_overlay.get("enabled"):
        txt = rep.text_overlay
        overlay = ["text overlay"]
        if txt.get("content"): overlay.append(txt["content"]) 
        if txt.get("font"): overlay.append(txt["font"]) 
        if txt.get("placement"): overlay.append(txt["placement"]) 
        parts.append(", ".join(overlay))

    if rep.negatives:
        parts.append("negative: " + ", ".join(rep.negatives))

    if rep.technical:
        tech_bits = []
        if rep.technical.aspect_ratio: tech_bits.append(f"AR {rep.technical.aspect_ratio}")
        if rep.technical.resolution: tech_bits.append(rep.technical.resolution)
        if rep.technical.sharpness: tech_bits.append(rep.technical.sharpness)
        if rep.technical.detail_level: tech_bits.append(rep.technical.detail_level)
        if tech_bits:
            parts.append("settings: " + ", ".join(tech_bits))

    if rep.output:
        out_bits = [f"n={rep.output.num_images}"]
        if rep.output.seed is not None: out_bits.append(f"seed {rep.output.seed}")
        if rep.output.guidance is not None: out_bits.append(f"guidance {rep.output.guidance}")
        if rep.output.steps is not None: out_bits.append(f"steps {rep.output.steps}")
        parts.append("output: " + ", ".join(out_bits))

    return "; ".join([p for p in parts if p])

