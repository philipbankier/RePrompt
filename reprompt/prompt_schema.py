from __future__ import annotations

from typing import List, Optional, Literal, Dict, Any
from pydantic import BaseModel, Field


class Camera(BaseModel):
    lens_mm: Optional[int] = Field(None, description="Approx focal length in mm")
    angle: Optional[str] = None  # low / high / eye-level / dutch / overhead
    distance: Optional[str] = None  # close-up / medium / full body
    f_stop: Optional[float] = None
    shutter_s: Optional[float] = None
    iso: Optional[int] = None


class Composition(BaseModel):
    shot: Optional[str] = None  # close-up / medium / full
    framing: Optional[str] = None  # centered / thirds / symmetrical
    pose: Optional[str] = None
    expression: Optional[str] = None
    camera: Optional[Camera] = None


class Scene(BaseModel):
    environment: Optional[str] = None
    location: Optional[str] = None
    time_of_day: Optional[str] = None
    weather: Optional[str] = None


class Lighting(BaseModel):
    style: Optional[str] = None  # soft / hard / rim / volumetric
    source: Optional[str] = None  # key from left/right/back
    temperature: Optional[str] = None  # warm / cool / neutral


class Colors(BaseModel):
    palette: Optional[List[str]] = None
    dominant: Optional[str] = None
    contrast: Optional[str] = None


class Character(BaseModel):
    role: Optional[str] = None
    gender: Optional[str] = None
    age: Optional[str] = None
    ethnicity: Optional[str] = None
    body: Optional[str] = None
    hair: Optional[str] = None
    eyes: Optional[str] = None
    clothing: Optional[str] = None
    accessories: Optional[str] = None


class Style(BaseModel):
    category: Optional[Literal["photorealistic", "illustration", "anime", "3d-render", "mixed"]] = None
    art_styles: Optional[List[str]] = None
    influences: Optional[List[str]] = None
    postprocess: Optional[List[str]] = None  # color grading, film grain, etc.


class Technical(BaseModel):
    aspect_ratio: Optional[str] = None  # e.g., 1:1, 3:4, 16:9, 9:16
    resolution: Optional[Literal["1K", "2K", "4K"]] = None
    sharpness: Optional[str] = None
    detail_level: Optional[str] = None


class Output(BaseModel):
    num_images: int = 1
    seed: Optional[int] = None
    guidance: Optional[float] = Field(None, description="Guidance/Cfg-like strength")
    steps: Optional[int] = None


class RepromptV1(BaseModel):
    version: Literal["reprompt.v1"] = "reprompt.v1"
    subject: str
    scene: Optional[Scene] = None
    composition: Optional[Composition] = None
    style: Optional[Style] = None
    lighting: Optional[Lighting] = None
    colors: Optional[Colors] = None
    characters: Optional[List[Character]] = None
    text_overlay: Optional[Dict[str, Any]] = None  # {enabled, content, font, placement}
    negatives: Optional[List[str]] = None
    technical: Optional[Technical] = None
    output: Optional[Output] = None


class BananaProPrompt(BaseModel):
    task: Literal["image_generation"] = "image_generation"
    preset: Literal["banana-pro"] = "banana-pro"
    version: Literal["1"] = "1"
    prompt: RepromptV1

