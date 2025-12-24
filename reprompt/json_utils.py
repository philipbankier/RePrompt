from __future__ import annotations

import json
import re
from typing import Any, Optional


def extract_first_json(text: str) -> Optional[str]:
    """Extract the first top-level JSON object from text by bracket matching."""
    start = None
    depth = 0
    for i, ch in enumerate(text):
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}':
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    return text[start : i + 1]
    return None


def try_load_json(s: str) -> Optional[Any]:
    try:
        return json.loads(s)
    except Exception:
        return None


def gentle_repair(text: str) -> Optional[Any]:
    """Try a few simple repairs for common JSON mistakes from LLMs.
    - remove trailing commas
    - replace single quotes with double quotes if it looks JSON-like
    """
    s = text.strip()
    obj = try_load_json(s)
    if obj is not None:
        return obj

    # remove JavaScript-style trailing commas before } or ]
    s2 = re.sub(r",\s*([}\]])", r"\1", s)
    obj = try_load_json(s2)
    if obj is not None:
        return obj

    # swap single quotes for double quotes if there are no embedded quotes
    if '"' not in s2 and s2.count("'") >= 2:
        s3 = s2.replace("'", '"')
        obj = try_load_json(s3)
        if obj is not None:
            return obj

    inner = extract_first_json(s)
    if inner:
        return try_load_json(inner)
    return None

