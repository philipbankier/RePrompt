from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, Iterable


@dataclass
class CacheEntry:
    sha256: str
    target: str
    prompt_json: dict
    text_fallback: str


class JsonlCache:
    def __init__(self, path: str):
        self.path = path

    def find(self, sha256: str, target: str) -> Optional[CacheEntry]:
        if not os.path.exists(self.path):
            return None
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if obj.get("meta", {}).get("sha256") == sha256 and obj.get("target") == target:
                        pj = obj.get("prompt_json")
                        tf = obj.get("text_fallback", "")
                        return CacheEntry(sha256=sha256, target=target, prompt_json=pj, text_fallback=tf)
        except Exception:
            return None
        return None

    def append(self, obj: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

