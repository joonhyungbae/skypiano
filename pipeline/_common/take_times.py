"""
Session times of 2024 takes whose motion timecode cannot be read as recorded.

Data/Metadata/{ds}/take_times.json: {raw_stem: {"start_sec", "end_sec", "why"}}, the
take's window on the session recording (motion row 0 = start_sec), measured with the
finger-key position and the key-press movement. Stage 01 s01 and Stage 03 s03 use it
in place of the TimeCode column.
"""
from __future__ import annotations

import json
from pathlib import Path


def take_times(dataset: str, raw_stem: str) -> tuple[float, float] | None:
    p = Path("Data/Metadata") / dataset / "take_times.json"
    if not p.exists():
        return None
    t = json.loads(p.read_text(encoding="utf-8")).get(raw_stem)
    return (float(t["start_sec"]), float(t["end_sec"])) if t else None
