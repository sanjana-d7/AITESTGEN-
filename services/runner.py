"""Dispatch to T5 or Qwen and structure output."""

from __future__ import annotations

from services import parse_output
from services import qwen_backend, t5_backend


def run(story: str, engine: str) -> dict:
    story = (story or "").strip()
    if not story:
        raise ValueError("user story is empty")

    eng = (engine or "t5").strip().lower()
    if eng == "t5":
        raw = t5_backend.generate(story)
    elif eng in {"qwen", "qwen2"}:
        raw = qwen_backend.generate(story)
        eng = "qwen"
    else:
        raise ValueError("engine must be 't5' or 'qwen'")

    parsed = parse_output.parse_generation(raw)
    parsed["engine"] = eng
    return parsed
