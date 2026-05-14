"""Parse model plain-text into structured payloads for the API / UI."""

from __future__ import annotations

import re
from typing import Any


def parse_generation(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if not raw:
        return {"test_cases": [], "test_descriptions": [], "parse_note": "empty model output", "raw": raw}

    cases = _parse_test_cases(raw)
    descriptions = _parse_descriptions(raw)

    note = ""
    if not cases and not descriptions:
        note = "Could not find TEST_CASE_START/DESCRIPTION_START blocks; showing raw output."
    elif not cases:
        note = "Parsed descriptions only; test case blocks not found."
    elif not descriptions:
        note = "Parsed test cases only; description block not found."

    return {
        "test_cases": cases,
        "test_descriptions": descriptions,
        "parse_note": note,
        "raw": raw,
    }


def _parse_test_cases(raw: str) -> list[dict[str, Any]]:
    pattern = re.compile(
        r"TEST_CASE_START\s*(.*?)\s*TEST_CASE_END",
        re.DOTALL | re.IGNORECASE,
    )
    out: list[dict[str, Any]] = []
    for m in pattern.finditer(raw):
        block = m.group(1).strip()
        parsed = _fields_from_block(block)
        if parsed:
            out.append(parsed)
    if out:
        return out
    # Missing TEST_CASE_END (truncation / small models) — split on START markers
    segments = re.split(r"(?i)TEST_CASE_START", raw)
    if len(segments) <= 1:
        return []
    for seg in segments[1:]:
        block = seg.strip()
        end_m = re.search(r"(?i)TEST_CASE_END", block)
        desc_m = re.search(r"(?i)DESCRIPTION_START", block)
        if end_m:
            block = block[: end_m.start()].strip()
        elif desc_m:
            block = block[: desc_m.start()].strip()
        parsed = _fields_from_block(block)
        if parsed:
            out.append(parsed)
    return out


def _fields_from_block(block: str) -> dict[str, Any]:
    lines = [ln.rstrip() for ln in block.splitlines()]
    data: dict[str, Any] = {}
    steps_buf: list[str] = []
    mode = None
    for ln in lines:
        low = ln.lower()
        if low.startswith("id:"):
            data["id"] = ln.split(":", 1)[1].strip()
            mode = None
        elif low.startswith("title:"):
            data["title"] = ln.split(":", 1)[1].strip()
            mode = None
        elif low.startswith("preconditions:"):
            data["preconditions"] = ln.split(":", 1)[1].strip()
            mode = None
        elif low.startswith("expected:"):
            data["expected"] = ln.split(":", 1)[1].strip()
            mode = None
        elif low.startswith("steps:"):
            mode = "steps"
        elif mode == "steps" and ln.strip().startswith("-"):
            steps_buf.append(ln.strip()[1:].strip())
        elif mode == "steps" and ln.strip():
            steps_buf.append(ln.strip())
        elif ln.strip():
            mode = None
    if steps_buf:
        data["steps"] = steps_buf
    return data if ("title" in data or "steps" in data or "expected" in data) else {}


def _parse_descriptions(raw: str) -> list[dict[str, str]]:
    pattern = re.compile(
        r"DESCRIPTION_START\s*(.*?)\s*DESCRIPTION_END",
        re.DOTALL | re.IGNORECASE,
    )
    out: list[dict[str, str]] = []
    for m in pattern.finditer(raw):
        block = m.group(1).strip()
        t = _description_fields(block)
        if t:
            out.append(t)
    if out:
        return out
    if re.search(r"(?i)DESCRIPTION_START", raw):
        seg = re.split(r"(?i)DESCRIPTION_START", raw, maxsplit=1)[1]
        block = seg.strip()
        end_m = re.search(r"(?i)DESCRIPTION_END", block)
        if end_m:
            block = block[: end_m.start()].strip()
        t = _description_fields(block)
        if t:
            out.append(t)
    return out


def _description_fields(block: str) -> dict[str, str]:
    title = ""
    summary = ""
    for ln in block.splitlines():
        low = ln.lower()
        if low.startswith("title:"):
            title = ln.split(":", 1)[1].strip()
        elif low.startswith("summary:"):
            summary = ln.split(":", 1)[1].strip()
    if title or summary:
        return {"title": title, "summary": summary}
    return {}
