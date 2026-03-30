"""Helpers for extracting JSON from varied LLM response payloads."""

from __future__ import annotations

import json


def coerce_text(payload: object) -> str:
    """Convert common LLM payload shapes into plain text."""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, list):
        parts: list[str] = []
        for item in payload:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            else:
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(part for part in parts if part).strip()
    text_attr = getattr(payload, "text", None)
    if isinstance(text_attr, str):
        return text_attr
    content_attr = getattr(payload, "content", None)
    if content_attr is not None and content_attr is not payload:
        return coerce_text(content_attr)
    return str(payload).strip()


def parse_llm_json(payload: object) -> dict:
    """Parse JSON from an LLM payload, allowing fenced code blocks and lists."""
    text = coerce_text(payload).strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)
