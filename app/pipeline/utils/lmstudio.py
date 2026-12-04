"""LM Studio native chat client (POST /api/v1/chat).

The pipeline container cannot use localhost for a server on the host, so the
base URL is host.docker.internal. Chats are not stored: a transcription run
would otherwise fill LM Studio's chat history.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


LLM_PROVIDER_GEMINI = "gemini"
LLM_PROVIDER_LMSTUDIO = "lmstudio"
DEFAULT_TIMEOUT_SECONDS = 600


def normalize_llm_provider(value: object) -> str:
    provider = str(value or LLM_PROVIDER_GEMINI).strip().lower()
    if provider not in {LLM_PROVIDER_GEMINI, LLM_PROVIDER_LMSTUDIO}:
        raise ValueError("llm_provider must be 'gemini' or 'lmstudio'.")
    return provider


def image_data_url(path: Path) -> str:
    mime_by_suffix = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    mime = mime_by_suffix.get(path.suffix.lower(), "image/jpeg")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def image_input(text: str, data_url: str) -> list[dict[str, str]]:
    """Native API input: one text part plus one image part."""
    return [
        {"type": "text", "content": text},
        {"type": "image", "data_url": data_url},
    ]


def strip_json_fence(text: str) -> str:
    """Drop a markdown fence so downstream JSON parsers see the object."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def chat(
    *,
    base_url: str,
    model: str,
    system_prompt: str,
    user_input: str | list[dict[str, Any]],
    temperature: float,
    max_output_tokens: int | None = None,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    """Send one chat request and return the message text."""
    url = base_url.rstrip("/") + "/api/v1/chat"
    body: dict[str, Any] = {
        "model": model,
        "system_prompt": system_prompt,
        "input": user_input,
        "temperature": temperature,
        "store": False,
    }
    if max_output_tokens is not None:
        body["max_output_tokens"] = max_output_tokens

    headers = {"Content-Type": "application/json"}
    token = os.getenv("LM_API_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"LM Studio returned HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(
            f"Could not reach LM Studio at {url}. "
            "The pipeline runs in Docker, so the base URL must be the host "
            f"(http://host.docker.internal:1234), not localhost. ({exc.reason})"
        ) from exc

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"LM Studio returned non-JSON: {raw[:500]}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("LM Studio response was not a JSON object.")

    output = payload.get("output")
    if not isinstance(output, list):
        raise RuntimeError(f"LM Studio response missing output array: {raw[:500]}")

    parts: list[str] = []
    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if isinstance(content, str) and content.strip():
            parts.append(content)
    text = "\n".join(parts).strip()
    if not text:
        raise RuntimeError("LM Studio response had no message text.")
    return text
