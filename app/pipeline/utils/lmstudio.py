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
LMSTUDIO_REASONING_LEVELS = ("low", "medium", "xhigh")
DEFAULT_LMSTUDIO_REASONING = "medium"
DEFAULT_TIMEOUT_SECONDS = 600


def normalize_llm_provider(value: object) -> str:
    provider = str(value or LLM_PROVIDER_GEMINI).strip().lower()
    if provider not in {LLM_PROVIDER_GEMINI, LLM_PROVIDER_LMSTUDIO}:
        raise ValueError("llm_provider must be 'gemini' or 'lmstudio'.")
    return provider


def normalize_lmstudio_reasoning(value: object) -> str:
    """Qwen thinking level sent as LM Studio's reasoning field."""
    level = str(value or DEFAULT_LMSTUDIO_REASONING).strip().lower()
    if level not in LMSTUDIO_REASONING_LEVELS:
        raise ValueError(
            "lmstudio_reasoning must be one of: " + ", ".join(LMSTUDIO_REASONING_LEVELS) + "."
        )
    return level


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


class ThinkingTruncated(RuntimeError):
    """The model spent the output budget on reasoning and never wrote a message."""


def _post_chat(
    *,
    base_url: str,
    model: str,
    system_prompt: str,
    user_input: str | list[dict[str, Any]],
    temperature: float,
    max_output_tokens: int | None,
    reasoning: str | None,
    timeout_seconds: int,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/api/v1/chat"
    body: dict[str, Any] = {
        "model": model,
        "system_prompt": system_prompt,
        "input": user_input,
        "temperature": temperature,
        "store": False,
    }
    # Qwen's thinking trace counts against max_output_tokens. Leaving it on
    # makes hard labels end with an empty message once that budget is spent.
    if reasoning:
        body["reasoning"] = reasoning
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
    return payload


def _message_text(payload: dict[str, Any]) -> str:
    output = payload.get("output")
    if not isinstance(output, list):
        raw = json.dumps(payload, ensure_ascii=False)
        raise RuntimeError(f"LM Studio response missing output array: {raw[:500]}")

    parts: list[str] = []
    reasoning_parts: list[str] = []
    for item in output:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        if item.get("type") == "message":
            parts.append(content)
        elif item.get("type") == "reasoning":
            reasoning_parts.append(content)

    text = "\n".join(parts).strip()
    if text:
        return text
    if reasoning_parts:
        stats = payload.get("stats") if isinstance(payload.get("stats"), dict) else {}
        tail = reasoning_parts[-1].strip().replace("\n", " ")
        if len(tail) > 180:
            tail = tail[:180] + "..."
        raise ThinkingTruncated(
            "LM Studio finished during its thinking trace and returned no transcription "
            f"(reasoning_output_tokens={stats.get('reasoning_output_tokens')}, "
            f"total_output_tokens={stats.get('total_output_tokens')}). "
            f"Last reasoning text: {tail}"
        )
    raise RuntimeError("LM Studio response had no message text.")


def chat(
    *,
    base_url: str,
    model: str,
    system_prompt: str,
    user_input: str | list[dict[str, Any]],
    temperature: float,
    reasoning: str,
    max_output_tokens: int | None = None,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    """Send one chat request and return the message text.

    reasoning is the Qwen thinking level (low, medium, or xhigh). If the reply
    is only a cut-off thinking trace, one more request is sent with no output-token cap.
    """
    request_kwargs = {
        "base_url": base_url,
        "model": model,
        "system_prompt": system_prompt,
        "user_input": user_input,
        "temperature": temperature,
        "reasoning": normalize_lmstudio_reasoning(reasoning),
        "timeout_seconds": timeout_seconds,
    }
    payload = _post_chat(**request_kwargs, max_output_tokens=max_output_tokens)
    try:
        return _message_text(payload)
    except ThinkingTruncated:
        if max_output_tokens is None:
            raise
    payload = _post_chat(**request_kwargs, max_output_tokens=None)
    return _message_text(payload)
