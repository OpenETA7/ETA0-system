"""OpenAI-compatible HTTP clients for System-1 (`ETA0-27B-1204`) and System-2 VLMs."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


def _post_chat_completions(
    *,
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_s: float = 240.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


class LowerETA0Client:
    """System-1 client for `ETA0-27B-1204` enforcing `reasoning_effort='low'` and APC hygiene."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        reasoning_effort: str = "low",
        temperature: float = 0.6,
        max_tokens: int = 10240,
        timeout_s: float = 240.0,
        api_style: str = "vllm",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = (
            api_key
            or os.environ.get("LOWER_API_KEY", "")
            or os.environ.get("INF_API_KEY", "")
            or os.environ.get("OPENAI_API_KEY", "")
        )
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.api_style = api_style

    def __call__(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        clean_messages = [
            {k: v for k, v in m.items() if k != "reasoning_content"}
            if m.get("role") == "assistant"
            else m
            for m in messages
        ]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": clean_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.api_style == "vllm":
            # Mandatory for ETA0-preview-27B-1204: omitting triggers xhigh (200-412s loop).
            payload["chat_template_kwargs"] = {"reasoning_effort": self.reasoning_effort}
        return _post_chat_completions(
            base_url=self.base_url,
            api_key=self.api_key,
            payload=payload,
            timeout_s=self.timeout_s,
        )


class UpperVLMClient:
    """System-2 OpenAI-compatible client for frontier VLMs (Qwen/Kimi/DeepSeek/Flash/GPT)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        timeout_s: float = 120.0,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = (
            api_key or os.environ.get("UPPER_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
        )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.extra_body = dict(extra_body or {})

    def __call__(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **self.extra_body,
        }
        return _post_chat_completions(
            base_url=self.base_url,
            api_key=self.api_key,
            payload=payload,
            timeout_s=self.timeout_s,
        )
