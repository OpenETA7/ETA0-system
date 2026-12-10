"""Unit tests for the local OpenAI-compatible Codex CLI multimodal proxy."""

from __future__ import annotations

import base64
import json
import threading
import urllib.request
from pathlib import Path

import pytest

from scripts.codex_vlm_proxy import CodexVLMServer, extract_prompt_and_images

_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def test_extract_prompt_and_images_decodes_base64_data_urls(tmp_path: Path):
    b64 = base64.b64encode(_TINY_PNG).decode("ascii")
    messages = [
        {"role": "system", "content": "Emit one XML tool call."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Which black bowl should I pick up?"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ],
        },
    ]
    prompt, images = extract_prompt_and_images(messages, tmp_path)
    assert len(images) == 2
    assert images[0].suffix == ".png"
    assert images[1].suffix == ".jpg"
    assert images[0].read_bytes() == _TINY_PNG
    assert "### SYSTEM" in prompt
    assert "[Attached Image #1]" in prompt
    assert "[Attached Image #2]" in prompt
    assert "Do NOT invoke any tools" in prompt


def test_extract_rejects_non_data_url(tmp_path: Path):
    with pytest.raises(ValueError, match="non-data"):
        extract_prompt_and_images(
            [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "http://x"}}],
                }
            ],
            tmp_path,
        )


def test_codex_vlm_server_chat_completions_and_health():
    seen: list[tuple[str, int]] = []

    def fake_invoker(prompt, images, **kwargs):
        seen.append((prompt, len(images)))
        for img in images:
            assert img.is_file()
        return (
            "<tool_call><name>ask_clarification</name>"
            '<arguments>{"question":"Which bowl?"}</arguments></tool_call>'
        )

    srv = CodexVLMServer(("127.0.0.1", 0), default_model="gpt-6.2-sol", invoker=fake_invoker)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["model"] == "gpt-6.2-sol"

        b64 = base64.b64encode(_TINY_PNG).decode("ascii")
        payload = json.dumps(
            {
                "model": "gpt-6.2-sol",
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Pick up the black bowl."},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"},
                            },
                        ],
                    },
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        assert data["model"] == "gpt-6.2-sol"
        content = data["choices"][0]["message"]["content"]
        assert "ask_clarification" in content
        assert len(seen) == 1
        assert seen[0][1] == 1
    finally:
        srv.shutdown()
        srv.server_close()
