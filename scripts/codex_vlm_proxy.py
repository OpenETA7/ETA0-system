"""Local OpenAI-compatible multimodal proxy backed by `codex exec -i`.

Exposes ``POST /v1/chat/completions`` (plus ``GET /v1/models`` and ``GET /health``)
so ``eta0/run.py`` and ``scripts/preflight_multilingual_ambiguous.py`` can use
the user's Codex CLI subscription as an upper VLM (System 2) without external
API billing.

All image attachments encoded as OpenAI ``image_url`` data URIs are unpacked to
a per-request temporary directory and passed via ``codex exec -i <img...>`` in
``--ephemeral -s read-only`` mode with tool use explicitly forbidden in the
prompt.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18765
DEFAULT_MODEL = "gpt-6.2-sol"
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_MAX_WORKERS = 4
DEFAULT_TIMEOUT_S = 180


def _decode_data_url(url: str, out_dir: Path, idx: int) -> Path:
    if not url.startswith("data:"):
        raise ValueError(f"Unsupported non-data image_url scheme: {url[:32]}")
    header, _, payload = url.partition(",")
    if ";base64" not in header:
        raise ValueError(f"Only base64 data URLs are supported, got header: {header}")
    ext = ".png"
    if "image/jpeg" in header or "image/jpg" in header:
        ext = ".jpg"
    elif "image/webp" in header:
        ext = ".webp"
    path = out_dir / f"img_{idx:02d}{ext}"
    path.write_bytes(base64.b64decode(payload))
    return path


def extract_prompt_and_images(
    messages: list[dict[str, Any]], image_dir: Path
) -> tuple[str, list[Path]]:
    """Flatten OpenAI chat messages into a single VLM prompt and saved image paths."""
    sections: list[str] = [
        "IMPORTANT EXECUTION CONSTRAINT: You are acting strictly as a stateless multimodal VLM "
        "API endpoint. Do NOT invoke any tools, shell commands, or file operations. Inspect only "
        "the attached image(s) (in attachment order) and the conversation transcript below, and "
        "reply directly with the exact requested output format and nothing else."
    ]
    images: list[Path] = []
    for msg in messages:
        role = str(msg.get("role") or "user").strip().upper()
        content = msg.get("content")
        parts: list[str] = []
        if isinstance(content, str):
            if content.strip():
                parts.append(content.strip())
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                kind = item.get("type")
                if kind == "text":
                    text = str(item.get("text") or "").strip()
                    if text:
                        parts.append(text)
                elif kind == "image_url":
                    raw_url = item.get("image_url")
                    url = raw_url.get("url") if isinstance(raw_url, dict) else str(raw_url or "")
                    img_path = _decode_data_url(url, image_dir, len(images))
                    images.append(img_path)
                    parts.append(f"[Attached Image #{len(images)}]")
        body = "\n".join(parts).strip()
        if body:
            sections.append(f"### {role}\n{body}")
    return "\n\n".join(sections) + "\n", images


def invoke_codex_cli(
    prompt: str,
    images: list[Path],
    *,
    codex_bin: str = "codex",
    model: str | None = None,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    workdir: Path | None = None,
) -> str:
    """Run one ephemeral read-only `codex exec` call and return the final message text."""
    with tempfile.TemporaryDirectory(prefix="codex-vlm-out-") as tmp:
        out_path = Path(tmp) / "reply.txt"
        cmd = [
            codex_bin,
            "exec",
            "--ephemeral",
            "-s",
            "read-only",
            "--skip-git-repo-check",
            "-c",
            f"model_reasoning_effort={reasoning_effort}",
            "-o",
            str(out_path),
        ]
        if model:
            cmd.extend(["-m", model])
        if workdir is not None:
            cmd.extend(["-C", str(workdir)])
        for img in images:
            cmd.extend(["-i", str(img)])
        cmd.append("-")

        proc = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
            raise RuntimeError(f"codex exec failed (rc={proc.returncode}): {err_tail}")
        if out_path.is_file():
            reply = out_path.read_text(encoding="utf-8").strip()
            if reply:
                return reply
        raise RuntimeError("codex exec succeeded but wrote an empty reply")


class CodexVLMServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        codex_bin: str = "codex",
        default_model: str = DEFAULT_MODEL,
        pass_model_flag: bool = False,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        max_workers: int = DEFAULT_MAX_WORKERS,
        timeout_s: int = DEFAULT_TIMEOUT_S,
        workdir: Path | None = None,
        invoker=invoke_codex_cli,
    ):
        super().__init__(server_address, _Handler)
        self.codex_bin = codex_bin
        self.default_model = default_model
        self.pass_model_flag = pass_model_flag
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s
        self.workdir = workdir
        self.invoker = invoker
        self.semaphore = threading.BoundedSemaphore(max(1, int(max_workers)))
        self.stats_lock = threading.Lock()
        self.request_count = 0
        self.error_count = 0


class _Handler(BaseHTTPRequestHandler):
    server: CodexVLMServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        ts = time.strftime("%H:%M:%S")
        sys.stderr.write(f"[{ts}] codex-vlm-proxy: {format % args}\n")
        sys.stderr.flush()

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/")
        if path in {"", "/health", "/v1/health"}:
            with self.server.stats_lock:
                req = self.server.request_count
                err = self.server.error_count
            self._send_json(
                200,
                {
                    "status": "ok",
                    "model": self.server.default_model,
                    "requests": req,
                    "errors": err,
                },
            )
            return
        if path in {"/v1/models", "/models"}:
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.server.default_model,
                            "object": "model",
                            "owned_by": "codex-cli-proxy",
                        }
                    ],
                },
            )
            return
        self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/")
        if path not in {"/v1/chat/completions", "/chat/completions"}:
            self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}"}})
            return

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_json(400, {"error": {"message": "messages must be a non-empty list"}})
            return

        req_model = str(body.get("model") or self.server.default_model)
        started = time.monotonic()
        with self.server.stats_lock:
            self.server.request_count += 1
            req_idx = self.server.request_count

        try:
            with tempfile.TemporaryDirectory(prefix="codex-vlm-req-") as tmp:
                prompt, images = extract_prompt_and_images(messages, Path(tmp))
                with self.server.semaphore:
                    reply = self.server.invoker(
                        prompt,
                        images,
                        codex_bin=self.server.codex_bin,
                        model=req_model if self.server.pass_model_flag else None,
                        reasoning_effort=self.server.reasoning_effort,
                        timeout_s=self.server.timeout_s,
                        workdir=self.server.workdir,
                    )
        except Exception as exc:
            with self.server.stats_lock:
                self.server.error_count += 1
            self.log_message("req#%d ERROR (%.2fs): %s", req_idx, time.monotonic() - started, exc)
            self._send_json(502, {"error": {"message": str(exc), "type": "codex_cli_error"}})
            return

        elapsed = time.monotonic() - started
        self.log_message(
            "req#%d OK model=%s imgs=%d chars=%d elapsed=%.2fs",
            req_idx,
            req_model,
            len(images),
            len(reply),
            elapsed,
        )
        self._send_json(
            200,
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": max(1, len(prompt) // 4),
                    "completion_tokens": max(1, len(reply) // 4),
                    "total_tokens": max(2, (len(prompt) + len(reply)) // 4),
                },
            },
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OpenAI-compatible multimodal proxy over `codex exec`.")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument(
        "--pass-model-flag",
        action="store_true",
        help="Forward request model to `codex exec -m`; default uses Codex CLI's configured model.",
    )
    p.add_argument("--codex-bin", default=os.environ.get("CODEX_BIN", "codex"))
    p.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    p.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    p.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S)
    p.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="Optional working dir passed to `codex exec -C` (defaults to an empty temp dir).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    # An isolated empty temp directory keeps codex startup fast and read-only clean.
    with tempfile.TemporaryDirectory(prefix="codex-vlm-cwd-") as empty_cwd:
        workdir = args.workdir if args.workdir is not None else Path(empty_cwd)
        srv = CodexVLMServer(
            (args.host, args.port),
            codex_bin=args.codex_bin,
            default_model=args.model,
            pass_model_flag=args.pass_model_flag,
            reasoning_effort=args.reasoning_effort,
            max_workers=args.max_workers,
            timeout_s=args.timeout,
            workdir=workdir,
        )
        sys.stderr.write(
            f"codex-vlm-proxy listening on http://{args.host}:{args.port}/v1 "
            f"(model={args.model}, effort={args.reasoning_effort}, workers={args.max_workers})\n"
        )
        sys.stderr.flush()
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()


if __name__ == "__main__":
    main()
