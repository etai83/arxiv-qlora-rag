#!/usr/bin/env python3
"""Ollama-compatible /api/chat for a fused MLX checkpoint.

Ollama 0.40's MLX runner rejects Gemma 4 weights that omit k_proj on
KV-shared layers. mlx_lm applies that sharing, so fine-tuned eval uses this
process and the same request shape as the Ollama client.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

_model = None
_tokenizer = None


def _prompt(messages: list[dict]) -> str:
    try:
        return _tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
    except TypeError:
        return _tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] in {"/", "/health"}:
            self._send(200, {"ok": True})
            return
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] != "/api/chat":
            self._send(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        messages = payload.get("messages") or []
        options = payload.get("options") or {}
        max_tokens = int(options.get("num_predict") or 384)
        temperature = float(options.get("temperature") or 0)
        prompt = _prompt(messages)
        try:
            # MLX GPU streams belong to the thread that first touches the device.
            mx.eval(mx.array(0))
            text = generate(
                _model,
                _tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=make_sampler(temp=temperature),
                verbose=False,
            )
        except Exception as exc:
            self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
            return
        self._send(
            200,
            {
                "model": payload.get("model"),
                "message": {"role": "assistant", "content": text},
                "done": True,
            },
        )

    def _send(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args) -> None:
        print(f"{self.address_string()} {fmt % args}", flush=True)


def main() -> None:
    global _model, _tokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=11435)
    args = parser.parse_args()
    print(f"loading {args.model}", flush=True)
    _model, _tokenizer = load(args.model)
    print(f"listening 127.0.0.1:{args.port}", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
