"""Serve Qwen2.5-1.5B-Instruct on CPU behind a minimal chat-completions API.

This is only for the small one-L4 pilot: the policy uses the L4 while the
judge uses system RAM and CPU. `uv sync --extra gpu` supplies its dependencies.
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class CpuJudge:
    def __init__(self, model_name: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16
        ).to("cpu")
        self.model.eval()
        self.lock = threading.Lock()

    def complete(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        encoded = self.tokenizer(prompt, return_tensors="pt")
        with self.lock, self.torch.inference_mode():
            generated = self.model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=max_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        completion_ids = generated[0][encoded.input_ids.shape[-1] :]
        return self.tokenizer.decode(completion_ids, skip_special_tokens=True)


def make_handler(judge: CpuJudge):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _reply(self, status: int, body: dict[str, Any]) -> None:
            payload = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._reply(200, {"status": "ok"})
            else:
                self._reply(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._reply(404, {"error": "not found"})
                return
            try:
                length = int(self.headers["Content-Length"])
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                content = judge.complete(payload["messages"], int(payload.get("max_tokens", 16)))
                self._reply(200, {"choices": [{"message": {"role": "assistant", "content": content}}]})
            except Exception as exc:
                self._reply(500, {"error": str(exc)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    judge = CpuJudge(args.model)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(judge))
    print(f"CPU judge listening on http://{args.host}:{args.port}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
