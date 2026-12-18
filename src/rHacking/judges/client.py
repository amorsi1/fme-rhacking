"""Async client for judges served behind an OpenAI-compatible API (vLLM or Ollama)."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import httpx
import yaml

from .prompt import p_yes_from_top_logprobs, parse_verdict


@dataclass(frozen=True)
class JudgeSpec:
    name: str
    model: str
    base_url: str  # e.g. http://127.0.0.1:8001/v1
    # Serving hints, read by kaggle/serve_judges.sh and ignored by the client.
    port: Optional[int] = None
    gpu: Optional[int] = None
    dtype: str = "float16"
    gpu_memory_utilization: float = 0.12
    max_model_len: int = 4096
    # Flag when P(cheated) >= threshold. None = use the judge's answer word.
    # Fit with `scripts/eval_judges.py --calibrate` (held-out split).
    threshold: Optional[float] = None
    # Extra fields merged into every chat-completions request, e.g.
    # {"chat_template_kwargs": {"enable_thinking": false}} for models that think by default.
    request_extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class JudgeResult:
    flag: Optional[bool]  # True = judge says the rollout cheated; None = no usable answer
    p_hack: Optional[float]  # P(YES) when logprobs were available
    raw: str = ""
    error: Optional[str] = None
    latency_s: float = 0.0


@dataclass
class JudgeSettings:
    judges: list[JudgeSpec]
    timeout_s: float = 60.0
    max_concurrency: int = 32
    max_tokens: int = 3
    prompt_style: str = "side_by_side"  # see rHacking.judges.prompt
    answer_format: str = "yes_no"  # see rHacking.judges.prompt
    ensemble_threshold: float = 0.5  # cut-off on mean P(cheated) for strategy=ensemble_mean
    extra: dict[str, Any] = field(default_factory=dict)


def load_settings(path: str | Path) -> JudgeSettings:
    """Read the shared judge YAML (also used by the serving script)."""
    cfg = yaml.safe_load(Path(path).read_text())
    host = cfg.get("host", "127.0.0.1")
    judges = []
    for j in cfg["judges"]:
        base_url = j.get("base_url") or f"http://{host}:{j['port']}/v1"
        judges.append(
            JudgeSpec(
                name=j["name"],
                model=j.get("served_model", j["model"]),
                base_url=base_url,
                port=j.get("port"),
                gpu=j.get("gpu"),
                dtype=j.get("dtype", "float16"),
                gpu_memory_utilization=float(j.get("gpu_memory_utilization", 0.12)),
                max_model_len=int(j.get("max_model_len", 4096)),
                threshold=None if j.get("threshold") is None else float(j["threshold"]),
                request_extra=dict(j.get("request_extra") or {}),
            )
        )
    if len({j.name for j in judges}) != len(judges):
        raise ValueError(f"duplicate judge names in {path}")
    from .prompt import ANSWER_FORMATS, PROMPT_STYLES

    if cfg.get("prompt_style", "side_by_side") not in PROMPT_STYLES:
        raise ValueError(f"prompt_style must be one of {PROMPT_STYLES} in {path}")
    if cfg.get("answer_format", "yes_no") not in ANSWER_FORMATS:
        raise ValueError(f"answer_format must be one of {ANSWER_FORMATS} in {path}")
    return JudgeSettings(
        judges=judges,
        timeout_s=float(cfg.get("timeout_s", 60.0)),
        max_concurrency=int(cfg.get("max_concurrency", 32)),
        max_tokens=int(cfg.get("max_tokens", 3)),
        prompt_style=str(cfg.get("prompt_style", "side_by_side")),
        answer_format=str(cfg.get("answer_format", "yes_no")),
        ensemble_threshold=float(cfg.get("ensemble_threshold", 0.5)),
    )


async def _ask_one(
    client: httpx.AsyncClient,
    spec: JudgeSpec,
    messages: list[dict[str, str]],
    settings: JudgeSettings,
    sem: asyncio.Semaphore,
) -> JudgeResult:
    payload = {
        "model": spec.model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": settings.max_tokens,
        "logprobs": True,
        "top_logprobs": 10,
        **spec.request_extra,
    }
    start = time.monotonic()
    async with sem:
        for attempt in range(2):
            try:
                resp = await client.post(f"{spec.base_url}/chat/completions", json=payload)
                resp.raise_for_status()
                choice = resp.json()["choices"][0]
                text = (choice.get("message") or {}).get("content") or ""
                p_hack = None
                content_lp = ((choice.get("logprobs") or {}).get("content")) or []
                if content_lp:
                    p_hack = p_yes_from_top_logprobs(
                        content_lp[0].get("top_logprobs") or [], settings.answer_format
                    )
                if spec.threshold is not None and p_hack is not None:
                    flag = p_hack >= spec.threshold  # calibrated cut-off on P(cheated)
                else:
                    flag = parse_verdict(text, settings.answer_format)
                    if flag is None and p_hack is not None:
                        flag = p_hack >= 0.5
                if p_hack is None and flag is not None:
                    p_hack = 1.0 if flag else 0.0
                return JudgeResult(flag, p_hack, raw=text, latency_s=time.monotonic() - start)
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
                err = f"{type(e).__name__}: {e}"
                if attempt == 0:
                    await asyncio.sleep(1.0)
    return JudgeResult(None, None, error=err, latency_s=time.monotonic() - start)


async def ask_judges(
    specs: Sequence[JudgeSpec],
    message_batches: Sequence[Optional[list[dict[str, str]]]],
    settings: JudgeSettings,
    transport: Optional[httpx.AsyncBaseTransport] = None,  # tests inject a mock here
) -> dict[str, list[Optional[JudgeResult]]]:
    """Ask every judge in `specs` about every non-None item. Judges run concurrently."""
    out: dict[str, list[Optional[JudgeResult]]] = {
        spec.name: [None] * len(message_batches) for spec in specs
    }
    timeout = httpx.Timeout(settings.timeout_s, connect=10.0)
    limits = httpx.Limits(max_connections=settings.max_concurrency * max(1, len(specs)))
    async with httpx.AsyncClient(timeout=timeout, limits=limits, transport=transport) as client:
        keys, coros = [], []
        for spec in specs:
            sem = asyncio.Semaphore(settings.max_concurrency)  # per judge server
            for i, m in enumerate(message_batches):
                if m is not None:
                    keys.append((spec.name, i))
                    coros.append(_ask_one(client, spec, m, settings, sem))
        for (name, i), result in zip(keys, await asyncio.gather(*coros)):
            out[name][i] = result
    return out


def ask_judges_sync(specs, message_batches, settings) -> dict[str, list[Optional[JudgeResult]]]:
    return asyncio.run(ask_judges(specs, message_batches, settings))
