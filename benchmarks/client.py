from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from typing import Any, Literal

import httpx

from benchmarks.metrics import Outcome
from benchmarks.workload import BenchRequest

Protocol = Literal["native", "vllm"]


def _payload(
    protocol: Protocol, model: str, request: BenchRequest, timeout_s: float
) -> tuple[str, dict[str, Any]]:
    if protocol == "native":
        return "/v1/generate", {
            "input_ids": list(request.prompt_ids),
            "max_new_tokens": request.max_new_tokens,
            "stream": True,
            "temperature": 0,
            "ignore_eos": True,
            "timeout_s": timeout_s,
        }
    return "/v1/completions", {
        "model": model,
        "prompt": list(request.prompt_ids),
        "max_tokens": request.max_new_tokens,
        "stream": True,
        "temperature": 0,
        "repetition_penalty": 1.0,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }


class _Reader:
    def __init__(self, protocol: Protocol) -> None:
        self._protocol = protocol
        self.times: list[float] = []
        self.reason = "missing_terminal"
        self.success = False
        self.cached = 0

    def feed(self, data: str, now: float) -> None:
        if data == "[DONE]":
            return
        event = json.loads(data)
        if self._protocol == "native":
            if "token_id" in event:
                self.times.append(now)
            else:
                self.reason = event["reason"]
                self.success = self.reason in ("completed_eos", "completed_length")
                self.cached = event["usage"]["cached_prompt_tokens"]
            return
        for choice in event.get("choices", []):
            self.times.extend([now] * len(choice.get("token_ids") or []))
            if choice.get("finish_reason") is not None:
                self.reason = f"completed_{choice['finish_reason']}"
                self.success = True
        details = (event.get("usage") or {}).get("prompt_tokens_details") or {}
        self.cached = details.get("cached_tokens") or self.cached


async def _issue(
    client: httpx.AsyncClient,
    protocol: Protocol,
    model: str,
    request: BenchRequest,
    origin: float,
    timeout_s: float,
) -> Outcome:
    path, payload = _payload(protocol, model, request, timeout_s)
    body = json.dumps(payload).encode()
    await asyncio.sleep(max(0.0, origin + request.arrival_s - time.perf_counter()))
    reader = _Reader(protocol)
    sent = time.perf_counter() - origin
    finished: float | None = None
    try:
        async with (
            asyncio.timeout(timeout_s + 5),
            client.stream("POST", path, content=body, headers={"Content-Type": "application/json"}) as response,
        ):
            if response.status_code != 200:
                reader.reason = f"http_{response.status_code}"
            else:
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        reader.feed(line[6:], time.perf_counter() - origin)
                finished = time.perf_counter() - origin
    except (httpx.HTTPError, TimeoutError) as exc:
        reader.reason, reader.success = type(exc).__name__, False
    return Outcome(
        index=request.index,
        category=request.category,
        prompt_tokens=len(request.prompt_ids),
        requested_tokens=request.max_new_tokens,
        scheduled_s=request.arrival_s,
        sent_s=sent,
        finished_s=finished,
        token_times_s=tuple(reader.times),
        success=reader.success,
        reason=reader.reason,
        cached_tokens=reader.cached,
    )


async def run_open_loop(
    base_url: str, protocol: Protocol, model: str, requests: Sequence[BenchRequest], timeout_s: float
) -> list[Outcome]:
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=256)
    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=None, trust_env=False) as client:
        await client.get("/health" if protocol == "vllm" else "/healthz")
        origin = time.perf_counter() + 0.1
        tasks = [_issue(client, protocol, model, request, origin, timeout_s) for request in requests]
        return list(await asyncio.gather(*tasks))
