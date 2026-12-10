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
