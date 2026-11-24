from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import os
import time
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Annotated, Any, Self, TypeVar

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    ValidationError,
    model_validator,
)
from starlette.types import Receive, Scope, Send

from minivllm.config import ServerConfig
from minivllm.engine import Engine, EngineState
from minivllm.errors import EngineUnavailable, InvalidRequest, MiniVLLMError, Overloaded
from minivllm.mailbox import RequestHandle
from minivllm.tokenizer import Tokenizer
from minivllm.types import FinishReason, RequestSpec, SamplingParams, TerminalEvent, TokenEvent

logger = logging.getLogger(__name__)
T = TypeVar("T")
DEFAULT_MAX_NEW_TOKENS = 64

_STATUS = {
    FinishReason.DEADLINE: 504,
    FinishReason.CANCELLED: 503,
    FinishReason.ERROR: 500,
}


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: StrictStr | None = None
    input_ids: Annotated[list[StrictInt], Field(min_length=1)] | None = None
    max_new_tokens: StrictInt | None = Field(default=None, ge=1)
    stream: StrictBool = False
    temperature: float = Field(default=0.0, ge=0, le=100, strict=True, allow_inf_nan=False)
    top_p: float = Field(default=1.0, gt=0, le=1, strict=True, allow_inf_nan=False)
    seed: StrictInt = Field(default=0, ge=0, lt=1 << 64)
    ignore_eos: StrictBool = False
    timeout_s: float | None = Field(default=None, gt=0, strict=True, allow_inf_nan=False)
    model: StrictStr | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.prompt is None) == (self.input_ids is None):
            raise ValueError("provide exactly one of prompt and input_ids")
        if self.temperature == 0 and self.top_p != 1:
            raise ValueError("top_p requires a temperature greater than 0")
        return self


class HTTPFailure(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code

    def response(self) -> JSONResponse:
        headers = {"Retry-After": "1"} if self.status in (429, 503) else None
        body = {"error": {"code": self.code, "message": str(self)}}
        return JSONResponse(body, status_code=self.status, headers=headers)


def translate(exc: MiniVLLMError) -> HTTPFailure:
    if isinstance(exc, InvalidRequest):
        return HTTPFailure(400, exc.code, str(exc))
    if isinstance(exc, (Overloaded, EngineUnavailable)):
        return HTTPFailure(503, exc.code, str(exc))
    return HTTPFailure(500, exc.code, "internal error")


class TokenizerPool:
    def __init__(self, tokenizer: Tokenizer, config: ServerConfig) -> None:
        self._tokenizer = tokenizer
        self._limit = config.tokenizer_workers + config.tokenizer_queue
        self._timeout = config.tokenizer_timeout_s
        self._pending = 0
        self._executor = ThreadPoolExecutor(config.tokenizer_workers, thread_name_prefix="minivllm-tokenizer")

    async def encode(self, text: str) -> tuple[int, ...]:
        return await self._submit(lambda: self._tokenizer.encode(text))

    async def decode(self, token_ids: list[int]) -> str:
        return await self._submit(lambda: self._tokenizer.decode(token_ids))

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    async def _submit(self, work: Callable[[], T]) -> T:
        if self._pending >= self._limit:
            raise HTTPFailure(503, "tokenizer_overloaded", "tokenizer queue is full")
        self._pending += 1
        future = asyncio.get_running_loop().run_in_executor(self._executor, work)
        future.add_done_callback(self._release)
        try:
            return await asyncio.wait_for(asyncio.shield(future), self._timeout)
        except TimeoutError:
            future.cancel()
            raise HTTPFailure(503, "tokenizer_timeout", "tokenization timed out") from None

    def _release(self, future: asyncio.Future[Any]) -> None:
        self._pending -= 1
        if not future.cancelled():
            future.exception()


class Subscription:
    def __init__(self, handle: RequestHandle) -> None:
        self._handle = handle
        self._loop = asyncio.get_running_loop()
        self._ready = asyncio.Event()
        handle.set_listener(self._wake)

    async def next(self) -> tuple[list[TokenEvent], TerminalEvent | None]:
        await self._ready.wait()
        self._ready.clear()
        return self._handle.drain()

    def close(self) -> None:
        self._handle.set_listener(None)

    def _wake(self) -> None:
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._ready.set)


@dataclass(frozen=True, slots=True)
class Principal:
    name: str
    max_concurrent: int


class Transport:
    def __init__(self, engine: Engine, tokenizer: TokenizerPool, config: ServerConfig) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        self.config = config
        self._open = 0
        self._by_principal: Counter[str] = Counter()

    def acquire(self, principal: Principal) -> None:
        if self._by_principal[principal.name] >= principal.max_concurrent:
            raise HTTPFailure(429, "quota_exceeded", "concurrent request quota reached")
        if self._open >= self.config.max_connections:
            raise HTTPFailure(503, "overloaded", "too many open requests")
        self._open += 1
        self._by_principal[principal.name] += 1

    def release(self, principal: Principal) -> None:
        self._open -= 1
        self._by_principal[principal.name] -= 1
        if not self._by_principal[principal.name]:
            del self._by_principal[principal.name]

    async def finalize(self, terminal: TerminalEvent, token_ids: list[int]) -> dict[str, Any]:
        text: str | None = None
        if terminal.reason.successful:
            with contextlib.suppress(HTTPFailure):
                text = await self.tokenizer.decode(token_ids)
        return {
            "request_id": terminal.request_id,
            "reason": terminal.reason.value,
            "error_code": terminal.error_code,
            "text": text,
            "usage": {
                "prompt_tokens": terminal.prompt_tokens,
                "sampled_tokens": terminal.sampled_tokens,
                "transmitted_tokens": len(token_ids),
                "cached_prompt_tokens": terminal.cached_prompt_tokens,
                "dropped_events": terminal.dropped_events,
            },
        }


def encode_event(name: str, data: Mapping[str, Any]) -> bytes:
    return f"event: {name}\ndata: {json.dumps(data, separators=(',', ':'), ensure_ascii=False)}\n\n".encode()


async def wait_for_disconnect(receive: Receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass


async def cancel_and_wait(*tasks: asyncio.Task[Any]) -> None:
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


class EventStream(Response):
    media_type = "text/event-stream"

    def __init__(self, transport: Transport, handle: RequestHandle, principal: Principal) -> None:
        super().__init__(headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        del self.headers["content-length"]
        self._transport = transport
        self._handle = handle
        self._principal = principal
