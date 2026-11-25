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

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        pump = asyncio.create_task(self._pump(send))
        watcher = asyncio.create_task(wait_for_disconnect(receive))
        try:
            await asyncio.wait({pump, watcher}, return_when=asyncio.FIRST_COMPLETED)
            if pump.done():
                pump.result()
        finally:
            self._transport.engine.cancel(self._handle.request_id)
            self._transport.release(self._principal)
            await cancel_and_wait(pump, watcher)

    async def _pump(self, send: Send) -> None:
        subscription = Subscription(self._handle)
        token_ids: list[int] = []
        try:
            await self._send(
                send, {"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers}
            )
            terminal = None
            while terminal is None:
                events, terminal = await subscription.next()
                frames = [
                    encode_event("token", {"index": event.index, "token_id": event.token_id}) for event in events
                ]
                token_ids.extend(event.token_id for event in events)
                if terminal is not None:
                    frames.append(encode_event("terminal", await self._transport.finalize(terminal, token_ids)))
                if frames:
                    body = {"type": "http.response.body", "body": b"".join(frames), "more_body": terminal is None}
                    await self._send(send, body)
        finally:
            subscription.close()

    async def _send(self, send: Send, message: dict[str, Any]) -> None:
        await asyncio.wait_for(send(message), self._transport.config.send_timeout_s)


class Authenticator:
    def __init__(self, config: ServerConfig, environ: Mapping[str, str]) -> None:
        self._anonymous = Principal("default", config.max_connections)
        self._keys: list[tuple[bytes, Principal]] = []
        for key in config.api_keys:
            secret = environ.get(key.key_env)
            if not secret:
                raise ValueError(f"environment variable {key.key_env} is not set")
            self._keys.append((self._digest(secret), Principal(key.name, key.max_concurrent)))

    def authenticate(self, request: Request) -> Principal:
        if not self._keys:
            return self._anonymous
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        presented = self._digest(token)
        matched = [who for digest, who in self._keys if hmac.compare_digest(digest, presented)]
        if scheme.lower() != "bearer" or not matched:
            raise HTTPFailure(401, "unauthorized", "missing or invalid API key")
        return matched[0]

    @staticmethod
    def _digest(value: str) -> bytes:
        return hashlib.sha256(value.encode("utf-8", "surrogateescape")).digest()


async def read_body(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise HTTPFailure(413, "body_too_large", f"request body exceeds {limit} bytes")
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            raise HTTPFailure(413, "body_too_large", f"request body exceeds {limit} bytes")
    return bytes(body)


def parse_request(body: bytes) -> GenerateRequest:
    try:
        return GenerateRequest.model_validate_json(body)
    except ValidationError as exc:
        details = [
            f"{'.'.join(map(str, item['loc'])) or 'body'}: {item['msg']}"
            for item in exc.errors(include_input=False, include_url=False, include_context=False)[:5]
        ]
        raise HTTPFailure(400, "invalid_request", "; ".join(details)) from None


def create_app(
    engine: Engine,
    tokenizer: Tokenizer,
    config: ServerConfig,
    model_name: str,
    *,
    environ: Mapping[str, str] | None = None,
    on_failure: Callable[[], None] | None = None,
) -> FastAPI:
    authenticator = Authenticator(config, os.environ if environ is None else environ)
    pool = TokenizerPool(tokenizer, config)
    transport = Transport(engine, pool, config)

    async def watch_engine() -> None:
        while engine.health().state != EngineState.FAILED:
            await asyncio.sleep(0.2)
        await asyncio.sleep(1.0)
        if on_failure is not None:
            on_failure()

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        engine.start()
        watcher = asyncio.create_task(watch_engine())
        try:
            yield
        finally:
            await cancel_and_wait(watcher)
            stopped = await asyncio.to_thread(engine.shutdown, 0.0, config.drain_timeout_s + 5.0)
            pool.close()
            if stopped and config.trace_path is not None:
                lines = "".join(json.dumps(asdict(record)) + "\n" for record in engine.trace)
                await asyncio.to_thread(config.trace_path.write_text, lines, "utf-8")

    app = FastAPI(title="mini-vllm", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(HTTPFailure)
    async def handle_http_failure(_: Request, exc: HTTPFailure) -> JSONResponse:
        return exc.response()

    @app.exception_handler(MiniVLLMError)
    async def handle_engine_error(_: Request, exc: MiniVLLMError) -> JSONResponse:
        return translate(exc).response()

    @app.post("/v1/generate")
    async def generate(request: Request) -> Response:
        received_at = time.monotonic()
        principal = authenticator.authenticate(request)
        transport.acquire(principal)
        streaming = False
        try:
            spec, stream = await prepare(request, principal, received_at)
            handle = engine.submit(spec)
            if stream:
                streaming = True
                return EventStream(transport, handle, principal)
            return await respond(request, handle)
        finally:
            if not streaming:
                transport.release(principal)

    async def prepare(request: Request, principal: Principal, received_at: float) -> tuple[RequestSpec, bool]:
        try:
            body = await asyncio.wait_for(read_body(request, config.max_body_bytes), config.body_timeout_s)
        except TimeoutError:
            raise HTTPFailure(408, "body_timeout", "request body was not received in time") from None
        payload = parse_request(body)
        if payload.model is not None and payload.model != model_name:
            raise HTTPFailure(400, "unknown_model", "the requested model is not served")
        timeout = config.default_timeout_s if payload.timeout_s is None else payload.timeout_s
        if timeout > config.max_timeout_s:
            raise HTTPFailure(400, "invalid_request", f"timeout_s must not exceed {config.max_timeout_s}")
        if payload.input_ids is not None:
            prompt_ids = tuple(payload.input_ids)
        else:
            prompt_ids = await pool.encode(payload.prompt or "")
        spec = RequestSpec(
            request_id=uuid.uuid4().hex,
            prompt_ids=prompt_ids,
            max_new_tokens=payload.max_new_tokens or min(DEFAULT_MAX_NEW_TOKENS, engine.config.max_output),
            received_at=received_at,
            deadline=received_at + timeout,
            sampling=SamplingParams(payload.temperature, payload.top_p, payload.seed, payload.ignore_eos),
            scope=principal.name,
        )
        return spec, payload.stream

    async def respond(request: Request, handle: RequestHandle) -> Response:
        collector = asyncio.create_task(collect(handle))
        watcher = asyncio.create_task(wait_for_disconnect(request.receive))
        try:
            await asyncio.wait({collector, watcher}, return_when=asyncio.FIRST_COMPLETED)
            if not collector.done():
                return Response(status_code=499)
            token_ids, terminal = collector.result()
        finally:
            engine.cancel(handle.request_id)
            await cancel_and_wait(collector, watcher)
        body = await transport.finalize(terminal, token_ids)
        body["token_ids"] = token_ids
        return JSONResponse(body, status_code=_STATUS.get(terminal.reason, 200))

    async def collect(handle: RequestHandle) -> tuple[list[int], TerminalEvent]:
        subscription = Subscription(handle)
        token_ids: list[int] = []
        try:
            while True:
                events, terminal = await subscription.next()
                token_ids.extend(event.token_id for event in events)
                if terminal is not None:
                    return token_ids, terminal
        finally:
            subscription.close()

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        health = engine.health()
        alive = health.state != EngineState.FAILED and not health.stalled
        return JSONResponse(asdict(health), status_code=200 if alive else 503)

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        ready = engine.health().ready
        return JSONResponse({"ready": ready}, status_code=200 if ready else 503)

    @app.get("/metrics")
    async def metrics(request: Request) -> Response:
        authenticator.authenticate(request)
        return Response(engine.metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8")

    return app
