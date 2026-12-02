from __future__ import annotations

import asyncio
import json
import socket
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from minivllm.api import EventStream, Principal, TokenizerPool, Transport
from minivllm.config import ApiKey, ServerConfig
from minivllm.offline import generate
from tests.helpers import GatedRunner, fake_engine, request, tiny_engine
from tests.servers import PacedRunner, StubTokenizer, eventually, parse_events, serving


def live_engine(runner=None, **overrides):
    return fake_engine(runner or PacedRunner(), clock=time.monotonic, **overrides)


def stream(base, payload, **kwargs):
    with httpx.stream("POST", f"{base}/v1/generate", json={**payload, "stream": True}, **kwargs) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        return parse_events(response.iter_lines())


def test_stream_and_unary_match_the_offline_engine():
    prompts = [[5, 6, 7], [8] * 11, [9]]
    offline = [list(c.token_ids) for c in generate(tiny_engine(clock=time.monotonic), prompts, 10)]
    with serving(tiny_engine(clock=time.monotonic)) as base, ThreadPoolExecutor(6) as pool:
        payloads = [{"input_ids": prompt, "max_new_tokens": 10} for prompt in prompts]
        streams = list(pool.map(lambda body: stream(base, body), payloads))
        unary = list(pool.map(lambda body: httpx.post(f"{base}/v1/generate", json=body).json(), payloads))
    for events, body, expected in zip(streams, unary, offline, strict=True):
        assert [name for name, _ in events] == ["token"] * 10 + ["terminal"]
        assert [data["index"] for _, data in events[:-1]] == list(range(10))
        assert [data["token_id"] for _, data in events[:-1]] == expected == body["token_ids"]
        terminal = events[-1][1]
        assert terminal["reason"] == body["reason"] == "completed_length"
        assert terminal["usage"]["sampled_tokens"] == terminal["usage"]["transmitted_tokens"] == 10
        assert terminal["text"] == body["text"] == " ".join(map(str, expected))


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"prompt": "a", "input_ids": [1]},
        {"input_ids": []},
        {"input_ids": [True]},
        {"input_ids": [1.0]},
        {"input_ids": [96, 97]},
        {"input_ids": [-1]},
        {"prompt": ""},
        {"prompt": "a", "max_new_tokens": 0},
        {"prompt": "a", "max_new_tokens": True},
        {"prompt": "a", "max_new_tokens": 1000},
        {"prompt": "a" * 60, "max_new_tokens": 10},
        {"prompt": "a", "temperature": -1},
        {"prompt": "a", "temperature": "0"},
        {"prompt": "a", "top_p": 0.5},
        {"prompt": "a", "stop": ["x"]},
        {"prompt": "a", "model": "other"},
        {"prompt": "a", "timeout_s": 1e9},
        {"prompt": "a", "stream": 1},
    ],
)
def test_invalid_payloads(shared_server, payload):
    response = httpx.post(f"{shared_server}/v1/generate", json=payload)
    assert response.status_code == 400
    assert response.json()["error"]["message"]


@pytest.fixture(scope="module")
def shared_server():
    with serving(live_engine(), ServerConfig(max_body_bytes=2048, body_timeout_s=0.5)) as base:
        yield base


def test_malformed_and_oversized_bodies(shared_server):
    url = f"{shared_server}/v1/generate"
    assert httpx.post(url, content=b"{").status_code == 400
    assert httpx.post(url, content=b"x" * 5000).status_code == 413
    assert httpx.post(url, content=iter([b"x" * 1500] * 3)).status_code == 413


def test_stalled_body_times_out(shared_server):
    host, port = shared_server.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port))) as client:
        client.sendall(b"POST /v1/generate HTTP/1.1\r\nHost: x\r\nContent-Length: 50\r\n\r\n{")
        client.settimeout(5)
        assert b" 408 " in client.recv(4096)


def test_health_and_metrics(shared_server):
    assert httpx.get(f"{shared_server}/readyz").status_code == 200
    health = httpx.get(f"{shared_server}/healthz").json()
    assert health["state"] == "ready"
    assert health["backend"] == "fake"
    httpx.post(f"{shared_server}/v1/generate", json={"input_ids": [3], "max_new_tokens": 2})
    text = httpx.get(f"{shared_server}/metrics").text
    assert 'minivllm_requests_finished_total{backend="fake",model="model",outcome="completed_length"}' in text


def test_disconnect_releases_the_sequence():
    engine = live_engine(PacedRunner(0.02))
    with serving(engine) as base:
        payload = {"input_ids": [3], "max_new_tokens": 32, "stream": True}
        with httpx.stream("POST", f"{base}/v1/generate", json=payload) as response:
            next(response.iter_lines())
            assert engine.scheduler.active_count == 1
        eventually(lambda: engine.pool.stats().credits == 0)
        with pytest.raises(httpx.ReadTimeout):
            httpx.post(f"{base}/v1/generate", json={"input_ids": [3], "max_new_tokens": 32}, timeout=0.1)
        eventually(lambda: engine.pool.stats().credits == 0)
        assert engine.health().ready


def test_blocks_are_not_recycled_until_the_step_completes():
    runner = GatedRunner()
    engine = live_engine(runner)
    with serving(engine) as base:
        with pytest.raises(httpx.ReadTimeout):
            httpx.post(f"{base}/v1/generate", json={"input_ids": [3], "max_new_tokens": 4}, timeout=0.3)
        assert runner.entered.is_set()
        time.sleep(0.2)
        assert engine.pool.stats().live == 1
        runner.release.set()
        eventually(lambda: engine.pool.stats().live == 0)


def test_deadlines_map_to_transport_errors():
    with serving(live_engine(PacedRunner(0.05))) as base:
        payload = {"input_ids": [3], "max_new_tokens": 32, "timeout_s": 0.3}
        response = httpx.post(f"{base}/v1/generate", json=payload)
        assert response.status_code == 504
        assert response.json()["reason"] == "deadline"
        events = stream(base, payload)
        assert events[-1][0] == "terminal"
        assert events[-1][1]["reason"] == "deadline"
        assert events[-1][1]["text"] is None


def test_overload_is_rejected_and_cancellation_still_works():
    runner = GatedRunner()
    engine = live_engine(runner, max_active=1, max_waiting=1)
    with serving(engine) as base, ThreadPoolExecutor(2) as pool:
        payload = {"input_ids": [3], "max_new_tokens": 2}
        first = pool.submit(httpx.post, f"{base}/v1/generate", json=payload)
        assert runner.entered.wait(5)
        second = pool.submit(httpx.post, f"{base}/v1/generate", json=payload)
        eventually(lambda: len(engine._live) == 2)
        rejected = httpx.post(f"{base}/v1/generate", json=payload)
        assert rejected.status_code == 503
        assert rejected.json()["error"]["code"] == "overloaded"
        waiting = next(reversed(engine._live))
        assert engine.cancel(waiting)
        runner.release.set()
        assert first.result().status_code == 200
        assert second.result().status_code == 503


async def test_stalled_reader_is_dropped_without_blocking_the_engine():
    engine = live_engine(PacedRunner(0.001), max_output_events=4)
    engine.start()
    transport = Transport(engine, TokenizerPool(StubTokenizer(), ServerConfig()), ServerConfig(send_timeout_s=0.3))
    principal = Principal("default", 1)
    transport.acquire(principal)
    handle = engine.submit(request([3], 32, now=time.monotonic(), timeout=30))
    stalled = asyncio.Event()

    async def send(message):
        if message["type"] == "http.response.body":
            stalled.set()
            await asyncio.Event().wait()

    async def receive():
        await asyncio.Event().wait()

    stream_task = asyncio.create_task(EventStream(transport, handle, principal)({}, receive, send))
    await stalled.wait()
    other = engine.submit(request([4], 20, now=time.monotonic(), timeout=30))
    received = 0
    terminal = None
    while terminal is None:
        await asyncio.sleep(0.001)
        events, terminal = other.drain()
        received += len(events)
    assert received == 20
    with pytest.raises(TimeoutError):
        await stream_task
    assert engine.pool.stats().credits == 0
    transport.acquire(principal)
    engine.shutdown()


def test_keys_scope_quota_and_authorization():
    runner = GatedRunner()
    keys = (ApiKey(name="alpha", key_env="ALPHA", max_concurrent=1), ApiKey(name="beta", key_env="BETA"))
    config = ServerConfig(api_keys=keys)
    environ = {"ALPHA": "one", "BETA": "two"}
    payload = {"input_ids": [3], "max_new_tokens": 1}
    with serving(live_engine(runner), config, environ=environ) as base, ThreadPoolExecutor(2) as pool:
        url = f"{base}/v1/generate"
        alpha, beta = ({"Authorization": f"Bearer {key}"} for key in ("one", "two"))
        assert httpx.post(url, json=payload).status_code == 401
        assert httpx.post(url, json=payload, headers={"Authorization": "Bearer three"}).status_code == 401
        assert httpx.get(f"{base}/metrics").status_code == 401
        held = pool.submit(httpx.post, url, json=payload, headers=alpha)
        assert runner.entered.wait(5)
        assert httpx.post(url, json=payload, headers=alpha).status_code == 429
        other = pool.submit(httpx.post, url, json=payload, headers=beta)
        time.sleep(0.1)
        runner.release.set()
        assert held.result().status_code == other.result().status_code == 200


def test_missing_key_material_fails_startup():
    config = ServerConfig(api_keys=(ApiKey(name="alpha", key_env="ALPHA"),))
    with pytest.raises(ValueError, match="ALPHA"), serving(live_engine(), config, environ={}):
        pass


def test_tokenizer_timeout_is_bounded():
    with serving(live_engine(), ServerConfig(tokenizer_timeout_s=0.1)) as base:
        response = httpx.post(f"{base}/v1/generate", json={"prompt": "slow"})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "tokenizer_timeout"


def test_engine_failure_ends_streams_and_requests_exit():
    runner = PacedRunner(0.01)
    engine = live_engine(runner)
    failures = []

    def explode(plan):
        if plan.step_id == 4:
            raise RuntimeError("device lost")

    runner.before = explode
    with serving(engine, on_failure=lambda: failures.append(1)) as base:
        events = stream(base, {"input_ids": [3], "max_new_tokens": 20})
        assert [name for name, _ in events] == ["token"] * 3 + ["terminal"]
        assert events[-1][1]["error_code"] == "engine_failed"
        assert httpx.get(f"{base}/healthz").status_code == 503
        assert httpx.get(f"{base}/readyz").status_code == 503
        assert httpx.post(f"{base}/v1/generate", json={"input_ids": [3]}).status_code == 503
        eventually(lambda: failures == [1])


def test_shutdown_drains_running_requests(tmp_path):
    engine = live_engine(PacedRunner(0.01), trace_steps=100)
    trace = tmp_path / "trace.jsonl"
    with ThreadPoolExecutor(1) as pool:
        with serving(engine, ServerConfig(trace_path=trace)) as base:
            pending = pool.submit(stream, base, {"input_ids": [3], "max_new_tokens": 30})
            eventually(lambda: engine.scheduler.active_count == 1)
        assert pending.result()[-1][1]["reason"] == "completed_length"
    assert engine.health().state == "stopped"
    records = [json.loads(line) for line in trace.read_text().splitlines()]
    assert sum(record["sampled_tokens"] for record in records) == 30
