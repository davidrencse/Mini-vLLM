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

