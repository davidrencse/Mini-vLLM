from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from minivllm.types import FinishReason, PoolStats, StepRecord

_LATENCY = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
_STEP = (0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.25, 1.0)
_ROWS = (0, 1, 2, 4, 8, 16, 32, 64, 128)


class Metrics:
    def __init__(self, backend: str, model: str) -> None:
        self.registry = CollectorRegistry()
        labels = {"backend": backend, "model": model}
        names = tuple(labels)

        def counter(name: str, text: str) -> Counter:
            return Counter(name, text, names, registry=self.registry).labels(**labels)

        def gauge(name: str, text: str) -> Gauge:
            return Gauge(name, text, names, registry=self.registry).labels(**labels)

        def histogram(name: str, text: str, buckets: tuple[float, ...]) -> Histogram:
            return Histogram(name, text, names, registry=self.registry, buckets=buckets).labels(**labels)

        self._finished = Counter(
            "minivllm_requests_finished", "Terminal requests", (*names, "outcome"), registry=self.registry
        )
        self._rejected = Counter(
            "minivllm_requests_rejected", "Rejected submissions", (*names, "code"), registry=self.registry
        )
        self._labels = labels
        self._accepted = counter("minivllm_requests_accepted", "Accepted requests")
        self._prompt = counter("minivllm_prompt_tokens_processed", "Prompt tokens executed")
        self._reused = counter("minivllm_prompt_tokens_reused", "Prompt tokens served from the prefix cache")
        self._admitted_prompt = counter("minivllm_prompt_tokens_admitted", "Prompt tokens of admitted requests")
        self._sampled = counter("minivllm_tokens_sampled", "Tokens sampled")
        self._steps = counter("minivllm_steps", "Engine iterations")
        self._waiting = gauge("minivllm_waiting_requests", "Requests waiting for admission")
        self._active = gauge("minivllm_active_requests", "Admitted requests")
        self._tail = gauge("minivllm_tail_slots", "Allocated but uncommitted KV slots")
        self._blocks = Gauge("minivllm_blocks", "KV blocks", (*names, "state"), registry=self.registry)
        self._evictions = gauge("minivllm_prefix_evictions", "Evicted prefix blocks")
        self._queue_time = histogram("minivllm_queue_seconds", "Time waiting for admission", _LATENCY)
        self._ttft = histogram("minivllm_ttft_seconds", "Receipt to first sampled token", _LATENCY)
        self._itl = histogram("minivllm_inter_token_seconds", "Engine inter-token latency", _STEP)
        self._e2e = histogram("minivllm_e2e_seconds", "Receipt to terminal state", _LATENCY)
        self._step_time = histogram("minivllm_step_seconds", "Iteration duration", _STEP)
        self._device_time = histogram("minivllm_step_device_seconds", "Device time per iteration", _STEP)
        self._decode_rows = histogram("minivllm_step_decode_rows", "Decode rows per iteration", _ROWS)
        self._prefill_rows = histogram("minivllm_step_prefill_rows", "Prefill rows per iteration", _ROWS)
