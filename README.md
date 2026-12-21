# Mini-vLLM

**A single-GPU LLM inference engine with continuous batching, paged KV memory and chunked prefill, built from first principles.**

[![CI](https://github.com/davidrencse/Mini-vLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/davidrencse/Mini-vLLM/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12.1-EE4C2C)
![CUDA](https://img.shields.io/badge/CUDA-13.0-76B900)
![Types](https://img.shields.io/badge/mypy-strict-2A6DB2)
![Lint](https://img.shields.io/badge/lint-ruff-D7FF64)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

Mini-vLLM implements the runtime inside one LLM serving replica: the iteration-level scheduler, block-based KV allocator, transformer forward pass, sampler, execution engine and streaming HTTP server. It does not wrap vLLM. Attention kernels come from [FlashInfer](https://github.com/flashinfer-ai/flashinfer); the page tables they read, and every decision about who runs when, belong to this project.

The project studies one question:

> Under identical model, hardware, workload and decoding configuration, how do iteration-level batching, block-based KV memory management and chunked prefill affect latency, usable cache capacity and SLO-constrained serving throughput?

| Area | Status |
|---|---|
| Model correctness | Verified against Hugging Face Transformers on the pinned checkpoint |
| Native paged attention | Working on CUDA through FlashInfer; no full-history gather |
| Serving, cancellation, recovery | Implemented; covered by integration and fault-injection tests |
| Prefix caching | Implemented; optional and off by default |
| Production readiness | Not production-hardened; see [Limitations](#limitations) |

## Contents

- [Motivation](#motivation)
- [Key features](#key-features)
- [System architecture](#system-architecture)
- [System design](#system-design)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [HTTP API](#http-api)
- [Infrastructure and operations](#infrastructure-and-operations)
- [Security](#security)
- [Verification](#verification)
- [Performance](#performance)
- [Development](#development)
- [Limitations](#limitations)
- [Research foundation](#research-foundation)
- [License](#license)

## Motivation

Autoregressive serving has three properties that make naive batching inefficient:

- **Requests finish at different times.** A batch with fixed membership keeps finished slots idle until its longest member completes.
- **KV memory grows one token at a time.** Contiguous worst-case buffers strand memory that short outputs never use.
- **Prefill and decode compete.** One long prompt processed in a single step stalls every stream that is already generating.

Mini-vLLM addresses each with a separate, independently switchable mechanism, so their effects can be measured rather than assumed.

## Key features

- **Iteration-level continuous batching:** requests join and leave between any two steps
- **Paged KV cache:** fixed-size blocks, lazy allocation and transactional worst-case credits that prevent growth deadlock
- **Chunked prefill:** decode-first scheduling with bounded, rotating prompt work
- **Native paged attention:** kernels read page tables directly; a gather backend is retained as a correctness reference
- **Prefix caching:** collision-free structural trie over immutable blocks, isolated by API key
- **Deterministic sampling:** greedy, temperature and top-p, with per-request randomness independent of batch composition
- **Streaming server:** SSE with backpressure, deadlines, cancellation and bounded buffers
- **Fail-stop recovery:** a supervisor restarts crashed or hung workers under a new epoch
- **Reproducible benchmarks:** open-loop load, held-out seeds, joint-SLO goodput and a vLLM baseline

## System architecture

```mermaid
flowchart TD
    C[Clients] <-->|HTTP and SSE| A[API server: async event loop]
    A --> T[Bounded tokenizer pool]
    A -->|submit, cancel| Q[Bounded ingress queue]
    Q --> E[Engine thread: sole state owner]
    E --> S[Iteration scheduler]
    S --> K[Block pool and credit ledger]
    S -.-> X[Prefix cache]
    X -.-> K
    E --> B[Immutable step plan]
    B --> R[Model runner]
    R --> H[Attention backend]
    H <--> V[(Preallocated GPU KV pool)]
    K -.->|page IDs| B
    R --> P[Sampler]
    P -->|token IDs| E
    E --> O[Bounded per-request mailbox]
    O --> A
    E -.-> M[Prometheus metrics and step trace]
    W[Supervisor process] -.->|health probes, restart| A
```

The server is one process: an asyncio event loop for network traffic, and one engine thread that owns all sequence, allocator and GPU state. The supervisor runs as a separate process, so it can recover a worker that is hung as well as one that has exited.

### Components

| Component | Responsibility | Code |
|---|---|---|
| API | Authentication, validation, SSE, disconnects, quotas | `api.py` |
| Engine | Request lifecycle, commit boundary, failure handling | `engine.py` |
| Scheduler | Admission and iteration planning | `scheduler.py` |
| Batch builder | Plan construction, validation and page metadata | `batch.py` |
| Block pool | Block ownership, credits and step fence | `cache/pool.py` |
| Prefix cache | Exact-match reuse of full prompt blocks | `cache/prefix.py` |
| Model | Qwen2 decoder with strict weight mapping | `model/qwen2.py` |
| Runner | Device transfer, forward pass, completion fence | `model/runner.py` |
| Attention | Paged FlashInfer kernel and gather reference | `attention/` |
| Sampler | Greedy and nucleus sampling | `sampler.py` |
| Mailbox | Bounded token delivery between threads | `mailbox.py` |
| Supervisor | Liveness probes, restart and backoff | `supervisor.py` |
