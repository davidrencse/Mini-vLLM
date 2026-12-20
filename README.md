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
