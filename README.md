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

### Request flow

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant E as Engine thread
    participant G as GPU
    C->>A: POST /v1/generate
    A->>A: Authenticate, validate, tokenize
    A->>E: submit
    alt queue full
        E-->>A: rejected
        A-->>C: 503
    else accepted
        A-->>C: 200 and SSE headers
        loop each iteration
            E->>E: Admit, plan, allocate pages
            E->>G: Launch one step
            G-->>E: Completion fence and sampled IDs
            E->>E: Commit KV length, check stop
            E-->>A: Token event
            A-->>C: event: token
        end
        E-->>A: Terminal event
        A-->>C: event: terminal
    end
```

## System design

### Design decisions

| Decision | Rationale | Trade-off |
|---|---|---|
| One engine thread owns all mutable state | No locks around allocation or scheduling | One step in flight at a time |
| Reserve worst-case credits, allocate pages lazily | Admitted requests can always finish | Large output caps limit concurrency |
| Decode first, then rotating prompt chunks | Protects streams that are already generating | Long prompts take several steps |
| Strict FIFO admission | Predictable; large requests are not starved | Head-of-line blocking |
| One append kernel for prefill and decode | Mixed batches need no partitioning | Forgoes a decode-specific kernel |
| Fail-stop on uncertain device state | Never emits output from a possibly corrupt cache | In-flight requests are lost on restart |

### Iteration scheduling

Each iteration schedules at most `T` new tokens (`step_token_budget`) over at most `A` sequences (`max_active`):

1. Apply arrivals, cancellations and deadlines.
2. Admit waiting requests in FIFO order while a slot and enough credits are available.
3. Give every decoding sequence one token.
4. Fill the remaining budget with prompt chunks of at most `max_prefill_chunk`, in persistent round-robin order.
5. Allocate pages, validate the plan, launch it and wait for its fence.
6. Commit lengths, publish tokens and retire finished sequences.

Configuration requires `T > A`, so decode traffic can never consume the whole budget and an admitted prompt always progresses within one rotation.

Two alternative policies exist for ablation: `fixed` locks batch membership until the cohort finishes, and `full_prefill` runs whole prompts in separate steps.

### Request states

```mermaid
stateDiagram-v2
    [*] --> Waiting: accepted
    Waiting --> Prefill: slot and credits reserved
    Prefill --> Prefill: prompt chunk
    Prefill --> Decode: first token sampled
    Decode --> Decode: next token
    Prefill --> Retiring: stop
    Decode --> Retiring: stop
    Retiring --> Terminal: pages and credits released
    Waiting --> Terminal: cancelled or expired
    Terminal --> [*]
```

A stop is an EOS token, the length limit, a cancellation, a deadline or an error. For a prompt of `P` tokens with `G` sampled tokens, a decoding sequence always has `P + G - 1` tokens in its cache: the newest token is sampled but not yet computed. The final token is never written to the cache.

### KV memory

Each layer has one preallocated key tensor and one value tensor of shape `[blocks, block_size, kv_heads, head_dim]`. A sequence's page table maps logical positions to physical blocks:

```text
page   = table[position // block_size]
slot   = page * block_size + position % block_size
```

For the pinned checkpoint (24 layers, 2 KV heads, head dimension 64, BF16):

| Quantity | Value |
|---|---:|
| Payload per token | 12 KiB |
| Payload per 16-token block | 192 KiB |
| Longest request (2,048 tokens) | 128 blocks, 24 MiB |
| Default pool (32 longest requests) | 4,096 blocks, 768 MiB |

On admission, a request reserves `ceil((P + max_new_tokens) / block_size)` **credits**. Physical **pages** are allocated only as tokens arrive. Because total credits never exceed the pool, every admitted sequence can grow to its limit, which rules out the deadlock where partially decoded sequences hold all pages and none can continue.

At startup the engine measures peak transient memory on worst-case batch shapes, sizes the pool from the memory actually free, then runs those shapes again against the real pool before accepting traffic.

### Prefix caching

When enabled, full prompt blocks are published after prefill and reused by later requests with exactly the same leading tokens.

- Lookup compares token blocks along a trie, so correctness does not depend on hashes.
- At least one prompt token is always recomputed, because a KV cache alone cannot produce the first logits.
- Unreferenced blocks are evicted least-recently-used first, and can always be reclaimed for new work.
- Reuse never crosses API keys.

### Guarantees

| Guaranteed | Not guaranteed |
|---|---|
| Exactly one terminal event per accepted request | Delivery after a client disconnects |
| No page is reused before the step using it completes | Interrupting a kernel that is already running |
| Admitted sequences can always obtain their pages | Bounded waiting time under sustained overload |
| Queues, mailboxes and metadata have fixed limits | Survival of in-flight requests across a restart |
| Same seed, backend and batch shapes give the same tokens | Bitwise equality across backends or batch shapes |

### Failure handling

| Event | Behavior |
|---|---|
| Client disconnects or cancels | Request stops at the next commit boundary; pages are released after the fence |
| Deadline passes | Same path, reported as `deadline` |
| Client reads too slowly | Request is cancelled; other requests are unaffected |
| Non-finite logits | Only the affected request fails |
| GPU error or broken invariant | Epoch is marked failed, all streams end with an error and the process exits |
| Worker hangs | Supervisor kills it, confirms exit and starts a new epoch |

## Getting started

### Requirements

- Linux or WSL2 for the paged backend
- An NVIDIA GPU with BF16 support and a driver compatible with CUDA 13.0
- [uv](https://docs.astral.sh/uv/) and a C++ compiler

FlashInfer compiles its kernel for this model on first use. The compiler toolchain is installed from Python wheels, so a system-wide CUDA installation is not needed.

### Installation

```bash
git clone https://github.com/davidrencse/Mini-vLLM.git
cd Mini-vLLM
uv sync --locked --extra paged
source .venv/bin/activate
eval "$(bash scripts/setup_toolchain.sh)"
python scripts/fetch_model.py
```

`fetch_model.py` downloads Qwen2.5-0.5B-Instruct at a pinned revision and verifies every file's SHA-256 digest.

### Generate offline

```bash
minivllm generate --config configs/qwen2.5-0.5b.yaml \
  --prompt "The capital of France is" --max-new-tokens 32
```

### Serve

```bash
minivllm serve --config configs/qwen2.5-0.5b.yaml

curl -N http://127.0.0.1:8000/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of France is", "max_new_tokens": 32, "stream": true}'
```

Use `minivllm supervise` in place of `serve` for automatic restarts.

## Configuration

Settings live in one validated YAML file. Any value can be overridden with `--set section.key=value`. Unknown keys are rejected.

| Setting | Default | Meaning |
|---|---:|---|
| `engine.max_context` | 2048 | Prompt plus output limit |
| `engine.max_output` | 256 | Largest accepted `max_new_tokens` |
| `engine.block_size` | 16 | Tokens per KV block |
| `engine.step_token_budget` | 256 | New tokens processed per iteration |
| `engine.max_active` | 32 | Concurrent admitted sequences |
| `engine.max_prefill_chunk` | 128 | Prompt tokens per sequence per iteration |
| `engine.policy` | `chunked` | `chunked`, `full_prefill` or `fixed` |
| `engine.backend` | `paged` | `paged` or `reference` |
| `engine.num_blocks` | auto | KV pool size |
| `engine.decode_graphs` | `true` | Replay decode-only steps as CUDA graphs (paged backend) |
| `engine.prefix_cache` | `false` | Reuse full prompt blocks |
| `engine.max_waiting` | 256 | Queue length before requests are rejected |
| `server.default_timeout_s` | 60 | Deadline when the request sets none |

The backend is never changed silently: if the paged kernel is unavailable, startup fails.

## HTTP API

| Endpoint | Purpose |
|---|---|
| `POST /v1/generate` | Generate, streaming or unary |
| `GET /healthz` | Liveness, epoch and engine state |
| `GET /readyz` | Readiness for traffic |
| `GET /metrics` | Prometheus metrics |

### Request

| Field | Type | Notes |
|---|---|---|
| `prompt` or `input_ids` | string or integer list | Exactly one is required |
| `max_new_tokens` | integer | Defaults to 64, or `max_output` if that is lower |
| `stream` | boolean | Defaults to `false` |
| `temperature` | number | `0` selects greedy decoding |
| `top_p` | number | Requires a positive temperature |
| `seed` | integer | Per-request random stream |
| `ignore_eos` | boolean | Intended for benchmarks |
| `timeout_s` | number | Relative deadline |

### Stream

```text
event: token
data: {"index":0,"token_id":12095}

event: terminal
data: {"request_id":"...","reason":"completed_length","error_code":null,"text":" Paris","usage":{...}}
```

Each sampled token produces exactly one `token` event, including EOS. Decoded text is sent only in the terminal event, because single tokens are not always valid Unicode.

### Errors

| Status | Cause |
|---:|---|
| 400 | Invalid field, token ID or context length |
| 401 | Missing or invalid API key |
| 408, 413 | Body too slow or too large |
| 429 | Per-key concurrency quota reached |
| 503 | Queue full, engine unavailable or request cancelled |
| 504 | Deadline reached before a unary response completed |

## Infrastructure and operations

### Deployment

```mermaid
flowchart LR
    U[Clients] --> I[TLS ingress]
    subgraph host [GPU host]
        subgraph container [Container]
            S[Supervisor] -->|spawn, probe, restart| W[Worker: API and engine]
        end
        W --> G[Dedicated GPU]
        W --> D[(Model weights, read-only)]
        W --> K[(Compiled kernel cache)]
    end
    I --> W
    P[Prometheus] -->|scrape /metrics| W
```

`deploy/` contains a non-root image and a Compose service. Fetch the model first, then:

```bash
MINIVLLM_API_KEY=change-me docker compose -f deploy/compose.yaml up --build
```

The container definition has not yet been exercised on a Docker host; the native installation is the tested path.

### Key metrics

| Metric | Use |
|---|---|
| `minivllm_ttft_seconds`, `minivllm_inter_token_seconds` | User-visible latency |
| `minivllm_queue_seconds`, `minivllm_waiting_requests` | Saturation |
| `minivllm_blocks{state}` | Free, live, idle and reserved KV blocks |
| `minivllm_tail_slots` | Internal fragmentation |
| `minivllm_step_decode_rows`, `minivllm_step_prefill_rows` | Batch composition |
| `minivllm_requests_finished_total{outcome}` | Completion and failure mix |
| `minivllm_prompt_tokens_reused_total` | Prefix-cache benefit |

Labels never contain request IDs or tenant names, and prompt content is never logged.

### Shutdown

On `SIGTERM` the server stops accepting connections, lets running requests finish within `server.drain_timeout_s`, cancels the rest and exits.

## Security

- Binds to loopback by default; any other address requires API keys.
- Keys are read from environment variables and compared in constant time.
- Request bodies, tokenizer work, queues and open connections are all bounded.
- Weights load only from `safetensors`, after checksum verification. No remote code is executed.
- TLS is expected to terminate at a trusted ingress.

Prefix caching is isolated by API key, but this is not a defense against every timing side channel on a shared GPU.

## Verification

Correctness is established before performance is discussed.

| Layer | Method |
|---|---|
| Model | Logits at every position compared with Hugging Face, across prompt lengths and chunk sizes |
| Attention | Both backends compared with an independent dense oracle, using permuted pages and poisoned unused slots |
| Allocator and scheduler | Property-based random traffic with invariants checked after every step |
| Server | Real sockets: disconnects, slow readers, overload, deadlines, quotas and engine failure |
| Recovery | Crashed and hung workers, tested with stand-ins and, manually, with the real server |
| Memory | Sustained load on the real model with allocation required to stay flat |

Results on the pinned checkpoint:

- **FP32:** agrees with Hugging Face within 0.001 on every logit tested.
- **BF16:** deviates no more than Hugging Face's own SDPA and eager implementations deviate from each other. Tolerances were calibrated from that comparison and then frozen.
- **Greedy decoding:** matches the reference, except where BF16 rounding decides between near-tied tokens.

## Performance

Measured on an NVIDIA GeForce RTX 3060 (8 GB) under WSL2, with Qwen2.5-0.5B-Instruct in BF16.

### Decode step time

Median duration of a decode-only iteration:

| Batch | Paged | Gather reference |
|---|---:|---:|
| 1 sequence, 64-token prompt | 5.4 ms | 15.2 ms |
| 32 sequences, 64-token prompts | 7.0 ms | 15.9 ms |
| 32 sequences, 1,536-token prompts | **9.8 ms** | 56.4 ms |

Paged step time grows modestly with history length, while the gather backend slows down sharply as it copies longer histories. Paged decode steps replay recorded CUDA graphs (`engine.decode_graphs`), so most of a step is GPU computation; the gather backend still launches every kernel from Python.

Reproduce with `python scripts/profile_engine.py --config configs/qwen2.5-0.5b.yaml`.

### Optimization results

Best of two interleaved rounds per version, random prompts, 128 output tokens for the first three rows and 64 for the last:

| Workload | Before | After | Speedup |
|---|---:|---:|---:|
| 1 sequence | 88 tok/s | 179 tok/s | 2.0x |
| 32 short prompts, default limits | 2,262 tok/s | 3,956 tok/s | 1.7x |
| 256 short prompts, throughput limits | 8,064 tok/s | 11,078 tok/s | 1.4x |
| 256 mixed prompts, throughput limits | 2,563 tok/s | 2,925 tok/s | 1.1x |

`configs/qwen2.5-0.5b-throughput.yaml` admits 256 sequences with a 2,048-token step budget. It raises throughput and shortens queueing, but lengthens the pauses that arriving prompts cause in running streams. Through the HTTP server, with the mixed workload at 32 requests/s and one 8-second window on a validation seed:

| Version and limits | Median TTFT | Median TPOT | p99 token gap | Output |
|---|---:|---:|---:|---:|
| Before, default | 1,083 ms | 17.9 ms | 25 ms | 1,482 tok/s |
| After, default | 537 ms | 15.2 ms | 22 ms | 1,769 tok/s |
| After, throughput | 79 ms | 24.3 ms | 92 ms | 1,999 tok/s |

Reproduce the offline numbers with `python -m scripts.bench_engine --config configs/qwen2.5-0.5b.yaml`.

### Serving evaluation

The load evaluation, covering batching and prefill policies, both attention backends and vLLM, is in progress. Results will be added when it completes.

### Methodology

- **Open-loop arrivals:** the request schedule does not slow down when the server does.
- **Goodput:** the rate of requests meeting TTFT, TPOT and end-to-end limits together. Failures and rejections count against it.
- **Frozen objectives:** limits were chosen on a validation seed, and results come from held-out seeds.
- **Paired design:** every variant receives identical requests; variant order is randomized and each run uses a fresh server.
- **Validity rule:** runs whose load generator falls behind schedule are discarded.

```bash
python -m benchmarks.run --experiment configs/experiments/evaluation.yaml \
  --model-path models/qwen2.5-0.5b-instruct --vllm /path/to/vllm --output results/evaluation
python -m benchmarks.report results/evaluation
```

## Development

```bash
uv sync --locked
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run pytest tests/unit tests/properties tests/integration
MINIVLLM_MODEL=models/qwen2.5-0.5b-instruct uv run --extra paged pytest tests/gpu
```

CI runs linting, strict type checks and the CPU suites. The GPU suite needs the checkpoint and a CUDA device.

### Repository layout

```text
src/minivllm/     engine, scheduler, cache, model, attention and server
tests/            unit, property, integration and GPU suites
benchmarks/       workloads, open-loop client, baselines and analysis
configs/          service configuration, model manifest and experiments
scripts/          model download, toolchain setup and profiling
deploy/           container image and Compose service
```

## Limitations

- One GPU, one process and one supported architecture (Qwen2).
- Evaluated on one small checkpoint and one consumer GPU; conclusions may not transfer to larger models.
- Worst-case credits limit concurrency when output caps are much larger than actual outputs.
- No quantization, speculative decoding, beam search, LoRA, multimodal input or KV swapping.
- The HTTP API is native and does not claim OpenAI compatibility.
- Restarting a worker loses its in-flight requests.

Possible extensions are incremental credits with recompute-based preemption, and an adapter for [LLM Inference Scheduler](https://github.com/davidrencse/LLM-Inference-Scheduler), a companion project that routes requests between replicas.

## Research foundation

| Work | Idea used here | Difference |
|---|---|---|
| Orca [1] | Iteration-level scheduling | Single GPU, no distributed execution |
| PagedAttention / vLLM [2] | Fixed-size, non-contiguous KV blocks | Conservative credits instead of preemption |
| Sarathi-Serve [3] | Chunked prefill mixed with decoding | Simple token budget with rotating prompts |
| FlashInfer [4] | Page-table-aware attention kernels | Used as a library; allocation is our own |
| FlashAttention [5] | IO-aware exact attention | Used through FlashInfer |
| DistServe [6] | Goodput under joint TTFT and TPOT objectives | Metric only; no disaggregation |
| GQA [7] | Fewer KV heads than query heads | Required by the model's cache layout |
| RoPE [8] | Rotary position embedding | Keys are cached after rotation |

### References

1. G.-I. Yu et al. **Orca: A Distributed Serving System for Transformer-Based Generative Models.** OSDI 2022. [USENIX](https://www.usenix.org/conference/osdi22/presentation/yu)
2. W. Kwon et al. **Efficient Memory Management for Large Language Model Serving with PagedAttention.** SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
3. A. Agrawal et al. **Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve.** OSDI 2024. [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)
4. Z. Ye et al. **FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving.** 2025. [arXiv:2501.01005](https://arxiv.org/abs/2501.01005)
5. T. Dao et al. **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.** NeurIPS 2022. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
6. Y. Zhong et al. **DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving.** OSDI 2024. [USENIX](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)
7. J. Ainslie et al. **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.** 2023. [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
8. J. Su et al. **RoFormer: Enhanced Transformer with Rotary Position Embedding.** 2021. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
9. Qwen Team. **Qwen2.5 Technical Report.** 2024. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115)

## License

Released under the [MIT License](LICENSE). Model weights are not distributed with this repository; Qwen2.5-0.5B-Instruct is licensed separately under Apache 2.0.
