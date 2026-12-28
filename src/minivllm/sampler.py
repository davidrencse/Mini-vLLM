from __future__ import annotations

import hashlib
from collections.abc import Sequence

import torch
from torch import Tensor

from minivllm.types import NONFINITE_TOKEN, SamplingParams

CANDIDATES = 1024
COVERAGE_MARGIN = 1e-4  # absorbs float32 rounding in the coverage sum


def uniform(seed: int, output_index: int) -> float:
    digest = hashlib.blake2b(
        seed.to_bytes(8, "little") + output_index.to_bytes(8, "little"), digest_size=8, person=b"minivllm-rng"
    ).digest()
    return (int.from_bytes(digest, "little") >> 11) * 2.0**-53


def greedy(logits: Tensor) -> Tensor:
    """Lowest-index argmax per row, or NONFINITE_TOKEN if the row holds any NaN or infinity."""
    highest, tokens = logits.max(-1)
    # max propagates NaN and exposes +inf; amin exposes -inf. Two reductions, no vocabulary-sized temporaries.
    finite = torch.isfinite(highest) & torch.isfinite(logits.amin(-1))
    return torch.where(finite, tokens, NONFINITE_TOKEN)


def nucleus(logits: Tensor, temperature: Tensor, top_p: Tensor, draws: Tensor) -> Tensor:
    """Sample from the smallest set of most likely tokens whose mass reaches `top_p`, ties by lowest id.

    Sorting the vocabulary dominates sampling, so rows whose nucleus provably lies within the CANDIDATES most
    likely tokens sort only those. The rest, such as every row with top_p = 1, sort everything.
    """
    probabilities = (logits.float() / temperature.unsqueeze(-1)).softmax(-1)
    if logits.shape[-1] <= CANDIDATES:
        return _draw(*_descending(probabilities), top_p, draws)
    ids = probabilities.topk(CANDIDATES, dim=-1, sorted=False).indices.sort(-1).values
    kept, order = _descending(probabilities.gather(-1, ids))
    # Tokens tied with the last candidate may be missing, so only strictly likelier ones count as covered.
    covered = (kept * (kept > kept[..., -1:])).sum(-1)
    tokens = _draw(kept, ids.gather(-1, order), top_p, draws)
    short = (covered < top_p + COVERAGE_MARGIN).nonzero().squeeze(-1)
    if len(short):
        full = _draw(*_descending(probabilities[short]), top_p[short], draws[short])
        tokens = tokens.index_copy(0, short, full)
    return tokens


def _descending(probabilities: Tensor) -> tuple[Tensor, Tensor]:
    ordered, order = torch.sort(probabilities, dim=-1, descending=True, stable=True)
    return ordered, order


def _draw(probabilities: Tensor, ids: Tensor, top_p: Tensor, draws: Tensor) -> Tensor:
    preceding = probabilities.cumsum(-1) - probabilities
    keep = preceding < top_p.unsqueeze(-1)
    keep[..., 0] = True
    cumulative = (probabilities * keep).cumsum(-1)
    targets = draws.unsqueeze(-1) * cumulative[..., -1:]
    picked = (cumulative <= targets).sum(-1, keepdim=True)
    picked = torch.minimum(picked, keep.sum(-1, keepdim=True) - 1)
    return ids.gather(-1, picked).squeeze(-1)


def sample(
    logits: Tensor,
    params: Sequence[SamplingParams],
    output_indices: Sequence[int],
    argmax: Tensor | None = None,
) -> Tensor:
    """Sample one token per row; `argmax` is greedy(logits) if the caller already has it."""
    tokens = greedy(logits) if argmax is None else argmax
    stochastic = [index for index, item in enumerate(params) if not item.greedy]
    if stochastic:
        device = logits.device
        rows = torch.tensor(stochastic, device=device)
        chosen = [params[index] for index in stochastic]
        draws = [uniform(params[index].seed, output_indices[index]) for index in stochastic]
        drawn = nucleus(
            logits[rows],
            torch.tensor([item.temperature for item in chosen], dtype=torch.float32, device=device),
            torch.tensor([item.top_p for item in chosen], dtype=torch.float32, device=device),
            torch.tensor(draws, dtype=torch.float32, device=device),
        )
        flagged = tokens[rows] == NONFINITE_TOKEN
        tokens = tokens.index_copy(0, rows, torch.where(flagged, NONFINITE_TOKEN, drawn))
    return tokens
