from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from tokenizers import Tokenizer as FastTokenizer

from minivllm.config import read_json
from minivllm.errors import ModelLoadError


class Tokenizer:
    def __init__(self, directory: Path) -> None:
        try:
            self._tokenizer = FastTokenizer.from_file(str(directory / "tokenizer.json"))
        except Exception as exc:
            raise ModelLoadError(f"cannot load tokenizer: {exc}") from exc

    def encode(self, text: str) -> tuple[int, ...]:
        return tuple(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def decode(self, token_ids: Sequence[int]) -> str:
        return str(self._tokenizer.decode(list(token_ids), skip_special_tokens=True))


def load_eos_ids(directory: Path, vocab_size: int) -> frozenset[int]:
    raw = read_json(directory / "generation_config.json").get("eos_token_id")
    values: list[int] = [raw] if isinstance(raw, int) else list(raw or [])
    if not values or not all(type(value) is int and 0 <= value < vocab_size for value in values):
        raise ModelLoadError("generation_config.json does not define valid eos_token_id values")
    return frozenset(values)
