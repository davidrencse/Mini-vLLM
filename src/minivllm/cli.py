from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from minivllm.config import ServiceConfig
from minivllm.errors import MiniVLLMError
from minivllm.types import SamplingParams


def _override(text: str) -> tuple[str, Any]:
    key, separator, value = text.partition("=")
    if not separator or not key:
        raise argparse.ArgumentTypeError("expected section.key=value")
    return key, yaml.safe_load(value)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="minivllm")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("serve", "run the HTTP server"),
        ("supervise", "run the HTTP server under a restarting watchdog"),
        ("generate", "generate completions offline"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--set", dest="overrides", type=_override, action="append", default=[])
        if name == "generate":
            source = command.add_mutually_exclusive_group(required=True)
            source.add_argument("--prompt", action="append")
            source.add_argument("--input-ids", action="append", help="comma separated token ids")
            command.add_argument("--max-new-tokens", type=int, default=64)
            command.add_argument("--temperature", type=float, default=0.0)
            command.add_argument("--top-p", type=float, default=1.0)
            command.add_argument("--seed", type=int, default=0)
    return parser


def _generate(config: ServiceConfig, args: argparse.Namespace) -> int:
    from minivllm.offline import generate
    from minivllm.runtime import build_service
