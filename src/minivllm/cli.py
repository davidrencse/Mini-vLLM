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

    service = build_service(config)
    if args.prompt is not None:
        prompts = [service.tokenizer.encode(text) for text in args.prompt]
    else:
        prompts = [tuple(int(part) for part in text.split(",")) for text in args.input_ids]
    sampling = SamplingParams(args.temperature, args.top_p, args.seed)
    try:
        completions = generate(service.engine, prompts, args.max_new_tokens, sampling)
    finally:
        service.engine.shutdown()
    for completion in completions:
        record = {
            "text": service.tokenizer.decode(completion.token_ids),
            "token_ids": completion.token_ids,
            "reason": completion.reason.value,
        }
        print(json.dumps(record, ensure_ascii=False))
    return 0 if all(completion.reason.successful for completion in completions) else 1


def _supervise(config: ServiceConfig, args: argparse.Namespace) -> int:
    from minivllm.supervisor import Supervisor

    command = [sys.executable, "-m", "minivllm", "serve", "--config", str(args.config)]
    for key, value in args.overrides:
        command += ["--set", f"{key}={json.dumps(value)}"]
    host = f"[{config.server.host}]" if ":" in config.server.host else config.server.host
    if host == "0.0.0.0":
        host = "127.0.0.1"
    supervisor = Supervisor(command, f"http://{host}:{config.server.port}", config.supervisor)
    supervisor.install_signal_handlers()
    return supervisor.run()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        config = ServiceConfig.load(args.config, dict(args.overrides))
        if args.command == "generate":
            return _generate(config, args)
        if args.command == "supervise":
            return _supervise(config, args)
        from minivllm.server import serve

        return serve(config)
    except (MiniVLLMError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
