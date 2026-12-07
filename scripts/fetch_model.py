from __future__ import annotations

import argparse
from pathlib import Path

import httpx

from minivllm.config import ModelManifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("configs/models/qwen2.5-0.5b-instruct.json"))
    parser.add_argument("--output", type=Path, default=Path("models/qwen2.5-0.5b-instruct"))
    args = parser.parse_args()
    manifest = ModelManifest.load(args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{manifest.repo}/resolve/{manifest.revision}"
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        for name in manifest.files:
            target = args.output / name
            if target.exists():
                continue
            partial = target.with_name(f"{name}.partial")
            with client.stream("GET", f"{base}/{name}") as response, partial.open("wb") as stream:
                response.raise_for_status()
                for chunk in response.iter_bytes(1 << 20):
                    stream.write(chunk)
            partial.replace(target)
            print(f"fetched {name}")
    manifest.verify(args.output)
    print(f"verified {manifest.repo}@{manifest.revision}")


if __name__ == "__main__":
    main()
