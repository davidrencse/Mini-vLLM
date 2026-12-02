from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from minivllm.config import BackendName, ModelGeometry, read_json
from minivllm.model.qwen2 import Qwen2Model, load_state


def pytest_collection_modifyitems(items):
    available = torch.cuda.is_available() and "MINIVLLM_MODEL" in os.environ
    for item in items:
        if "tests/gpu/" in item.path.as_posix():
            item.add_marker(pytest.mark.gpu)
            if not available:
                item.add_marker(pytest.mark.skip(reason="requires CUDA and MINIVLLM_MODEL"))


@pytest.fixture(scope="session")
def checkpoint():
    return Path(os.environ["MINIVLLM_MODEL"])


@pytest.fixture(scope="session")
def model(checkpoint):
    device = torch.device("cuda:0")
    geometry = ModelGeometry.from_hf(read_json(checkpoint / "config.json"))
    state = load_state(checkpoint / "model.safetensors", device)
    return Qwen2Model(geometry, state, 2048, torch.bfloat16, device)


@pytest.fixture(scope="session")
def reference(checkpoint):
    from transformers import AutoModelForCausalLM

    loaded = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa")
    return loaded.to("cuda:0").eval()


@pytest.fixture(params=[BackendName.REFERENCE, BackendName.PAGED])
def backend(request):
    return request.param
