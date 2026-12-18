FROM ghcr.io/astral-sh/uv:0.11-python3.12-trixie-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock LICENSE README.md ./
RUN uv sync --locked --no-dev --extra paged --no-install-project
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY deploy/entrypoint.sh ./deploy/entrypoint.sh
RUN uv sync --locked --no-dev --extra paged --no-editable \
 && useradd --create-home --uid 10001 minivllm \
 && mkdir -p /cache \
 && chown minivllm /cache

ENV VIRTUAL_ENV=/app/.venv PATH=/app/.venv/bin:$PATH FLASHINFER_WORKSPACE_BASE=/cache
USER minivllm
VOLUME ["/cache"]
EXPOSE 8000
HEALTHCHECK --start-period=5m --interval=10s --timeout=3s CMD ["python", "-c", "import httpx; httpx.get('http://127.0.0.1:8000/readyz', timeout=2).raise_for_status()"]
ENTRYPOINT ["bash", "deploy/entrypoint.sh"]
CMD ["supervise", "--config", "configs/qwen2.5-0.5b.yaml", "--set", "server.host=0.0.0.0", "--set", "server.api_keys=[{\"name\": \"default\", \"key_env\": \"MINIVLLM_API_KEY\"}]"]
