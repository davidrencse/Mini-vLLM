from __future__ import annotations

import uvicorn

from minivllm.api import create_app
from minivllm.config import ServiceConfig
from minivllm.runtime import build_service


def serve(config: ServiceConfig) -> int:
    service = build_service(config)
    failed = False

    def stop_after_failure() -> None:
        nonlocal failed
        failed = True
        server.should_exit = True

    app = create_app(
        service.engine, service.tokenizer, config.server, config.model.name, on_failure=stop_after_failure
    )
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=config.server.host,
            port=config.server.port,
            log_level="info",
            access_log=False,
            timeout_graceful_shutdown=max(1, round(config.server.drain_timeout_s)),
        )
    )
    server.run()
    return 1 if failed or not server.started else 0
