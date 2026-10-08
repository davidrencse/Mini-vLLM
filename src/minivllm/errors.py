from __future__ import annotations


class MiniVLLMError(Exception):
    code = "internal_error"


class InvalidRequest(MiniVLLMError):
    code = "invalid_request"

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code


class Overloaded(MiniVLLMError):
    code = "overloaded"


class EngineUnavailable(MiniVLLMError):
    code = "engine_unavailable"


class EngineFailure(MiniVLLMError):
    code = "engine_failed"


class InvariantViolation(MiniVLLMError):
    code = "invariant_violation"


class CapacityError(MiniVLLMError):
    code = "capacity_exceeded"


class CapabilityError(MiniVLLMError):
    code = "backend_unsupported"


class ModelLoadError(MiniVLLMError):
    code = "model_load_failed"
