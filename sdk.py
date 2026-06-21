"""
LLM Observability SDK.
Drop-in decorator that traces any LLM function call.

Usage:
    from sdk import trace_llm, LLMTracer

    # Decorator style
    @trace_llm(model="gpt-4o", tags=["production"])
    def my_openai_call(prompt: str) -> str:
        ...

    # Context manager style
    with LLMTracer(model="gpt-4o", prompt=prompt) as tracer:
        response = openai_client.chat.completions.create(...)
        tracer.set_response(response.choices[0].message.content)
        tracer.set_tokens(response.usage.prompt_tokens, response.usage.completion_tokens)
"""
import time
import functools
import os
from typing import Callable, Optional
import httpx
from pricing import calculate_cost, count_tokens
from loguru import logger

COLLECTOR_URL = os.getenv("OBSERVABILITY_COLLECTOR_URL", "http://localhost:8001")


def _send_trace(trace_data: dict):
    """Fire-and-forget trace submission."""
    try:
        with httpx.Client(timeout=2.0) as client:
            client.post(f"{COLLECTOR_URL}/traces", json=trace_data)
    except Exception as e:
        logger.debug(f"Trace submission failed (non-critical): {e}")


def trace_llm(
    model: str = "unknown",
    provider: str = "openai",
    tags: list[str] = None,
    session_id: str = None,
    user_id: str = None,
    app_name: str = None,
):
    """
    Decorator to trace an LLM function call.
    The decorated function must accept 'prompt' as first argument and return a string.
    """
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            prompt = args[0] if args else kwargs.get("prompt", "")
            system = kwargs.get("system", None)
            start = time.perf_counter()
            error = None
            response = ""
            try:
                response = fn(*args, **kwargs)
                return response
            except Exception as e:
                error = str(e)
                raise
            finally:
                latency_ms = (time.perf_counter() - start) * 1000
                p_tokens = count_tokens(prompt, model)
                c_tokens = count_tokens(response, model)
                cost = calculate_cost(model, p_tokens, c_tokens)
                _send_trace({
                    "model": model,
                    "provider": provider,
                    "prompt": prompt[:4000],
                    "system_prompt": system,
                    "response": response[:4000],
                    "latency_ms": round(latency_ms, 2),
                    "prompt_tokens": p_tokens,
                    "completion_tokens": c_tokens,
                    "total_tokens": p_tokens + c_tokens,
                    "cost_usd": cost,
                    "tags": tags or [],
                    "session_id": session_id or "default",
                    "user_id": user_id,
                    "app_name": app_name or fn.__name__,
                    "error": error,
                    "is_error": error is not None,
                })
        return wrapper
    return decorator


class LLMTracer:
    """
    Context manager for tracing LLM calls with manual control.

    with LLMTracer(model="gpt-4o", prompt=prompt, tags=["rag"]) as tracer:
        result = call_llm(prompt)
        tracer.set_response(result)
    """
    def __init__(self, model: str, prompt: str, provider: str = "openai",
                 tags: list[str] = None, session_id: str = None,
                 user_id: str = None, app_name: str = None):
        self.model = model
        self.prompt = prompt
        self.provider = provider
        self.tags = tags or []
        self.session_id = session_id or "default"
        self.user_id = user_id
        self.app_name = app_name
        self._response = ""
        self._prompt_tokens = None
        self._completion_tokens = None
        self._start = None

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def set_response(self, response: str):
        self._response = response

    def set_tokens(self, prompt_tokens: int, completion_tokens: int):
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens

    def __exit__(self, exc_type, exc_val, exc_tb):
        latency_ms = (time.perf_counter() - self._start) * 1000
        p_tokens = self._prompt_tokens or count_tokens(self.prompt, self.model)
        c_tokens = self._completion_tokens or count_tokens(self._response, self.model)
        cost = calculate_cost(self.model, p_tokens, c_tokens)
        _send_trace({
            "model": self.model,
            "provider": self.provider,
            "prompt": self.prompt[:4000],
            "response": self._response[:4000],
            "latency_ms": round(latency_ms, 2),
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "total_tokens": p_tokens + c_tokens,
            "cost_usd": cost,
            "tags": self.tags,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "app_name": self.app_name,
            "error": str(exc_val) if exc_val else None,
            "is_error": exc_type is not None,
        })
        return False  # Don't suppress exceptions
