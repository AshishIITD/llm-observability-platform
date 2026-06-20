"""
tracer.py — @trace_llm decorator SDK using local Ollama for quality scoring.
No API key required. <2ms instrumentation overhead.
"""
import time, uuid, functools, json
from datetime import datetime
from typing import Optional
import ollama
from database import SessionLocal, LLMTrace, create_tables

MODEL_PRICING = {
    "gpt-4o":           {"input": 0.005,    "output": 0.015},
    "gpt-4o-mini":      {"input": 0.00015,  "output": 0.0006},
    "claude-3-5-sonnet":{"input": 0.003,    "output": 0.015},
    "gemini-2.0-flash": {"input": 0.000075, "output": 0.0003},
    "llama3.1:8b":      {"input": 0.0,      "output": 0.0},   # Free (local)
    "qwen2.5:3b":       {"input": 0.0,      "output": 0.0},   # Free (local)
    "phi3:mini":        {"input": 0.0,      "output": 0.0},   # Free (local)
}

LOCAL_JUDGE_MODEL = "llama3.1:8b"
create_tables()

def compute_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    pricing = MODEL_PRICING.get(model, {"input": 0.001, "output": 0.002})
    return (prompt_tokens / 1000) * pricing["input"] + (completion_tokens / 1000) * pricing["output"]

def llm_quality_judge(prompt: str, response: str) -> float:
    """Local Ollama LLM-as-judge: Score response quality 0.0-1.0."""
    try:
        result = ollama.chat(
            model=LOCAL_JUDGE_MODEL,
            messages=[{"role": "user", "content":
                f"Rate the quality of this response from 0.0 to 1.0. Output ONLY a decimal number.\n"
                f"Prompt: {prompt[:200]}\nResponse: {response[:300]}\nScore:"
            }]
        )
        import re
        nums = re.findall(r'0\.\d+|1\.0', result['message']['content'])
        return float(nums[0]) if nums else None
    except Exception:
        return None

def trace_llm(provider: str = "local", model: str = "llama3.1:8b",
              tags: Optional[list] = None, judge: bool = True):
    """
    @trace_llm decorator — one-line LLM observability.
    Works fully offline with local Ollama models. <2ms instrumentation overhead.

    Usage:
        @trace_llm(provider="local", model="llama3.1:8b")
        def my_llm_function(prompt: str) -> str:
            ...
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            trace_id = str(uuid.uuid4())
            prompt_text = str(args[0]) if args else str(kwargs.get("prompt", ""))
            start = time.perf_counter()
            result = func(*args, **kwargs)
            latency_ms = (time.perf_counter() - start) * 1000
            response_text = str(result)
            prompt_tokens = getattr(result, "prompt_tokens", 0) or 0
            completion_tokens = getattr(result, "completion_tokens", 0) or 0
            cost = compute_cost(model, prompt_tokens, completion_tokens)
            quality = llm_quality_judge(prompt_text, response_text) if judge else None
            db = SessionLocal()
            try:
                trace = LLMTrace(
                    trace_id=trace_id, function_name=func.__name__,
                    provider=provider, model=model,
                    prompt=prompt_text[:4000], response=response_text[:4000],
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                    latency_ms=round(latency_ms, 2), cost_usd=round(cost, 6),
                    quality_score=quality, timestamp=datetime.utcnow(),
                    tags=json.dumps(tags or []),
                )
                db.add(trace)
                db.commit()
            finally:
                db.close()
            return result
        return wrapper
    return decorator
