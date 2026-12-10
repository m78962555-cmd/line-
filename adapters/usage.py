"""Per-process model usage counters consumed by score.py and reports."""

from collections import defaultdict
from threading import Lock

_LOCK = Lock()
_ROWS = defaultdict(lambda: {
    "requests": 0, "input_tokens": 0, "output_tokens": 0,
    "audio_seconds": 0.0, "elapsed_seconds": 0.0,
})


def record(provider, model, usage=None, *, elapsed=0.0, audio_seconds=0.0):
    usage = usage or {}
    key = f"{provider}:{model}"
    with _LOCK:
        row = _ROWS[key]
        row["requests"] += 1
        row["input_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
        row["output_tokens"] += int(usage.get("completion_tokens", 0) or 0)
        row["audio_seconds"] += float(audio_seconds or 0)
        row["elapsed_seconds"] += float(elapsed or usage.get("latency_seconds", 0) or 0)


def snapshot():
    with _LOCK:
        return {"models": {key: dict(value) for key, value in sorted(_ROWS.items())},
                "rates_usd_per_million_tokens": {
                    "input": _float_env("GEMINI_INPUT_USD_PER_MILLION", 0.30),
                    "output": _float_env("GEMINI_OUTPUT_USD_PER_MILLION", 2.50),
                },
                "gemini_rate_basis": "standard paid tier list price, checked 2026-12-10",
                "gemini_pricing_url": "https://ai.google.dev/gemini-api/docs/pricing",
                "gpu_hourly_usd": _float_env("GPU_HOURLY_USD")}


def reset():
    with _LOCK:
        _ROWS.clear()


def _float_env(name, default=None):
    import os
    value = os.getenv(name)
    try:
        return float(value) if value else default
    except ValueError:
        return default
