"""HTTP backends for Gemini and an OpenAI-compatible self-hosted model."""

import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .nlu import NLUError, TextNLU

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


def nlu_from_env(menu: dict) -> TextNLU:
    backend = os.getenv("NLU_BACKEND", "gemini")
    if backend == "gemini":
        endpoint, model = GEMINI_URL, GEMINI_MODEL
        key = os.getenv("GEMINI_API_KEY")
    elif backend == "local":
        endpoint = os.getenv("NLU_LOCAL_URL", "http://127.0.0.1:8001/v1/chat/completions")
        model = os.getenv("NLU_LOCAL_MODEL")
        key = os.getenv("NLU_LOCAL_API_KEY")
        if not model:
            raise NLUError("請設定 NLU_LOCAL_MODEL")
    elif backend == "transformers":
        from .local_transformers import complete
        endpoint = "in-process"
        model = os.getenv("NLU_LOCAL_MODEL", "Qwen/Qwen2.5-3B-Instruct")
        key = None
    else:
        raise NLUError("NLU_BACKEND 必須為 gemini、local 或 transformers")

    if backend != "transformers":
        def complete(instructions, payload):
            if backend == "gemini" and not key:
                raise NLUError("請設定 GEMINI_API_KEY")
            return _request(endpoint, model, key, instructions, payload, gemini=backend == "gemini")

    return TextNLU(
        f"{backend}:v1:{endpoint}:{model}", complete,
        sugar_levels=menu["sugar_levels"], ice_levels=menu["ice_levels"],
    )


def _request(endpoint, model, key, instructions, payload, *, gemini):
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": payload},
        ],
        "response_format": {"type": "json_object"},
    }
    if gemini:
        body["reasoning_effort"] = "minimal"
    else:
        body["temperature"] = 0
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = Request(endpoint, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                      headers=headers, method="POST")
    try:
        with urlopen(request, timeout=7) as response:
            data = json.load(response)
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        return {"content": content, "usage": {
            field: usage[field] for field in ("prompt_tokens", "completion_tokens", "total_tokens")
            if type(usage.get(field)) is int
        }}
    except HTTPError as exc:
        raise NLUError(f"文字模型請求失敗（HTTP {exc.code}）") from exc
    except (URLError, TimeoutError) as exc:
        raise NLUError("文字模型連線失敗或逾時") from exc
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise NLUError("文字模型回應格式錯誤") from exc
