"""Gemini audio transcription and image transcription adapters."""

import base64
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    from ..contract.llm_cache import cached
except ImportError:
    from contract.llm_cache import cached
from .nlu import NLUError
from .usage import record
from .nlu_backends import GEMINI_MODEL
from .chinese import to_traditional


def media_to_text(path: str, kind: str) -> str:
    """Transcribe audio or copy visible image text, preserving the source language."""
    if kind not in {"audio", "image"}:
        raise NLUError("不支援的媒體類型")
    file_path = Path(path)
    if not file_path.is_file():
        raise NLUError("找不到媒體檔案")
    digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
    if kind == "audio" and os.getenv("MEDIA_BACKEND", "gemini") == "local":
        try:
            from .local_asr import transcribe, MODEL_DEFAULT
        except ImportError:
            from local_asr import transcribe, MODEL_DEFAULT
        model = os.getenv("ASR_LOCAL_MODEL", MODEL_DEFAULT)
        started = perf_counter()
        result = cached(["asr", model, digest], lambda: transcribe(path))
        record("transformers", model, result.get("usage", {}), elapsed=perf_counter() - started,
               audio_seconds=result.get("audio_seconds", 0.0))
        return to_traditional(result["content"])
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise NLUError("請設定 GEMINI_API_KEY 才能辨識語音或照片")
    model = os.getenv("GEMINI_MEDIA_MODEL", GEMINI_MODEL)
    mime = "audio/mp4" if kind == "audio" else "image/jpeg"
    instruction = ("請逐字轉錄這段語音中的繁體中文。只輸出聽到的文字，不要回答內容。"
                   if kind == "audio" else
                   "請逐行抄下圖片上看得到的文字，保留名字與飲料描述。只輸出抄錄文字，不要整理成表格或 JSON。")
    started = perf_counter()
    result = cached(["media", model, kind, digest],
                    lambda: _call_gemini(key, model, mime, instruction, file_path))
    if isinstance(result, str):
        result = {"content": result, "usage": {}}
    record("gemini", model, result.get("usage", {}), elapsed=perf_counter() - started)
    return to_traditional(result["content"])


def _call_gemini(key, model, mime, instruction, file_path):
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent?key={key}")
    payload = {
        "system_instruction": {"parts": [{"text": instruction}]},
        "contents": [{"parts": [
            {"inline_data": {"mime_type": mime,
                             "data": base64.b64encode(file_path.read_bytes()).decode("ascii")}}
        ]}],
        "generationConfig": {"temperature": 0},
    }
    request = Request(url, json.dumps(payload).encode("utf-8"),
                      {"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(request, timeout=8) as response:
            data = json.load(response)
        result = "".join(part.get("text", "") for part in
                         data["candidates"][0]["content"]["parts"]).strip()
        if not result:
            raise NLUError("媒體模型沒有辨識出文字")
        usage = data.get("usageMetadata") or {}
        return {"content": result, "usage": {
            "prompt_tokens": usage.get("promptTokenCount", 0),
            "completion_tokens": usage.get("candidatesTokenCount", 0),
            "total_tokens": usage.get("totalTokenCount", 0),
        }}
    except NLUError:
        raise
    except HTTPError as exc:
        raise NLUError(f"媒體模型請求失敗（HTTP {exc.code}）") from exc
    except (URLError, TimeoutError) as exc:
        raise NLUError("媒體模型連線失敗或逾時") from exc
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise NLUError("媒體模型回應格式錯誤") from exc
