"""Lazy local Whisper transcription for Colab GPU runs."""

import os
from pathlib import Path
from time import perf_counter

from .nlu import NLUError

_MODEL = None
_MODEL_ID = None
MODEL_DEFAULT = "small"


def transcribe(path):
    global _MODEL, _MODEL_ID
    model_id = os.getenv("ASR_LOCAL_MODEL", MODEL_DEFAULT)
    started = perf_counter()
    if _MODEL is None or model_id != _MODEL_ID:
        try:
            import torch
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise NLUError("本機語音辨識需要 requirements-local.txt") from exc
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute = "float16" if device == "cuda" else "int8"
        try:
            _MODEL = WhisperModel(model_id, device=device, compute_type=compute)
            _MODEL_ID = model_id
        except Exception as exc:
            raise NLUError("載入本機語音辨識模型失敗") from exc
    try:
        segments, info = _MODEL.transcribe(
            str(Path(path)), language="zh", beam_size=3,
            condition_on_previous_text=False, vad_filter=True)
        text = "".join(segment.text for segment in segments).strip()
        try:
            from opencc import OpenCC
            text = OpenCC("s2twp").convert(text)
        except ImportError:
            pass
        if not text:
            raise NLUError("本機語音模型沒有辨識出文字")
        elapsed = perf_counter() - started
        return {"content": text, "audio_seconds": float(getattr(info, "duration", 0.0)),
                "usage": {"latency_seconds": elapsed}}
    except NLUError:
        raise
    except Exception as exc:
        raise NLUError("本機語音轉錄失敗") from exc
