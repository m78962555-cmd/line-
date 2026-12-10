"""語音轉文字零件（第 3 人，L4／L7）。

port：transcribe(path: str) -> str
    輸入：音檔路徑（score.py 給絕對路徑；LINE 接頭下載後給暫存檔路徑），格式 m4a。
    輸出：繁體中文的一句話，例如 "我要一杯大杯的黃金烏龍，半糖，少冰"。
    轉出來的文字再丟回核心，和打字的訊息走一樣的流程（NLU → 菜單比對）。

三個零件，用環境變數 ASR_BACKEND 選（預設 gemini）：
    gemini   雲端（google-genai，金鑰 GEMINI_API_KEY）：L5 的「雲端」組
    whisper  自架（faster-whisper，Colab T4）：L7 的「自架」組
    fake     假零件：回固定文字，給單元測試、第 0 週讓 score.py 跑得完

每一次呼叫模型都用 contract.llm_cache.cached 包起來：key = ["asr", 模型, 提示詞版本, 檔案 sha256]，
CI 用 --cache replay 重播，不用金鑰、不用 GPU。

大套件（google-genai、faster-whisper、torch）都在函式裡面才 import：CI 和筆電不用裝也能 import 這個檔案。
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time
from typing import Callable, Optional

from contract.llm_cache import cached

ROOT = pathlib.Path(__file__).resolve().parent.parent

PROMPT_VERSION = "v1"   # 改了提示詞或後處理會影響結果時，加一：cache key 跟著換，記得重錄


# ── 給模型的提示：菜單名稱（讓它把「黃金烏龍」寫對，而不是「黃金屋龍」） ────────
def _menu_words() -> list[str]:
    menu = json.loads((ROOT / "menu.json").read_text(encoding="utf-8"))
    words = []
    for it in menu["items"]:
        words.append(it["name"])
        words.extend(it.get("aliases", []))
    words += menu["sugar_levels"] + menu["ice_levels"] + ["中杯", "大杯"]
    return list(dict.fromkeys(words))


def build_prompt() -> str:
    return (
        "這是一則台灣 LINE 群組裡點 50嵐 飲料的語音訊息。"
        "請逐字轉成繁體中文（台灣用字），不要翻譯、不要摘要、不要補上沒說的內容，只輸出轉出來的那一句話。"
        "可能出現的詞：" + "、".join(_menu_words())
    )


# ── 後處理：繁體、去掉頭尾空白 ─────────────────────────────────────────────
# 常見會冒出來的簡體字 → 繁體。完整轉換用 opencc（有裝就用），沒裝就用這張小表。
_S2T_SMALL = dict(zip(
    "这个们乌龙红绿黄热温无帮点试说对还样种柠养乐鲜麦铁两杂饮单换冻块该吗认识谢请边杯后过来",
    "這個們烏龍紅綠黃熱溫無幫點試說對還樣種檸養樂鮮麥鐵兩雜飲單換凍塊該嗎認識謝請邊杯後過來",
))


def to_traditional(text: str) -> str:
    try:
        import opencc  # type: ignore  # pip install opencc-python-reimplemented

        return opencc.OpenCC("s2twp").convert(text)
    except Exception:
        return "".join(_S2T_SMALL.get(c, c) for c in text)


def postprocess(text: str) -> str:
    t = (text or "").strip()   # 不做 NFKC：會把全形逗號變半形
    t = t.strip("「」\"'` \n")
    return to_traditional(t)


def file_sha256(path: str) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


# ── 零件 ───────────────────────────────────────────────────────────────────
class GeminiASR:
    """雲端：Gemini 直接聽音檔。"""

    def __init__(self, model: Optional[str] = None):
        self.model = model or os.environ.get("ASR_GEMINI_MODEL", "gemini-3.5-flash-lite")

    def _call(self, path: str, prompt: str) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        audio = types.Part.from_bytes(data=pathlib.Path(path).read_bytes(), mime_type="audio/mp4")
        resp = client.models.generate_content(
            model=self.model,
            contents=[prompt, audio],
            config=types.GenerateContentConfig(temperature=0),
        )
        return resp.text or ""

    def transcribe(self, path: str) -> str:
        prompt = build_prompt()
        key = ["asr", "gemini", self.model, PROMPT_VERSION, file_sha256(path)]
        return postprocess(cached(key, lambda: self._call(path, prompt)))


class WhisperASR:
    """自架：faster-whisper（CTranslate2）。T4 上用 float16；沒有 GPU 自動改用 CPU int8。

    模型第一次用到才載入（team-guide 第 4 節）。faster-whisper 內建 PyAV 解碼 m4a，不用另外裝 ffmpeg。
    """

    _model = None

    def __init__(self, size: Optional[str] = None):
        self.size = size or os.environ.get("ASR_WHISPER_MODEL", "large-v3-turbo")

    def _load(self):
        if WhisperASR._model is None:
            from faster_whisper import WhisperModel

            try:
                import torch

                cuda = torch.cuda.is_available()
            except Exception:
                cuda = False
            device, compute = ("cuda", "float16") if cuda else ("cpu", "int8")
            WhisperASR._model = WhisperModel(self.size, device=device, compute_type=compute)
        return WhisperASR._model

    def _call(self, path: str, prompt: str) -> str:
        segments, _info = self._load().transcribe(
            path,
            language="zh",
            initial_prompt=prompt,       # 繁體的提示 → 輸出比較會是繁體，也比較會寫對菜單名稱
            beam_size=5,
            vad_filter=True,
            temperature=0.0,
        )
        return "".join(s.text for s in segments)

    def transcribe(self, path: str) -> str:
        # Whisper 的 initial_prompt 有長度上限（約 224 token）：只放比較短的詞＋一句繁體示範
        prompt = "以下是繁體中文的飲料點單：我要一杯大杯的四季春青茶，半糖，少冰。" + "、".join(
            w for w in _menu_words() if len(w) <= 5
        )[:150]
        key = ["asr", "whisper", self.size, PROMPT_VERSION, file_sha256(path)]
        return postprocess(cached(key, lambda: self._call(path, prompt)))


class FakeASR:
    """假零件：不聽音檔，回固定文字（或依檔名查表）。只給測試和第 0 週用。"""

    def __init__(self, table: Optional[dict] = None, default: str = "我要一杯中杯的珍珠奶茶，半糖，少冰"):
        self.table = table or {}
        self.default = default

    def transcribe(self, path: str) -> str:
        return self.table.get(pathlib.Path(path).name, self.default)


# ── 給核心用的入口 ───────────────────────────────────────────────────────
_backend = None
STATS: list[dict] = []   # 每次轉文字的耗時，給 L5 備忘錄「語音延遲」用


def get_asr():
    global _backend
    if _backend is None:
        name = os.environ.get("ASR_BACKEND", "gemini").lower()
        _backend = {"gemini": GeminiASR, "whisper": WhisperASR, "fake": FakeASR}[name]()
    return _backend


def set_asr(backend) -> None:
    """測試或比較時換零件：set_asr(FakeASR(...))。"""
    global _backend
    _backend = backend


def transcribe(path: str) -> str:
    """port：音檔 → 繁體中文文字。失敗時丟例外，由核心決定怎麼回（例如請他打字）。"""
    t0 = time.perf_counter()
    text = get_asr().transcribe(path)
    STATS.append({"file": pathlib.Path(path).name, "seconds": round(time.perf_counter() - t0, 3),
                  "backend": type(get_asr()).__name__})
    return text
