"""ASR 零件的測試：不呼叫任何模型（CI 跑得動）。"""
import pathlib

import pytest

from adapters import asr
from contract import llm_cache

MEDIA = pathlib.Path(__file__).resolve().parent.parent / "phase2" / "dev" / "media"


def test_fake_asr_through_port():
    asr.set_asr(asr.FakeASR({"chat01_e05.m4a": "我要一杯大杯的黃金烏龍，半糖，少冰"}))
    try:
        assert asr.transcribe(str(MEDIA / "chat01_e05.m4a")) == "我要一杯大杯的黃金烏龍，半糖，少冰"
        assert asr.STATS[-1]["backend"] == "FakeASR"
    finally:
        asr.set_asr(None)


def test_postprocess_removes_simplified():
    assert asr.postprocess(" 我要一杯大杯的黄金乌龙，半糖，少冰 ") == "我要一杯大杯的黃金烏龍，半糖，少冰"


def test_prompt_lists_menu_words():
    p = asr.build_prompt()
    assert "黃金烏龍" in p and "四季春青茶" in p and "繁體" in p


@pytest.mark.parametrize("cls", [asr.GeminiASR, asr.WhisperASR])
def test_replay_never_calls_model(cls, tmp_path, monkeypatch):
    """CI 的 replay 模式：沒錄過就丟 CacheMiss，不會去呼叫模型（不用金鑰、不用 GPU）。"""
    monkeypatch.setenv("ORDER_BOT_LLM_CACHE", "replay")
    monkeypatch.setenv("ORDER_BOT_LLM_CACHE_FILE", str(tmp_path / "empty.jsonl"))
    backend = cls()
    monkeypatch.setattr(backend, "_call", lambda *a: pytest.fail("replay 模式不該呼叫模型"))
    with pytest.raises(llm_cache.CacheMiss):
        backend.transcribe(str(MEDIA / "chat01_e05.m4a"))


def test_record_then_replay(tmp_path, monkeypatch):
    path = str(MEDIA / "chat03_e20.m4a")
    monkeypatch.setenv("ORDER_BOT_LLM_CACHE_FILE", str(tmp_path / "c.jsonl"))
    backend = asr.GeminiASR(model="test-model")
    monkeypatch.setattr(backend, "_call", lambda *a: "我要一杯大杯的四季奶青，无糖，热的")
    monkeypatch.setenv("ORDER_BOT_LLM_CACHE", "record")
    assert backend.transcribe(path) == "我要一杯大杯的四季奶青，無糖，熱的"
    monkeypatch.setattr(backend, "_call", lambda *a: pytest.fail("錄過了不該再呼叫"))
    monkeypatch.setenv("ORDER_BOT_LLM_CACHE", "replay")
    assert backend.transcribe(path) == "我要一杯大杯的四季奶青，無糖，熱的"
