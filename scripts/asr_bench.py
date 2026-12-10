"""語音轉文字評估（第 3 人的共同交付：語音延遲與資源用量 → L5 備忘錄）。

對開發集每個音檔轉文字，和 gold 的 media_text 比：字錯率（CER）、品項有沒有對到、每則秒數、GPU 記憶體。
結果寫到 reports/asr_<backend>.json。

    python -X utf8 scripts/asr_bench.py --backend gemini                 # 筆電（要 GEMINI_API_KEY）
    python -X utf8 scripts/asr_bench.py --backend whisper                # Colab T4
    python -X utf8 scripts/asr_bench.py --backend whisper --cache record # 順便錄進 llm_cache.jsonl 給 CI
"""
import argparse
import json
import os
import pathlib
import platform
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:  # 讀 repo 最上層的 .env（GEMINI_API_KEY 等）；Colab 的金鑰已經在環境變數裡，不會被蓋掉
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from adapters import asr  # noqa: E402
from adapters.menu_match import MenuMatcher  # noqa: E402

DEV = ROOT / "phase2" / "dev"


def cer(ref: str, hyp: str) -> float:
    """字錯率：編輯距離 ÷ 標準答案字數（去掉標點空白再比）。"""
    strip = lambda s: "".join(c for c in s if c.isalnum())  # noqa: E731
    r, h = strip(ref), strip(hyp)
    d = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hc in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rc != hc))
    return d[len(h)] / max(1, len(r))


def gpu_peak_gb():
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except Exception:
        pass
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default=os.environ.get("ASR_BACKEND", "gemini"))
    p.add_argument("--cache", default="off", choices=["off", "record", "replay"])
    args = p.parse_args()
    os.environ["ASR_BACKEND"] = args.backend
    os.environ["ORDER_BOT_LLM_CACHE"] = args.cache
    os.environ.setdefault("ORDER_BOT_LLM_CACHE_FILE", str(ROOT / "llm_cache.jsonl"))

    menu = MenuMatcher()
    rows = []
    for gold_path in sorted(DEV.glob("gold*.json")):
        chat = gold_path.name.replace("gold", "chat").replace(".json", ".jsonl")
        events = [json.loads(x) for x in (DEV / chat).read_text(encoding="utf-8").splitlines() if x.strip()]
        gold = json.loads(gold_path.read_text(encoding="utf-8")).get("media_text", {})
        for ev in events:
            if ev["type"] != "audio":
                continue
            ref = gold.get(ev["id"], "")
            t0 = time.perf_counter()
            try:
                hyp, err = asr.transcribe(str(DEV / ev["file"])), None
            except Exception as e:  # noqa: BLE001
                hyp, err = "", f"{type(e).__name__}: {e}"
            sec = time.perf_counter() - t0
            want = [x[0] for x in menu.find_items(ref)]
            got = [x[0] for x in menu.find_items(hyp)]
            rows.append({"chat": chat, "event": ev["id"], "ref": ref, "hyp": hyp, "error": err,
                         "cer": round(cer(ref, hyp), 3), "items_ok": err is None and want == got,
                         "size_ok": menu.parse_size(ref) == menu.parse_size(hyp),
                         "sugar_ok": menu.parse_sugar(ref) == menu.parse_sugar(hyp),
                         "ice_ok": menu.parse_ice(ref) == menu.parse_ice(hyp),
                         "seconds": round(sec, 2)})
            mark = "✓" if rows[-1]["items_ok"] and not err else "✗"
            print(f"{mark} {chat} {ev['id']}  {sec:5.2f}s  CER {rows[-1]['cer']:.2f}\n   標準：{ref}\n   轉出：{hyp or err}")

    n = max(1, len(rows))
    secs = sorted(r["seconds"] for r in rows)
    summary = {
        "backend": args.backend,
        "model": getattr(asr.get_asr(), "model", None) or getattr(asr.get_asr(), "size", None),
        "files": len(rows),
        "mean_cer": round(sum(r["cer"] for r in rows) / n, 3),
        "items_ok": sum(r["items_ok"] for r in rows),
        "all_fields_ok": sum(r["items_ok"] and r["size_ok"] and r["sugar_ok"] and r["ice_ok"] for r in rows),
        "mean_seconds": round(sum(secs) / n, 2),
        "max_seconds": secs[-1] if secs else None,
        "first_call_seconds": rows[0]["seconds"] if rows else None,   # 含載入模型
        "gpu_peak_gb": gpu_peak_gb(),
        "machine": platform.platform(),
    }
    summary["errors"] = sum(r["error"] is not None for r in rows)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if summary["errors"]:
        print(f"⚠ {summary['errors']} 則出錯（看上面的 ✗）：這份報告的數字不能用在備忘錄。")
    out = ROOT / "reports" / f"asr_{args.backend}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"寫到 {out}")


if __name__ == "__main__":
    main()
