"""Build an evidence-linked L5 comparison from two score.py JSON reports."""

import argparse
import json
from pathlib import Path


def load(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def orders(report):
    return sum(int(row.get("qty", 0) or 0)
               for log in report.get("logs", []) for row in log.get("table", []))


def model_usage(report, prefix):
    rows = [row for name, row in report.get("usage", {}).get("models", {}).items()
            if name.startswith(prefix)]
    return {key: sum(row.get(key, 0) or 0 for row in rows)
            for key in ("requests", "input_tokens", "output_tokens", "audio_seconds", "elapsed_seconds")}


def api_cost(report, order_count):
    cloud = model_usage(report, "gemini:")
    rates = report.get("usage", {}).get("rates_usd_per_million_tokens", {})
    if not order_count or rates.get("input") is None or rates.get("output") is None:
        return None
    total = (cloud["input_tokens"] * rates["input"] +
             cloud["output_tokens"] * rates["output"]) / 1_000_000
    return total * 1000 / order_count


def fmt(value, places=2):
    return "尚未量測" if value is None else f"{value:.{places}f}"


def metrics(label, path, report):
    if report is None:
        return [label, "尚未量測", "尚未量測", "尚未量測", "尚未量測", "尚未量測", "尚未量測", path]
    totals = report.get("totals", {})
    counts = totals.get("counts", {})
    logs = report.get("logs", [])
    skipped = sum(len(log.get("skipped", [])) for log in logs)
    event_count = sum(int(log.get("events", 0) or 0) for log in logs)
    latency_mean = (sum(float(log.get("latency_mean", 0) or 0) * int(log.get("done", 0) or 0)
                        for log in logs) / max(1, sum(int(log.get("done", 0) or 0) for log in logs)))
    latency_max = max((float(log.get("latency_max", 0) or 0) for log in logs), default=0.0)
    usage = report.get("usage", {})
    model_prefix = "gemini:" if label == "雲端 API" else "transformers:"
    used = model_usage(report, model_prefix)
    cloud_media = model_usage(report, "gemini:") if label == "自架模型" else None
    order_count = orders(report)
    cost = None
    if label == "雲端 API" and not skipped:
        cost = api_cost(report, order_count)
    elif label == "自架模型" and not skipped:
        rate = usage.get("gpu_hourly_usd")
        if order_count and rate is not None:
            cost = (used["elapsed_seconds"] / 3600 * rate * 1000 / order_count
                    + (api_cost(report, order_count) or 0))
    counts_text = ", ".join(f"{key} {value}" for key, value in counts.items()) or "尚未量測"
    src = f"`{path}`; cache={report.get('cache', '?')}"
    accuracy = totals.get("cell_accuracy")
    accuracy_text = f"{accuracy * 100:.1f}%" if accuracy is not None else "尚未量測"
    if skipped:
        accuracy_text += f"（不完整，跳過 {skipped} 則）"
    latency_text = ("重播未量測" if report.get("cache") == "replay" else
                    f"{fmt(latency_mean if event_count else None)} / "
                    f"{fmt(latency_max if event_count else None)} 秒")
    return [label, accuracy_text,
            counts_text, f"R {fmt(totals.get('recall'))} / P {fmt(totals.get('precision'))}",
            latency_text,
            (fmt(cost, 4) if cost is not None else
             ("不完整評分，不提供估算" if skipped else
             (f"API 部分 {fmt(api_cost(report, order_count), 4)} + GPU 尚未量測"
              if label == "自架模型" and api_cost(report, order_count) is not None
              else "尚未量測（需 GPU 單價或訂單數）"))),
            f"{used['input_tokens']:,} in / {used['output_tokens']:,} out tokens; "
            f"{fmt(used['audio_seconds'])} audio 秒; "
            + (f"Gemini OCR {cloud_media['input_tokens']:,}/{cloud_media['output_tokens']:,} tokens; "
               if cloud_media and cloud_media["requests"] else "")
            + f"GPU {report.get('vram_gb') or '尚未量測'} GB", src]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cloud_report")
    parser.add_argument("local_report")
    parser.add_argument("--output", default="reports/L5-memo.md")
    args = parser.parse_args()
    reports = [("雲端 API", args.cloud_report, load(args.cloud_report)),
               ("自架模型", args.local_report, load(args.local_report))]
    headers = ["版本", "格子正確率", "格子分類計數", "追問 recall / precision",
               "延遲平均 / 最慢", "每 1,000 杯估算成本 (USD)", "用量與 GPU", "數據來源"]
    rows = [metrics(label, path, report) for label, path, report in reports]
    lines = ["# L5 決策備忘錄", "",
             "以下只引用 score.py 報告；尚未執行的資料標為尚未量測。成本按報告 token 數、配置單價與實際杯數換算。",
             "Gemini 單價使用報告附註的標準付費層清單價；免費層、折扣或不同模型要用帳單校正。",
             "自架 GPU 成本只計模型推論秒數，不含下載／載入；沒有 GPU 單價時不估算。", "",
             "| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |"
                 for row in rows)
    lines += ["", "## 決定", "", "尚待團隊根據這兩份實測報告與個資處理方式填寫結論。", ""]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
