# Evaluation reports

Save cloud and local runs here and commit the resulting JSON/HTML reports:

```powershell
$env:NLU_BACKEND = "gemini"
$env:MEDIA_BACKEND = "gemini"
python -X utf8 score.py --phase 2 --bot bot.py --cache record `
  --cache-file llm_cache.jsonl --report reports/cloud.json --html reports/cloud.html

$env:NLU_BACKEND = "transformers"
$env:MEDIA_BACKEND = "local"
$env:MENU_MATCH_BACKEND = "embedding"
python -X utf8 score.py --phase 2 --bot bot.py --cache record `
  --cache-file llm_cache-local.jsonl --report reports/local.json --html reports/local.html

python -X utf8 reports/build_memo.py reports/cloud.json reports/local.json `
  --output reports/L5-memo.md
```

The first local run downloads the selected model weights. Do not train on
`phase2/dev`; create and manually review a separate training set if fine-tuning.
`report.json` now includes model token usage, ASR duration, inference time and
peak GPU memory. The Gemini cost calculation uses the standard paid-tier list
price documented in the report; replace the two rate environment variables if
your billing tier or model differs. GPU cost remains blank until
`GPU_HOURLY_USD` is set. Replay runs are useful for repeatability but do not
represent a fresh bill.
