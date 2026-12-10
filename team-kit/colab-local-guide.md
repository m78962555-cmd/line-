# Run the self-hosted comparison on Colab T4

The Colab account, GPU session, GitHub push permission and LINE webhook are
external to this workspace. After these changes are pushed to the team's repo:

1. In Colab, select a T4 GPU runtime and clone the updated repository.
2. Install the local stack and the system audio decoder:

   ```bash
   !apt-get -qq update && apt-get -qq install -y ffmpeg
   !pip install -q -r requirements-local.txt
   ```

3. Set the model mode before starting either `score.py` or `server.py`:

   ```python
   import os
   os.environ["NLU_BACKEND"] = "transformers"
   os.environ["NLU_LOCAL_MODEL"] = "Qwen/Qwen2.5-3B-Instruct"
   os.environ["MEDIA_BACKEND"] = "local"
   os.environ["ASR_LOCAL_MODEL"] = "small"
   os.environ["MENU_MATCH_BACKEND"] = "embedding"
   ```

4. Run the local evaluation once in record mode, review the HTML, and save the
   JSON report under `reports/`. The first run downloads model weights. The
   local NLU and ASR cache keys include model IDs and prompt/file hashes.
5. Switch to `NLU_BACKEND=gemini`, `MEDIA_BACKEND=gemini` for the cloud run.
   Keep `GEMINI_API_KEY` in Colab Secrets. The same `score.py` records both
   runs' token/audio use, latency, score and GPU peak memory.
6. Generate `reports/L5-memo.md` with `reports/build_memo.py`. The script uses
   the report token totals and documented Gemini standard paid rates; it will
   leave GPU cost unmeasured until the team supplies its hourly rate.

The current launcher in `colab_launcher.ipynb` is the generic course starter.
Its `REPO` and branch must point to the repository after these files are pushed.
Do not train on `phase2/dev`; use a separate hand-checked dataset if performing
QLoRA.
