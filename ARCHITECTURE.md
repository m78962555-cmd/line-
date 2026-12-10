# Order bot architecture

`server.py` is the LINE adapter. It verifies webhook signatures, translates LINE
events to `contract.Event`, keeps one in-memory state per group, calls `bot.py`,
and returns `Reply` values through LINE's reply API. `/table` exports the
contract rows as JSON.

`bot.py` is the contract boundary used by both `score.py` and `server.py`.
`engine.py` coordinates event de-duplication, message interpretation, order
state transitions and close summaries. `order_book.py` enforces ownership,
validates operations, maps items to `menu.json`, and computes prices through
`pricing.py`. `state.py` holds one group's orders and seen event IDs.

`adapters/nlu.py` validates structured operations from the text interpreter;
`adapters/nlu_backends.py` selects Gemini, an OpenAI-compatible local service,
or a lazy 4-bit Transformers model. All model calls pass through
`contract.llm_cache`. `adapters/menu_match.py` is an optional second-stage
multilingual embedding matcher, after exact aliases and conservative fuzzy
matching.

Audio and image files are downloaded by the LINE adapter. Audio can use Gemini
or a lazy local faster-whisper model; image transcription uses Gemini. The
transcription output returns to the same NLU and core path. Taiwanese OpenCC
normalization is applied before parsing and replying.

State is held in memory and is lost when the server restarts. Score reports
include aggregate token/audio usage, model inference time, and peak GPU memory.
`reports/build_memo.py` turns cloud and local reports into a comparison; it
leaves any unmeasured field blank rather than inventing a result.
