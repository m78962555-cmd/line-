# 架構（第 0 週交，之後改要開 PR）

> 範本：每一節都要填。寫給「下禮拜才加入的組員」看：看完就知道東西在哪、怎麼接。

## 1. 模組圖

<!-- 畫出：輸入接頭（LINE webhook、score.py 重播…）→ 核心 handle() → 你們的 port → 零件（雲端 LLM、自架 LLM、ASR…）。
     可以用 Mermaid，GitHub 會畫出來： -->
```mermaid
flowchart LR
  LINE[LINE webhook 接頭] --> core[核心 handle]
  replay[score.py 重播] --> core
  core --> nlu[NLU port] --> cloud[雲端 LLM 零件]
  nlu --> local[自架 LLM 零件]
  core --> menu[菜單比對 port]
  core --> asr[ASR port]
```

## 2. 誰負責哪個模組

| 模組 | 檔案 | 負責人 | 備援 |
|---|---|---|---|
| 核心＋狀態 | `core/` | | |
| NLU（雲端、自架） | `adapters/nlu_*.py` | | |
| 菜單比對、ASR、照片 | `adapters/` | | |
| LINE 接頭、評估、L5 | `server.py`、`reports/` | | |

## 3. 一則訊息走過哪些地方

<!-- 用「Ben：珍奶」走一遍：哪個函式收到、呼叫哪個 port、state 怎麼變、回了哪一則 Reply（kind 是什麼）。 -->

## 4. 你們自己定的介面（ports）

<!-- 每個 port：函式簽名、輸入一個例子、輸出一個例子。和 ports.py 的 docstring 一致。 -->

### 文字理解

用 `adapters.nlu_backends.nlu_from_env(menu)` 建立文字解析器，呼叫
`parse(text, speaker=None, orders=(), candidates=()) -> NLUResult`。文字可來自 LINE 或語音轉錄。
`speaker` 是發話者顯示名稱，供解析「我的」等指代。
`OrderContext` 由核心提供，包含短訂單參照 `ref`、顯示名稱、飲料與狀態，供模型解析跟單、改單與補答。
`Candidate` 由菜單比對提供，每筆有品項 ID 與名稱。

例如輸入「珍奶」、候選 `Candidate("CH02", "珍珠奶茶")`，可回傳
`Operation(action="add", item_text="珍奶", item_id="CH02")`。核心用訊息發送者作為預設點餐人，
對缺少的大小、甜度、冰塊發出追問。模型未選到候選時保留 `item_text`，交由菜單模組比對或回報缺品。
改單與補答僅套用有值的欄位。未指名的跟單由核心選擇最近一杯。

核心套用操作前仍需驗證發送者權限、菜單、結單狀態與事件去重，並自行計價。
遇到 `NLUError` 可由核心回請使用者重述，保留原訂單。重播快取缺記錄時，
讓 `CacheMiss` 傳給評分器。`NLUResult.usage` 保留服務提供的 token 用量，
L5 實測以快取關閉模式執行。

雲端文字模型設定為 `gemini-3.5-flash-lite`，讀取 `GEMINI_API_KEY`。
自架比較以 `NLU_BACKEND=local` 接相容的 Chat Completions 服務，設定
`NLU_LOCAL_URL` 與 `NLU_LOCAL_MODEL`。傳給雲端的訊息與訂單摘要可能含姓名，
核心串接時需決定遮罩方式。快取使用開發集等可分享資料錄製。

## 5. 設定和金鑰

<!-- 哪些值從 .env 讀；.env.example 在哪；金鑰放 Colab Secrets／GitHub Secrets 的哪個名字。 -->

## 6. 部署

<!-- 伺服器放哪裡（Colab T4＋tunnel／筆電／免費雲端主機／分離部署）、為什麼；測試時段誰開機。 -->
