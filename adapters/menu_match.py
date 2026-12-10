"""菜單比對零件（第 3 人）：把人講的飲料名稱、大小、甜度、冰塊，對到 menu.json 的正式值。

規則（phase2-requirements.md L2）：完全一樣 → 別名 → 正規化 → 相近字 →（之後可接 embedding／LLM 從前幾名挑）。
**不准發明品項**：對不到就回 status="not_found"，讓核心追問「菜單沒有，要換什麼？」。

只用標準函式庫，CI 不用裝任何東西。

用法：
    from adapters.menu_match import MenuMatcher
    m = MenuMatcher()                       # 讀 repo 最上層的 menu.json
    m.match_item("四級春青茶")              # -> ItemMatch(item_id="TE03", status="fuzzy", ...)
    m.match_item("美式咖啡").status         # -> "not_found"
    m.parse_sugar("三分糖")                 # -> "微糖"
    m.parse_ice("冰塊少一點")               # -> "少冰"
    m.parse_size("大杯")                    # -> "L"
    m.find_items("我要一杯大杯的黃金烏龍，半糖，少冰")   # 掃整句（語音轉出來的文字）
"""
from __future__ import annotations

import json
import pathlib
import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Optional

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MENU = ROOT / "menu.json"

# ── 菜單之外補充的別名（口語、簡稱）。只能指向「確定是同一杯」的品項 ─────────────
EXTRA_ALIASES = {
    "CH02": ["珍珠奶", "珍珠奶茶"],
    "CH03": ["波霸奶"],
    "TE03": ["四季青", "四季春茶"],
    "TE07": ["梅之綠", "梅子綠茶"],
    "TE09": ["八冰綠茶"],
    "TE10": ["養樂多綠茶", "多多綠茶"],
    "FR04": ["檸檬養樂多綠"],
    "LA01": ["紅茶那堤", "紅茶latte"],
}

# ── 錯字、同音字、語音轉錯：先把這些字換成菜單用的字，再比對 ─────────────────
# 只放「換了不會變成另一個品項」的字。
CHAR_FIX = {
    "級": "季", "記": "季", "繼": "季", "寄": "季",   # 四級春 → 四季春
    "淳": "春", "純": "春",
    "鳥": "烏", "隆": "龍", "籠": "龍", "聾": "龍",   # 烏隆 → 烏龍
    "緑": "綠", "绿": "綠",                            # 簡體、異體
    "親": "青",
    "馬": "瑪",
    "鉄": "鐵", "铁": "鐵",
    "面": "麵", "麪": "麵",
    "橘": "桔",
    "寧": "檸", "柠": "檸", "蒙": "檬",
    "皇": "黃", "黄": "黃",
    "爸": "霸",
    "红": "紅", "龙": "龍", "乌": "烏", "养": "養", "乐": "樂",
}

# 數字的各種寫法 → 菜單用的阿拉伯數字（8冰綠）
NUM_FIX = {"八": "8", "８": "8", "捌": "8"}

# 注音文、語助詞：不影響點單，比對前拿掉（「珍奶ㄉ」「去冰ㄛ」）
BOPOMOFO = re.compile(r"[㄀-ㄯㆠ-ㆿ]")
NOISE = re.compile(r"[\s，。、！？!?,.~～…:：;；「」『』()（）\[\]【】🙏🥵🧋]+")
FILLER_SUFFIX = ("好了", "就好", "的", "喔", "哦", "啦", "囉", "唷", "呢", "吧", "了")   # 長的先比
FILLER_PREFIX = ("我要", "我想要", "要", "一杯", "來一杯", "給我")

# 接在品項名稱後面就會變成另一杯的字（「烏龍」+「綠」= 菜單沒有的烏龍綠）
FLAVOR_TAIL = set("紅綠青茶奶汁")

# ── 大小、甜度、冰塊：說法 → menu.json 的正式值。長的放前面，先比對 ───────────
SIZE_WORDS = [
    ("大杯", "L"), ("大的", "L"), ("大", "L"), ("L", "L"),
    ("中杯", "M"), ("中的", "M"), ("中", "M"), ("M", "M"),
]

SUGAR_WORDS = [
    ("不要太甜", "不要太甜"),
    ("全糖", "全糖"), ("正常糖", "全糖"), ("正常甜", "全糖"), ("甜度正常", "全糖"), ("糖正常", "全糖"),
    ("十分糖", "全糖"), ("10分糖", "全糖"),
    ("少糖", "少糖"), ("七分糖", "少糖"), ("7分糖", "少糖"), ("八分糖", "少糖"), ("8分糖", "少糖"),
    ("半糖", "半糖"), ("五分糖", "半糖"), ("5分糖", "半糖"), ("一半糖", "半糖"),
    ("微糖", "微糖"), ("三分糖", "微糖"), ("3分糖", "微糖"), ("二分糖", "微糖"), ("2分糖", "微糖"),
    ("一分糖", "微糖"), ("1分糖", "微糖"),
    ("無糖", "無糖"), ("不加糖", "無糖"), ("不要糖", "無糖"), ("零糖", "無糖"), ("0分糖", "無糖"),
]

ICE_WORDS = [
    ("正常冰", "正常冰"), ("冰塊正常", "正常冰"), ("冰正常", "正常冰"),
    ("少冰", "少冰"), ("冰塊少一點", "少冰"), ("冰少一點", "少冰"), ("少一點冰", "少冰"),
    ("微冰", "微冰"), ("一點點冰", "微冰"), ("冰塊一點點", "微冰"),
    ("去冰", "去冰"), ("不要冰", "去冰"), ("不加冰", "去冰"), ("冰塊去掉", "去冰"),
    ("常溫", "常溫"),
    ("溫的", "溫"), ("溫", "溫"),
    ("熱的", "熱"), ("熱飲", "熱"), ("熱", "熱"),
]


@dataclass
class ItemMatch:
    """一個飲料名稱比對的結果。

    status：
      "exact"     名稱完全一樣
      "alias"     菜單或補充別名
      "fuzzy"     錯字、同音字修正後對到（只在很確定時給）
      "ambiguous" 有幾個接近的，不敢決定：item_id=None，candidates 給核心或 LLM 挑
      "not_found" 菜單沒有：item_id=None，核心要告訴他沒有、請他換
    """
    query: str
    item_id: Optional[str]
    name: Optional[str]
    status: str
    score: float = 0.0
    candidates: list = field(default_factory=list)   # [(item_id, name, score), ...] 由高到低

    @property
    def ok(self) -> bool:
        return self.item_id is not None


def _nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "")


def normalize(text: str) -> str:
    """比對用的正規化：全形轉半形、去空白標點、去注音、統一錯字和數字。"""
    t = _nfkc(text)
    t = BOPOMOFO.sub("", t)
    t = NOISE.sub("", t)
    t = t.replace("の", "之")
    t = "".join(NUM_FIX.get(c, c) for c in t)
    t = "".join(CHAR_FIX.get(c, c) for c in t)
    return t.lower()


def _strip_fillers(t: str) -> str:
    changed = True
    while changed and t:
        changed = False
        for p in FILLER_PREFIX:
            if t.startswith(p) and len(t) > len(p):
                t, changed = t[len(p):], True
        for s in FILLER_SUFFIX:
            if t.endswith(s) and len(t) > len(s):
                t, changed = t[: -len(s)], True
    return t


def _first_word(text: str, table) -> Optional[str]:
    t = _nfkc(text)
    for word, value in table:
        if word in t:
            return value
    return None


class MenuMatcher:
    def __init__(self, menu_path: str | pathlib.Path | None = None):
        path = pathlib.Path(menu_path) if menu_path else DEFAULT_MENU
        self.menu = json.loads(path.read_text(encoding="utf-8"))
        self.items = {it["id"]: it for it in self.menu["items"]}
        self.sugar_levels = list(self.menu["sugar_levels"])
        self.ice_levels = list(self.menu["ice_levels"])
        self.sizes = list(self.menu["size_names"])

        # 正式名稱、別名 → id。正規化後的字串當 key。
        self._exact: dict[str, str] = {}
        self._alias: dict[str, str] = {}
        for it in self.menu["items"]:
            self._exact[normalize(it["name"])] = it["id"]
        for it in self.menu["items"]:
            for a in it.get("aliases", []) + EXTRA_ALIASES.get(it["id"], []):
                k = normalize(a)
                if k and k not in self._exact:      # 正式名稱優先（例：「紅茶」別名不能蓋掉別的正式名稱）
                    self._alias.setdefault(k, it["id"])
        self._menu_chars = set("".join(self._exact) + "".join(self._alias))
        # 掃整句時用：所有名稱由長到短，長的先比（「冰淇淋紅茶」先於「紅茶」）
        self._all_names = sorted(
            [(k, v) for k, v in {**self._alias, **self._exact}.items()],
            key=lambda kv: -len(kv[0]),
        )

    # ── 品項 ────────────────────────────────────────────────────────────
    def name_of(self, item_id: str) -> str:
        return self.items[item_id]["name"]

    def price(self, item_id: str, size: str, qty: int = 1) -> Optional[int]:
        """單價 × 杯數。大小不知道就回 None（契約：大小不知道，金額留空）。"""
        if size is None:
            return None
        return self.items[item_id]["sizes"][size] * qty

    def match_item(self, query: str, top_k: int = 5) -> ItemMatch:
        """一個飲料名稱（NLU 抽出來的那一段）→ 菜單的 id。"""
        q = _strip_fillers(normalize(query))
        if not q:
            return ItemMatch(query, None, None, "not_found")

        if q in self._exact:
            iid = self._exact[q]
            return ItemMatch(query, iid, self.name_of(iid), "exact", 1.0)
        if q in self._alias:
            iid = self._alias[q]
            return ItemMatch(query, iid, self.name_of(iid), "alias", 1.0)

        cands = self.candidates(q, top_k=top_k, normalized=True)
        if not cands:
            return ItemMatch(query, None, None, "not_found")

        best_id, best_name, best_score = cands[0]
        second = cands[1][2] if len(cands) > 1 else 0.0
        if self._is_typo(q, best_id) and best_score - second >= 0.08:
            return ItemMatch(query, best_id, best_name, "fuzzy", best_score, cands)
        if best_score >= 0.6:
            return ItemMatch(query, None, None, "ambiguous", best_score, cands)
        return ItemMatch(query, None, None, "not_found", best_score, cands)

    def candidates(self, query: str, top_k: int = 5, normalized: bool = False) -> list:
        """前幾名候選 [(item_id, name, score)]：給 embedding／LLM「從前幾名挑」用。"""
        q = query if normalized else _strip_fillers(normalize(query))
        best: dict[str, float] = {}
        for key, iid in self._all_names:
            s = SequenceMatcher(None, q, key).ratio()
            if s > best.get(iid, 0.0):
                best[iid] = s
        ranked = sorted(best.items(), key=lambda kv: -kv[1])[:top_k]
        return [(iid, self.name_of(iid), round(s, 3)) for iid, s in ranked if s >= 0.4]

    def _is_typo(self, q: str, item_id: str) -> bool:
        """很確定只是打錯字：和某個名稱等長、只差 1 個字（長名稱最多差 2 個）。

        刻意很嚴：「烏龍綠」和「烏龍」只差一個字，但多了一個字就是另一杯飲料，不能對。
        """
        it = self.items[item_id]
        for name in [it["name"], *it.get("aliases", []), *EXTRA_ALIASES.get(item_id, [])]:
            k = normalize(name)
            if len(k) != len(q) or len(k) < 3:
                continue
            wrong = [a for a, b in zip(q, k) if a != b]
            # 打錯的字若本身就是菜單用字（「烏龍綠」的綠 vs「烏龍茶」的茶），那是另一杯飲料，不是錯字
            if any(c in self._menu_chars for c in wrong):
                continue
            if len(wrong) <= (2 if len(k) >= 6 else 1):
                return True
        return False

    def find_items(self, text: str) -> list:
        """在整句話裡找出提到的菜單品項（給語音轉出來的整句用）。

        回傳 [(item_id, name, 原句中的位置)]，依出現順序。長的名稱先比，比到的位置不再重複比。
        """
        t = normalize(text)
        taken = [False] * len(t)
        found = []
        for key, iid in self._all_names:
            start = 0
            while True:
                i = t.find(key, start)
                if i < 0:
                    break
                nxt = t[i + len(key)] if i + len(key) < len(t) else ""
                # 後面還接著口味字（「烏龍綠」的綠）→ 是菜單上沒有的另一杯，不算比到「烏龍」
                if nxt and nxt in FLAVOR_TAIL:
                    start = i + 1
                    continue
                if not any(taken[i:i + len(key)]):
                    for j in range(i, i + len(key)):
                        taken[j] = True
                    found.append((iid, self.name_of(iid), i))
                start = i + 1
        return sorted(found, key=lambda x: x[2])

    # ── 和第 2 人 NLU（adapters/nlu.py）的銜接 ─────────────────────────────
    def message_candidates(self, text: str, top_k: int = 8) -> list:
        """一整則訊息 → 給 NLU 的候選品項 [(item_id, name)]：模型只能從這裡挑 item_id。

        先放整句直接比到的品項（最可靠），再把訊息切成小段、各自找相近的補上，
        讓「烏龍綠」這種菜單沒有的也看得到「黃金烏龍」，由模型判斷「相近但不同 → 不給 item_id」。
        """
        out: dict[str, str] = {}
        for iid, name, _pos in self.find_items(text):
            out.setdefault(iid, name)
        t = normalize(text)
        for word, _v in SIZE_WORDS + SUGAR_WORDS + ICE_WORDS:
            if len(word) >= 2:
                t = t.replace(normalize(word), " ")
        for chunk in re.split(r"[\s,，、。+]+|跟|和|還有|都", t):
            chunk = _strip_fillers(chunk)
            if len(chunk) < 2:
                continue
            for iid, name, score in self.candidates(chunk, top_k=3, normalized=True):
                if score >= 0.5:
                    out.setdefault(iid, name)
        return list(out.items())[:top_k]

    def nlu_candidates(self, text: str, top_k: int = 8) -> tuple:
        """同上，直接回 adapters.nlu.Candidate，可以原樣傳進 TextNLU.parse(candidates=...)。"""
        from adapters.nlu import Candidate   # 函式裡才 import：菜單比對本身不依賴 NLU

        return tuple(Candidate(iid, name) for iid, name in self.message_candidates(text, top_k))

    def resolve(self, item_text: Optional[str], item_id: Optional[str] = None) -> ItemMatch:
        """NLU 回來的 add/update 操作 → 最後用哪個品項。

        - 模型給了 item_id（已被 nlu.py 檢查過在候選裡）→ 直接用。
        - 沒給 → 用 item_text 自己比；還是對不到 → status="not_found"，核心要回「菜單沒有，請換一杯」(kind="clarify")。
        """
        if item_id and item_id in self.items:
            return ItemMatch(item_text or "", item_id, self.name_of(item_id), "llm", 1.0)
        return self.match_item(item_text or "")

    # ── 大小、甜度、冰塊 ────────────────────────────────────────────────
    def parse_size(self, text: str) -> Optional[str]:
        """「大杯」→ "L"；沒講 → None（不准猜）。"""
        t = _nfkc(text)
        for word, value in SIZE_WORDS:
            if len(word) == 1 and word.isascii():
                if re.search(rf"(?<![A-Za-z]){word}(?![A-Za-z])", t):
                    return value
            elif word in ("大", "中"):
                # 單一個字只在單獨出現（前後是空白、標點或句首尾）時才算，避免「大家」「中午」「開會中」
                if re.search(rf"(^|[\s,，、。]){word}([\s,，、。]|$)", t):
                    return value
            elif word in t:
                return value
        return None

    def parse_sugar(self, text: str) -> Optional[str]:
        """「三分糖」→ "微糖"；沒講 → None。"""
        v = _first_word(text, SUGAR_WORDS)
        return v if v in self.sugar_levels else None

    def parse_ice(self, text: str) -> Optional[str]:
        """「冰塊少一點」→ "少冰"；「熱的」→ "熱"；沒講 → None。"""
        t = _nfkc(text)
        for word, value in ICE_WORDS:
            if word in ("熱", "溫"):
                # 單一個字要像選項一樣單獨出現（「中杯 半糖 熱」），「今天好熱」不算
                if not re.search(rf"(^|[\s,，、。糖杯]){word}([\s,，、。!！]|$)", t):
                    continue
            elif word not in t:
                continue
            return value if value in self.ice_levels else None
        return None


_default: Optional[MenuMatcher] = None


def default_matcher() -> MenuMatcher:
    """整個程式共用一份（menu.json 只讀一次）。"""
    global _default
    if _default is None:
        _default = MenuMatcher()
    return _default
