"""Menu-backed pricing and validated item resolution."""

import json
import logging
import os
from difflib import SequenceMatcher
from pathlib import Path

try:
    from .adapters.nlu import Candidate
except ImportError:
    from adapters.nlu import Candidate


class MenuCatalog:
    def __init__(self, menu_path: str | Path):
        self.menu = json.loads(Path(menu_path).read_text(encoding="utf-8"))
        self.items = {item["id"]: item for item in self.menu["items"]}
        self.candidates = tuple(Candidate(item["id"], item["name"]) for item in self.menu["items"])
        self.by_name = {}
        for item in self.menu["items"]:
            for name in [item["name"], *item.get("aliases", [])]:
                self.by_name[name] = item["id"]
        self.semantic = None

    def resolve(self, item_id: str | None, text: str | None) -> str | None:
        if item_id in self.items:
            return item_id
        if not text:
            return None
        if text in self.by_name:
            logging.info("menu exact match text=%r item_id=%s score=1.000", text, self.by_name[text])
            return self.by_name[text]
        score, item_id = max(
            ((SequenceMatcher(None, text, item["name"]).ratio(), item["id"])
             for item in self.menu["items"]), default=(0, None))
        threshold = float(os.getenv("MENU_FUZZY_THRESHOLD", "0.88"))
        logging.info("menu fuzzy match text=%r candidate=%s score=%.3f threshold=%.3f",
                     text, item_id, score, threshold)
        if score >= threshold:
            return item_id
        if os.getenv("MENU_MATCH_BACKEND", "off") == "embedding":
            if self.semantic is None:
                try:
                    from .adapters.menu_match import SemanticMenuMatcher
                except ImportError:
                    from adapters.menu_match import SemanticMenuMatcher
                self.semantic = SemanticMenuMatcher(self.menu["items"])
            return self.semantic.resolve(text)
        return None

    def price(self, item_id: str, size: str, qty: int = 1) -> int:
        return self.items[item_id]["sizes"][size] * qty
