"""Menu-backed pricing and validated item resolution."""

import json
from difflib import SequenceMatcher
from pathlib import Path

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

    def resolve(self, item_id: str | None, text: str | None) -> str | None:
        if item_id in self.items:
            return item_id
        if not text:
            return None
        if text in self.by_name:
            return self.by_name[text]
        # Fuzzy matching is limited to canonical names: aliases like "烏龍"
        # must not turn an unknown "烏龍綠" into a different menu item.
        score, item_id = max(
            ((SequenceMatcher(None, text, item["name"]).ratio(), item["id"])
             for item in self.menu["items"]), default=(0, None))
        return item_id if score >= 0.78 else None

    def price(self, item_id: str, size: str, qty: int = 1) -> int:
        return self.items[item_id]["sizes"][size] * qty
