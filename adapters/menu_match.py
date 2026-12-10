"""Optional semantic menu matching, loaded only when explicitly enabled."""

import logging
import os


class SemanticMenuMatcher:
    def __init__(self, items):
        self.items = items
        self.model_name = os.getenv(
            "MENU_EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        self.threshold = float(os.getenv("MENU_EMBEDDING_THRESHOLD", "0.78"))
        self.margin = float(os.getenv("MENU_EMBEDDING_MARGIN", "0.05"))
        self._model = None
        self._vectors = None
        self._labels = []

    def resolve(self, text):
        self._load()
        query = self._model.encode([text], normalize_embeddings=True)[0]
        similarities = self._vectors @ query
        ranked = similarities.argsort()[::-1]
        best, second = int(ranked[0]), int(ranked[1]) if len(ranked) > 1 else None
        score = float(similarities[best])
        gap = score - float(similarities[second]) if second is not None else 1.0
        item_id, name = self._labels[best]
        accepted = score >= self.threshold and gap >= self.margin
        logging.info("menu semantic match text=%r candidate=%s score=%.3f gap=%.3f accepted=%s",
                     text, item_id, score, gap, accepted)
        return item_id if accepted else None

    def _load(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "MENU_MATCH_BACKEND=embedding requires requirements-local.txt") from exc
        self._model = SentenceTransformer(self.model_name)
        phrases = []
        for item in self.items:
            for label in [item["name"], *item.get("aliases", [])]:
                self._labels.append((item["id"], label))
                phrases.append(label)
        self._vectors = self._model.encode(phrases, normalize_embeddings=True)
