"""Coordinate parsed operations, event handling, and close-state transitions."""

import re
import logging
from dataclasses import replace
from pathlib import Path

try:
    from .contract import Event, Reply, OrderLine
    from .adapters.nlu import NLUError, Operation, OrderContext
    from .adapters.nlu_backends import nlu_from_env
    from .adapters.media import media_to_text
    from .adapters.chinese import to_traditional
    from .order_book import OrderBook
    from .pricing import MenuCatalog
    from .state import OrderState
    from .summary import render_summary
except ImportError:
    from contract import Event, Reply, OrderLine
    from adapters.nlu import NLUError, Operation, OrderContext
    from adapters.nlu_backends import nlu_from_env
    from adapters.media import media_to_text
    from adapters.chinese import to_traditional
    from order_book import OrderBook
    from pricing import MenuCatalog
    from state import OrderState
    from summary import render_summary


ROOT = Path(__file__).resolve().parent


class OrderCore:
    def __init__(self, menu_path: str | Path | None = None):
        self.catalog = MenuCatalog(menu_path or ROOT / "menu.json")
        self.menu = self.catalog.menu
        self.order_book = OrderBook(self.catalog)

    def new_state(self) -> OrderState:
        return OrderState(menu=self.menu)

    def handle(self, event: Event, state: OrderState) -> tuple[OrderState, list[Reply]]:
        if event.id in state.seen:
            return state, []
        state.seen.add(event.id)
        event = replace(event, user=to_traditional(event.user),
                        text=to_traditional(event.text) if event.text is not None else None)
        if event.type == "sticker":
            return state, []
                # 「/開團」：清掉上一團，重新收單（結單之後也能用）
        if event.type == "text" and (event.text or "").strip() == "/開團":
            fresh = self.new_state()
            fresh.seen = state.seen          # 保留看過的訊息編號，LINE 重送才不會重複算
            return fresh, [self._reply(event, "新的一團開始了，可以點單囉！", "other")]
        if state.closed:
            return state, [self._reply(event, "已結單，這則訊息不會更動訂單。", "other")]
        if event.type == "text" and isinstance(event.text, str):
            text = event.text
        elif event.type in ("audio", "image") and event.file:
            try:
                text = media_to_text(event.file, event.type)
            except NLUError:
                return state, [self._reply(event, "我沒能辨識這則語音或照片，請改用文字輸入。", "clarify")]
        else:
            return state, []

        try:
            parser = state.nlu or nlu_from_env(self.menu)
            state.nlu = parser
            parsed = parser.parse(text, speaker=event.user,
                                  orders=self._contexts(state), candidates=self.catalog.candidates)
        except NLUError as exc:
            logging.warning("NLU rejected event %s: %s", event.id, exc)
            return state, [self._reply(event, "我沒能確認你的意思，請重述要點的飲料或要修改的內容。", "clarify")]
        return state, self._process_operations(event, parsed.operations, state)

    def handle_operations(self, event: Event, operations, state: OrderState):
        """Apply already parsed operations, useful for adapters and deterministic tests.

        The contract's event-id dedupe is applied here too. Replaying the same
        Event.id never duplicates order mutations or replies.
        """
        if event.id in state.seen:
            return state, []
        state.seen.add(event.id)
        if event.type == "sticker":
            return state, []
        if state.closed:
            return state, [self._reply(event, "已結單，這則訊息不會更動訂單。", "other")]
        if event.type in ("audio", "image"):
            return state, []
        return state, self._process_operations(event, operations, state)

    def _process_operations(self, event, operations, state):
        replies = []
        for op in operations:
            if op.action == "close":
                state.closed = True
                replies.append(self._reply(
                    event, render_summary(self.order_book.export_table(state), self.catalog), "summary"))
                break
            result = self.order_book.apply(op, event.user, state)
            if result:
                replies.append(self._reply(event, result[0], result[1]))
        return replies

    def _contexts(self, state):
        statuses = {"active": "active", "pending": "pending", "cancelled": "cancelled"}
        return tuple(OrderContext(
            ref=order.ref, person=order.person,
            item=self.catalog.items[order.item_id]["name"], state=statuses[order.status],
            sugar=order.sugar, ice=order.ice, size=order.size, ordered_by=order.ordered_by,
        ) for order in state.orders)

    def export_table(self, state: OrderState) -> list[OrderLine]:
        return self.order_book.export_table(state)

    @staticmethod
    def _reply(event, text, kind):
        return Reply(to_event=event.id, user=event.user, text=text, kind=kind)


def parse_simple_order(text: str, user: str):
    """Parse one complete, unambiguous Phase 1 order without guessing aliases."""
    core = OrderCore()
    # Match a full canonical name, or an alias that ends at a word boundary.
    item_id = next((item["id"] for item in sorted(core.menu["items"],
                                                   key=lambda x: len(x["name"]), reverse=True)
                    if item["name"] in text), None)
    if item_id is None:
        for item in core.menu["items"]:
            for alias in sorted(item.get("aliases", []), key=len, reverse=True):
                end = text.find(alias) + len(alias)
                following = text[end:end + 1]
                if text.find(alias) >= 0 and (not following or not ("\u3400" <= following <= "\u9fff")):
                    item_id = item["id"]
                    break
            if item_id:
                break
    if item_id is None:
        return None
    size = "L" if "大杯" in text else "M" if "中杯" in text else None
    sugar_map = {"全糖": "全糖", "正常甜": "全糖", "半糖": "半糖", "少糖": "少糖",
                 "微糖": "微糖", "三分糖": "微糖", "無糖": "無糖", "不要太甜": "不要太甜"}
    sugar = next((value for key, value in sugar_map.items() if key in text), None)
    ice = next((value for value in core.menu["ice_levels"] if value in text), None)
    if not all((size, sugar, ice)):
        return None
    qty_match = re.search(r"([一二兩三四五六七八九\d]+)\s*杯", text)
    qty = 1
    if qty_match:
        token = qty_match.group(1)
        qty = {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5}.get(
            token, int(token) if token.isdigit() else 1)
    return OrderLine(user, item_id, size, sugar, ice, qty=qty,
                     price=core.catalog.price(item_id, size, qty))
