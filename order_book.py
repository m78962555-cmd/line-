"""Apply parsed operations and expose the final contract order table."""

try:
    from .contract import OrderLine
    from .adapters.nlu import Operation
    from .state import Order, OrderState
except ImportError:
    from contract import OrderLine
    from adapters.nlu import Operation
    from state import Order, OrderState


class OrderBook:
    def __init__(self, catalog):
        self.catalog = catalog

    def apply(self, op: Operation, speaker: str, state: OrderState) -> tuple[str, str] | None:
        if op.action == "add":
            item_id = self.catalog.resolve(op.item_id, op.item_text)
            if item_id is None:
                return "菜單裡找不到這個品項，請確認品名或改點其他飲料。", "clarify"
            person = op.person or speaker
            order = self._make(state, person, speaker, item_id,
                               op.item_text or self.catalog.items[item_id]["name"],
                               op.size, op.sugar, op.ice, op.qty or 1)
            return self._order_message(order), "clarify" if order.status == "pending" else "confirm"

        if op.action == "copy":
            if op.target is None:
                source = next((order for order in reversed(state.orders)
                               if order.status in {"active", "pending"}), None)
            else:
                source = next((order for order in reversed(state.orders)
                               if order.ref == op.target and order.status in {"active", "pending", "cancelled"}), None)
            if source is None:
                return "目前沒有可跟單的訂單。", "clarify"
            if source.status == "cancelled" and speaker not in {source.person, source.ordered_by}:
                return None
            order = self._make(state, op.person or speaker, speaker, source.item_id,
                               source.item_text, op.size or source.size, op.sugar or source.sugar,
                               op.ice or source.ice, op.qty or source.qty)
            return self._order_message(order), "clarify" if order.status == "pending" else "confirm"

        target = next((order for order in state.orders if order.ref == op.target), None)
        if target is None or target.status not in {"active", "pending"}:
            return None
        # A person may manage their own order, or one they placed for someone else.
        if speaker not in {target.person, target.ordered_by}:
            return None
        if op.action == "cancel":
            target.status = "cancelled"
            return f"已取消 {target.person} 的{self.catalog.items[target.item_id]['name']}。", "confirm"
        if op.action in {"update", "fill"}:
            if op.item_text or op.item_id:
                item_id = self.catalog.resolve(op.item_id, op.item_text)
                if item_id is None:
                    return "菜單裡找不到這個品項，原訂單保留，請確認品名。", "clarify"
                target.item_id = item_id
                target.item_text = op.item_text or self.catalog.items[item_id]["name"]
            for name in ("size", "sugar", "ice", "qty"):
                value = getattr(op, name)
                if value is not None:
                    setattr(target, name, value)
            target.status = "active" if all((target.size, target.sugar, target.ice)) else "pending"
            return self._order_message(target), "clarify" if target.status == "pending" else "confirm"
        return None

    def _make(self, state, person, ordered_by, item_id, item_text, size, sugar, ice, qty):
        size = size if size in ("M", "L") else None
        sugar = sugar if sugar in self.catalog.menu["sugar_levels"] else None
        ice = ice if ice in self.catalog.menu["ice_levels"] else None
        order = Order(
            f"o{state.next_ref}", person, ordered_by, item_id, item_text,
            size, sugar, ice, qty if type(qty) is int and qty > 0 else 1,
            "active" if size and sugar and ice else "pending")
        state.next_ref += 1
        state.orders.append(order)
        return order

    def _order_message(self, order):
        missing = [label for name, label in (("size", "大小"), ("sugar", "甜度"), ("ice", "冰量"))
                   if getattr(order, name) is None]
        item = self.catalog.items[order.item_id]["name"]
        if missing:
            return f"已記下 {order.person} 的{item}，還需要補充「{'、'.join(missing)}」。"
        total = self.catalog.price(order.item_id, order.size, order.qty)
        return f"收到，{order.person}：{item} {order.size}杯、{order.sugar}{order.ice}，{order.qty}杯共 {total} 元。"

    def export_table(self, state: OrderState) -> list[OrderLine]:
        grouped = {}
        for order in state.orders:
            if order.status not in {"active", "pending"}:
                continue
            key = (order.person, order.item_id, order.size, order.sugar, order.ice, order.status)
            grouped[key] = grouped.get(key, 0) + order.qty
        rows = []
        for (person, item_id, size, sugar, ice, status), qty in grouped.items():
            price = self.catalog.price(item_id, size, qty) if size else None
            rows.append(OrderLine(person, item_id, size, sugar, ice, qty=qty, price=price,
                                  status="待確認" if status == "pending" else "ok"))
        return rows
