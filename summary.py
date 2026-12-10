"""Build user-facing close summaries from the contract order table."""


def render_summary(rows, catalog) -> str:
    if not rows:
        return "訂單已結單，目前沒有有效訂單。"
    lines = ["訂單已結單："]
    for row in rows:
        item = catalog.items[row.item_id]["name"]
        details = "待確認" if row.status == "待確認" else f"{row.size}杯 {row.sugar}{row.ice}"
        price = "待報價" if row.price is None else f"{row.price}元"
        lines.append(f"{row.person}：{item} {details} ×{row.qty}，{price}")
    lines.append(f"合計 {sum(row.price or 0 for row in rows)} 元")
    return "\n".join(lines)
