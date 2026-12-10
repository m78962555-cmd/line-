"""Build user-facing close summaries from the contract order table."""


def render_summary(rows, catalog) -> str:
    if not rows:
        return "訂單已結單，目前沒有有效訂單。"
    lines = ["訂單已結單："]
    person_totals = {}
    cup_count = 0
    for row in rows:
        item = catalog.items[row.item_id]["name"]
        details = "待確認" if row.status == "待確認" else f"{row.size}杯 {row.sugar}{row.ice}"
        price = "待報價" if row.price is None else f"{row.price}元"
        lines.append(f"{row.person}：{item} {details} ×{row.qty}，{price}")
        person_totals[row.person] = person_totals.get(row.person, 0) + (row.price or 0)
        cup_count += row.qty
    lines.append(f"總杯數 {cup_count} 杯；總金額 {sum(person_totals.values())} 元")
    lines.append("每人應付：")
    lines.extend(f"{person} {amount} 元" for person, amount in person_totals.items())
    return "\n".join(lines)
