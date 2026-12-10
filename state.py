"""Internal order and conversation state; contract types remain in contract/."""

from dataclasses import dataclass, field


@dataclass
class Order:
    ref: str
    person: str
    ordered_by: str
    item_id: str
    item_text: str
    size: str | None = None
    sugar: str | None = None
    ice: str | None = None
    qty: int = 1
    status: str = "active"


@dataclass
class OrderState:
    seen: set[str] = field(default_factory=set)
    orders: list[Order] = field(default_factory=list)
    closed: bool = False
    next_ref: int = 1
    nlu: object | None = None
    menu: dict | None = None
