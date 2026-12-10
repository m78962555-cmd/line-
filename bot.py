"""Contract entry points for score.py and the LINE adapter."""

from contract import Event
from core import OrderCore
from core.engine import parse_simple_order


_core = OrderCore()


def parse_order(text: str, user: str):
    """Parse a complete, unambiguous single order (Phase 1 compatibility)."""
    return parse_simple_order(text, user)


def new_state():
    return _core.new_state()


def handle(event: Event, state):
    return _core.handle(event, state)


def export_table(state):
    return _core.export_table(state)
