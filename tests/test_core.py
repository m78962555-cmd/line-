import unittest

from bot import new_state
from contract import Event
from adapters.nlu import Operation
from engine import OrderCore


def event(event_id, user="Amy"):
    return Event(event_id, "11:20:00", user, "text", text="點單")


class CoreTest(unittest.TestCase):
    def setUp(self):
        self.core = OrderCore()
        self.state = new_state()
        self.add = Operation("add", item_id="TE03", item_text="四季春青茶",
                             size="M", sugar="微糖", ice="去冰")

    def test_copy_is_independent_and_owner_can_update(self):
        self.core.handle_operations(event("a1"), [self.add], self.state)
        self.core.handle_operations(event("a2", "Joy"),
                                    [Operation("copy", target="o1")], self.state)
        self.core.handle_operations(event("a3"),
                                    [Operation("update", target="o1", sugar="無糖")], self.state)
        rows = self.core.export_table(self.state)
        self.assertEqual([(row.person, row.sugar) for row in rows],
                         [("Amy", "無糖"), ("Joy", "微糖")])
        self.assertEqual([row.price for row in rows], [40, 40])

    def test_unauthorized_update_and_duplicate_event_are_ignored(self):
        self.core.handle_operations(event("a1"), [self.add], self.state)
        self.core.handle_operations(event("a2", "Ben"),
                                    [Operation("update", target="o1", sugar="無糖")], self.state)
        self.core.handle_operations(event("a1"), [self.add], self.state)
        rows = self.core.export_table(self.state)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].sugar, "微糖")

    def test_incomplete_and_unknown_orders_are_not_guessed(self):
        _, replies = self.core.handle_operations(
            event("partial"),
            [Operation("add", item_id="CH02", item_text="珍奶")], self.state)
        self.assertEqual(replies[0].kind, "clarify")
        row = self.core.export_table(self.state)[0]
        self.assertEqual(row.status, "待確認")
        self.assertIsNone(row.size)
        self.assertIsNone(row.price)

        self.core.handle_operations(event("unknown"),
                                    [Operation("add", item_text="烏龍綠")], self.state)
        self.assertEqual(len(self.core.export_table(self.state)), 1)

    def test_unauthorized_cancel_cannot_act_as_system_override(self):
        self.core.handle_operations(event("a1"), [self.add], self.state)
        self.core.handle_operations(event("a2", "Ben"),
                                    [Operation("cancel", target="o1")], self.state)
        self.assertEqual(len(self.core.export_table(self.state)), 1)
        self.assertEqual(self.core.export_table(self.state)[0].person, "Amy")

    def test_close_prevents_later_mutations_and_returns_summary(self):
        self.core.handle_operations(event("a1"), [self.add], self.state)
        _, replies = self.core.handle_operations(event("a2"), [Operation("close")], self.state)
        self.assertEqual(replies[0].kind, "summary")
        self.assertIn("總杯數 1 杯", replies[0].text)
        self.core.handle_operations(event("a3"), [self.add], self.state)
        self.assertEqual(len(self.core.export_table(self.state)), 1)


if __name__ == "__main__":
    unittest.main()
