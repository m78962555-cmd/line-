import unittest

import bot
from contract import Event


def event(event_id, text=None, kind="text"):
    return Event(event_id, "11:20:00", "Amy", kind, text=text)


class BotContractTest(unittest.TestCase):
    def test_required_functions_and_table_shape(self):
        state = bot.new_state()
        self.assertIsNotNone(state)
        self.assertEqual(bot.export_table(state), [])
        self.assertTrue(callable(bot.handle))

    def test_duplicate_ids_and_stickers_do_not_mutate_or_reply(self):
        state = bot.new_state()
        sticker = event("sticker", kind="sticker")
        state, replies = bot.handle(sticker, state)
        self.assertEqual(replies, [])
        state, first = bot.handle(event("same", "+1"), state)
        state, second = bot.handle(event("same", "+1"), state)
        self.assertTrue(first)
        self.assertEqual(second, [])
        self.assertEqual(bot.export_table(state), [])

    def test_close_returns_contract_summary_reply(self):
        state = bot.new_state()
        state, replies = bot.handle(event("close", "/結單"), state)
        self.assertEqual(len(replies), 1)
        self.assertEqual(replies[0].to_event, "close")
        self.assertEqual(replies[0].kind, "summary")
        self.assertTrue(replies[0].text)


if __name__ == "__main__":
    unittest.main()
