import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from adapters.nlu import Candidate, NLUError, Operation, OrderContext, TextNLU
from adapters.nlu_backends import GEMINI_URL, nlu_from_env
from contract.llm_cache import CacheMiss

MENU = json.loads((Path(__file__).resolve().parents[1] / "menu.json").read_text(encoding="utf-8"))
CANDIDATES = (Candidate("CH02", "珍珠奶茶"),)


def response(*operations):
    return {"content": json.dumps({"operations": operations}), "usage": {"total_tokens": 19}}


class NLUTest(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"ORDER_BOT_LLM_CACHE": "off"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.complete = Mock()
        self.nlu = TextNLU("test", self.complete, sugar_levels=MENU["sugar_levels"],
                           ice_levels=MENU["ice_levels"])

    def test_add_missing_fields_and_unknown_item(self):
        self.complete.side_effect = [
            response({"action": "add", "item_text": "珍奶", "item_id": "CH02"}),
            response({"action": "add", "item_text": "烏龍綠"}),
        ]
        result = self.nlu.parse("珍奶", candidates=CANDIDATES)
        self.assertEqual(result.operations, (Operation("add", item_text="珍奶", item_id="CH02"),))
        self.assertEqual(result.usage, {"total_tokens": 19})
        self.assertIsNone(self.nlu.parse("我要烏龍綠").operations[0].item_id)

    def test_partial_answer_and_follow_cancelled_order(self):
        self.complete.side_effect = [
            response({"action": "fill", "target": "r1", "size": "M"}),
            response({"action": "copy", "target": "r2"}),
        ]
        orders = (OrderContext("r1", "Ben", "珍珠奶茶", "pending"),
                  OrderContext("r2", "Ben", "紅茶", "cancelled"))
        self.assertEqual(self.nlu.parse("中杯", speaker="Ben", orders=orders).operations,
                         (Operation("fill", target="r1", size="M"),))
        self.assertEqual(self.nlu.parse("跟剛剛一樣", speaker="Ben", orders=orders).operations,
                         (Operation("copy", target="r2"),))

    def test_reject_unsupported_model_operations(self):
        rejected = [
            {"action": "close"},
            {"action": "add", "item_text": "珍奶", "price": 0},
            {"action": "add", "item_text": "珍奶", "item_id": "FAKE"},
            {"action": "add", "item_text": "珍奶", "qty": True},
            {"action": "add", "item_text": "珍奶", "person": "店長"},
            {"action": "cancel", "target": "fake"},
        ]
        for operation in rejected:
            with self.subTest(operation=operation):
                self.complete.return_value = response(operation)
                with self.assertRaises(NLUError):
                    self.nlu.parse("我要珍奶", candidates=CANDIDATES)

    def test_builtin_commands_do_not_call_model(self):
        self.assertEqual(self.nlu.parse(" /結單 ").operations, (Operation("close"),))
        self.assertEqual(self.nlu.parse("＋1").operations, (Operation("copy"),))
        self.complete.assert_not_called()

    def test_record_and_replay(self):
        self.complete.return_value = response({"action": "add", "item_text": "珍奶"})
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {
                "ORDER_BOT_LLM_CACHE": "record",
                "ORDER_BOT_LLM_CACHE_FILE": str(Path(directory) / "cache.jsonl"),
            }):
                recorded = self.nlu.parse("珍奶")
                os.environ["ORDER_BOT_LLM_CACHE"] = "replay"
                self.assertEqual(self.nlu.parse("珍奶"), recorded)
                with self.assertRaises(CacheMiss):
                    self.nlu.parse("紅茶")
        self.complete.assert_called_once()

    @patch("adapters.nlu_backends.urlopen")
    def test_backend_requests(self, urlopen):
        for backend in ("gemini", "local"):
            with self.subTest(backend=backend), patch.dict(os.environ, {
                "NLU_BACKEND": backend,
                "GEMINI_API_KEY": "test-key",
                "NLU_LOCAL_MODEL": "test-local",
                "NLU_LOCAL_URL": "http://127.0.0.1:8001/v1/chat/completions",
            }):
                urlopen.return_value = io.BytesIO(json.dumps({
                    "choices": [{"message": response()}],
                    "usage": {"total_tokens": 19},
                }).encode())
                self.assertEqual(nlu_from_env(MENU).parse("今天下雨").usage["total_tokens"], 19)
                request = urlopen.call_args.args[0]
                body = json.loads(request.data)
                if backend == "gemini":
                    self.assertEqual(request.full_url, GEMINI_URL)
                    self.assertEqual(body["model"], "gemini-3.5-flash-lite")
                    self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
                else:
                    self.assertEqual(body["model"], "test-local")
                    self.assertEqual(request.full_url, os.environ["NLU_LOCAL_URL"])
