import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pricing import MenuCatalog


class MenuMatcherTest(unittest.TestCase):
    def setUp(self):
        self.catalog = MenuCatalog(Path(__file__).resolve().parents[1] / "menu.json")

    def test_exact_canonical_and_alias_resolution(self):
        self.assertEqual(self.catalog.resolve(None, "四季春青茶"), "TE03")
        self.assertEqual(self.catalog.resolve(None, "珍奶"), "CH02")

    def test_unknown_similar_name_is_not_guessed(self):
        with patch.dict("os.environ", {"MENU_MATCH_BACKEND": "off"}):
            self.assertIsNone(self.catalog.resolve(None, "烏龍綠"))

    def test_embedding_backend_is_loaded_lazily(self):
        with patch.dict("os.environ", {"MENU_MATCH_BACKEND": "embedding"}):
            self.assertIsNone(self.catalog.semantic)
            matcher = Mock()
            matcher.resolve.return_value = "TE03"
            with patch("adapters.menu_match.SemanticMenuMatcher", return_value=matcher):
                self.assertEqual(self.catalog.resolve(None, "四級春"), "TE03")
            matcher.resolve.assert_called_once_with("四級春")


if __name__ == "__main__":
    unittest.main()
