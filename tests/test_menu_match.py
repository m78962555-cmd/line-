"""菜單比對零件的測試：開發集 notes 裡提到的難處都放一題。"""
import pytest

from adapters.menu_match import MenuMatcher


@pytest.fixture(scope="module")
def m():
    return MenuMatcher()


@pytest.mark.parametrize("query, expected", [
    ("四季春青茶", "TE03"),     # 正式名稱
    ("四季春", "TE03"),         # 菜單別名
    ("四級春青茶", "TE03"),     # 打錯字（chat01 e15）
    ("珍奶", "CH02"),
    ("珍奶ㄉ", "CH02"),         # 注音文（chat02 e05）
    ("波奶", "CH03"),
    ("多多綠", "TE10"),
    ("梅綠", "TE07"),           # 梅の綠 的別名（chat02 e20）
    ("八冰綠", "TE09"),
    ("檸檬多多", "FR04"),
    ("黃金烏龍", "TE04"),
    ("黃金烏龍好了", "TE04"),   # 語助詞
    ("紅茶拿鐵", "LA01"),
    ("冰淇淋紅茶", "IC01"),
    ("冰淇淋青茶", "IC03"),
    ("芒果青", "IC07"),
    ("柚子紅", "TE14"),
    ("桔子綠", "TE08"),
    ("四季奶青", "MK08"),
    ("布丁奶茶", "CH08"),
    ("奶綠", "MK07"),
    ("檸檬綠", "TE05"),
    ("檸檬汁", "FR01"),
    ("珍珠奶茶", "CH02"),
    ("ㄓ奶", None),             # 只剩一個字，不准猜
])
def test_match_item(m, query, expected):
    r = m.match_item(query)
    assert r.item_id == expected, (query, r)


@pytest.mark.parametrize("query", ["美式咖啡", "冬瓜檸檬", "烏龍綠", "咖啡", "點心", ""])
def test_not_on_menu_is_never_invented(m, query):
    """菜單沒有的：item_id 一定是 None，核心才會追問（chat01 e12、chat02 e18、chat03 e07）。"""
    r = m.match_item(query)
    assert r.item_id is None
    assert r.status in ("not_found", "ambiguous")


def test_candidates_for_llm(m):
    cands = m.candidates("烏龍綠")
    assert cands and all(len(c) == 3 for c in cands)


@pytest.mark.parametrize("text, size, sugar, ice", [
    ("我要四季春 中杯 微糖去冰", "M", "微糖", "去冰"),
    ("四級春青茶大杯 三分糖 冰塊少一點", "L", "微糖", "少冰"),
    ("8冰綠 大杯 正常甜 正常冰", "L", "全糖", "正常冰"),
    ("幫我點一杯中杯的布丁紅，甜度正常，冰塊正常", "M", "全糖", "正常冰"),
    ("我要一杯大杯的四季奶青，無糖，熱的", "L", "無糖", "熱"),
    ("大杯半糖 少冰", "L", "半糖", "少冰"),
    ("珍奶", None, None, None),                     # 沒講就是 None，不准猜
    ("大家要不要順便買點心？", None, None, None),    # 「大家」不是大杯
    ("中午訂50嵐", None, None, None),               # 「中午」不是中杯
    ("今天好熱🥵", None, None, None),               # 閒聊的「熱」不是熱飲
    ("她在開會中", None, None, None),
    ("中杯 半糖 熱", "M", "半糖", "熱"),
])
def test_options(m, text, size, sugar, ice):
    assert (m.parse_size(text), m.parse_sugar(text), m.parse_ice(text)) == (size, sugar, ice)


@pytest.mark.parametrize("text, ids", [
    ("我要一杯大杯的黃金烏龍，半糖，少冰", ["TE04"]),
    ("我要兩杯珍珠奶茶，中杯，無糖，去冰", ["CH02"]),
    ("幫我點一杯中杯的布丁紅，甜度正常，冰塊正常", ["CH04"]),
    ("我要一杯奶綠跟一杯布丁奶茶，都中杯半糖少冰", ["MK07", "CH08"]),
    ("幫我再加一杯大杯的冬瓜檸檬", []),            # 菜單沒有：找不到，不能對成檸檬汁
    ("我要烏龍綠 大杯 半糖 少冰", []),              # 菜單沒有：不能對成「烏龍」(黃金烏龍)
])
def test_find_items_in_sentence(m, text, ids):
    assert [x[0] for x in m.find_items(text)] == ids


def test_price(m):
    assert m.price("TE03", "M") == 40
    assert m.price("CH02", "L", qty=2) == 130
    assert m.price("CH02", None) is None


# ── 和第 2 人 NLU 的銜接 ─────────────────────────────────────────────
@pytest.mark.parametrize("text, first", [
    ("珍奶", "CH02"),
    ("四級春青茶大杯 三分糖 冰塊少一點", "TE03"),
    ("我要一杯奶綠跟一杯布丁奶茶，都中杯半糖少冰", "MK07"),
    ("啊 打錯 是桔子綠", "TE08"),
])
def test_message_candidates_put_real_item_first(m, text, first):
    assert m.message_candidates(text)[0][0] == first


def test_message_candidates_for_chatter_is_empty(m):
    assert m.message_candidates("今天好熱🥵") == []


def test_nlu_candidates_type(m):
    from adapters.nlu import Candidate
    cands = m.nlu_candidates("我要一杯奶綠跟一杯布丁奶茶")
    assert all(isinstance(c, Candidate) for c in cands)
    assert {"MK07", "CH08"} <= {c.id for c in cands}


@pytest.mark.parametrize("item_text, item_id, expected", [
    ("珍奶", "CH02", "CH02"),       # 模型挑了 → 直接用
    ("多多綠", None, "TE10"),       # 模型沒挑 → 自己比
    ("烏龍綠", None, None),         # 菜單沒有 → None，核心追問
    ("冬瓜檸檬", None, None),
])
def test_resolve(m, item_text, item_id, expected):
    assert m.resolve(item_text, item_id).item_id == expected
