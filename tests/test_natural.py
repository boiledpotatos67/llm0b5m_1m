import random, re
from llm0b_0m.natural_trace import naturalize

tiny = """Ken has 13 apples (given).
Ben has 13 * 2 = 26 apples.
Asha has 26 - 10 = 16 apples.
Leo has 16 - 13 = 3 apples.
Ana has 3 + 20 = 23 apples.
So Ana has 23 apples."""


def test_tiny_keeps_every_equation_and_answer():
    out = naturalize(tiny, random.Random(0))
    for eq in ["13 * 2 = 26", "26 - 10 = 16", "16 - 13 = 3", "3 + 20 = 23"]:
        assert eq in out
    assert out.strip().endswith("So Ana has 23 apples.")
    assert "check" in out.lower()
    assert "twice as many apples as Ken" in out


def test_arith_gets_opener_and_check():
    out = naturalize("Multiplication comes first: 3 * 4 = 12.\nThen 7 + 12 = 19.", random.Random(1))
    assert "3 * 4 = 12" in out and "7 + 12 = 19" in out
    assert re.search(r"7 plus 12 (is|=) 19", out)


def test_unknown_format_unchanged():
    s = "Some free-form reasoning without equations."
    assert naturalize(s, random.Random(0)) == s
