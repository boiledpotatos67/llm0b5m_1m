from llm0b_0m.chat_mix import fit


def msg(role, n):
    return {"role": role, "content": "x" * n}


def test_fit_keeps_longest_prefix():
    m = [msg("user", 10), msg("assistant", 10), msg("user", 10), msg("assistant", 100)]
    assert fit(m, 25) == m[:2]
    assert fit(m, 1000) == m
    assert fit(m, 5) is None


def test_fit_drops_system_and_needs_user_first():
    m = [msg("system", 5), msg("user", 5), msg("assistant", 5)]
    assert fit(m, 100) == m[1:]
    assert fit([msg("assistant", 5)], 100) is None
