def fim_split(text, rng):
    # two random character cut points; returns prefix, suffix, middle
    a, b = sorted(int(v) for v in rng.integers(0, len(text) + 1, size=2))
    return text[:a], text[b:], text[a:b]


def fim_join(prefix, suffix, middle, ids):
    # psm order used by qwen2.5-coder: <|fim_prefix|>p<|fim_suffix|>s<|fim_middle|>m
    return [ids["prefix"], *prefix, ids["suffix"], *suffix, ids["middle"], *middle, ids["eos"]]
