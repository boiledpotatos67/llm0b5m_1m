import random
from llm0b_0m.arith_data import make, generate, answer_of


def test_steps_are_correct():
    rng = random.Random(0)
    for _ in range(500):
        q, steps, v, kind = make(rng)
        last = steps[-1]
        assert last.endswith(f"= {v}.")
        lhs = last.split("=")[0].replace("Then", "").split(":")[-1].strip()
        assert eval(lhs) == v


def test_eval_disjoint_from_train():
    think, nothink, ev = generate(300, 100, 50, 0)
    train = {r["prompt"].split("\n\nPlease")[0] for r in think} | {r["prompt"] for r in nothink}
    assert len(ev) == 50 and not any(r["question"] in train for r in ev)


def test_answer_of():
    assert answer_of("<think>\n3 + 4 = 7.\n</think>\n\nThe answer is \\boxed{7}.") == 7
    assert answer_of("7 + 5 = 12. The answer is 12.") == 12
    assert answer_of("no number here") is None
