# Tests for teacher rejection sampling: unfinished samples and stopping between batches.
from llm0b_0m.trace_data import teacher_traces

good = "<think>\nadd them\n</think>\n\nThe answer is \\boxed{7}."


def test_truncated_samples_are_rejected():
    tasks = [{"prompt": "q", "kind": "math", "answer": "7"}]
    gen = lambda ps, n: [[(good, False), (good, True)] for _ in ps]
    rows, stats = teacher_traces(tasks, gen, n=2, keep=1, batch=4)
    assert len(rows) == 1 and stats["truncated"] == 1 and stats["kept"] == 1 and stats["tasks"] == 1


def test_stop_between_batches():
    tasks = [{"prompt": f"q{i}", "kind": "math", "answer": "7"} for i in range(6)]
    calls = []

    def gen(ps, n):
        calls.append(len(ps))
        return [[(good, True)] for _ in ps]
    rows, stats = teacher_traces(tasks, gen, n=1, keep=1, batch=2, stop=lambda: len(calls) >= 2)
    assert calls == [2, 2] and len(rows) == 4 and stats["tasks"] == 4
