# Tests for teacher rejection sampling and trace files.
import json

from llm0b_0m.trace_data import mix, teacher_traces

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


def test_only_finished_correct_loop_free_traces_are_kept():
    loop = " ".join(f"w{i}" for i in range(60))
    outs = ["<think>\n3 + 3 = 6\n</think>\n\nThe answer is \\boxed{6}.", "<think>\nhmm\n</think>\n\n\\boxed{7}",
            f"<think>{' '.join([loop] * 3)}</think>\\boxed{{6}}", "just \\boxed{6}"]
    gen = lambda ps, n: [[(o, True) for o in outs] for _ in ps]
    rows, stats = teacher_traces([{"kind": "math", "prompt": "q", "answer": "6"}], gen, n=4, keep=2)
    assert len(rows) == 1 and rows[0]["thinking"] == "3 + 3 = 6"
    assert stats["wrong"] == 1 and stats["loop"] == 1 and stats["no_think_or_answer"] == 1


def test_mix_keeps_every_row(tmp_path):
    (tmp_path / "a.jsonl").write_text("".join(json.dumps({"i": i}) + "\n" for i in range(5)))
    (tmp_path / "b.jsonl").write_text("".join(json.dumps({"i": i}) + "\n" for i in range(5, 8)))
    assert mix([str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")], str(tmp_path / "c.jsonl")) == 8
    assert sorted(json.loads(l)["i"] for l in open(tmp_path / "c.jsonl")) == list(range(8))
