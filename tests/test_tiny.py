import json
import re

import torch

from llm0b_0m.config import get_config
from llm0b_0m.model import MoETransformer


class CharTok:
    eos_token_id, pad_token_id, unk_token_id = 1, 0, None
    special = {"<|endoftext|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4, "<|im_start|>": 5}

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            for s, v in self.special.items():
                if text.startswith(s, i):
                    ids.append(v)
                    i += len(s)
                    break
            else:
                o = ord(text[i])
                ids.append(6 if text[i] == "\n" else 10 + o - 32 if 32 <= o < 127 else 7)
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens=False):
        inv = {v: k for k, v in self.special.items()}
        return "".join(inv.get(t, "\n" if t == 6 else chr(t - 10 + 32) if 10 <= t < 105 else "") for t in ids)

    def convert_tokens_to_ids(self, s):
        return self.special.get(s)


def solve(prompt):
    # independent solver: answer from the facts alone, in any order, ignoring distractors
    facts = prompt.split(" How many")[0]
    known, rels = {}, []
    pats = [(r"(\w+) has (\d+) more \w+ than (\w+)", lambda k: lambda v: v + k),
            (r"(\w+) has (\d+) fewer \w+ than (\w+)", lambda k: lambda v: v - k),
            (r"(\w+) has (\d+) times as many \w+ as (\w+)", lambda k: lambda v: v * k)]
    for s in [x.strip() for x in facts.split(".") if x.strip()]:
        m = re.fullmatch(r"(\w+) has (\d+) \w+", s)
        if m:
            known[m[1]] = int(m[2])
            continue
        for pat, f in pats:
            m = re.fullmatch(pat, s)
            if m:
                rels.append((m[1], m[3], f(int(m[2]))))
                break
        else:
            m = re.fullmatch(r"(\w+) has (twice|half) as many \w+ as (\w+)", s)
            assert m, s
            rels.append((m[1], m[3], (lambda v: v * 2) if m[2] == "twice" else (lambda v: v // 2)))
    changed = True
    while changed:
        changed = False
        for who, src, f in rels:
            if who not in known and src in known:
                known[who], changed = f(known[src]), True
    return known[re.search(r"How many \w+ does (\w+) have\?", prompt)[1]]


def test_problem_arithmetic_is_exact():
    from llm0b_0m.tiny_thinker import problems
    for p in problems(300, (1, 8), (0, 3), seed=5):
        ops = re.findall(r"(\d+) ([-+*/]) (\d+) = (\d+)", p["thinking"])
        assert len(ops) == p["steps"]
        for a, op, b, c in ops:
            a, b, c = int(a), int(b), int(c)
            assert {"+": a + b, "-": a - b, "*": a * b, "/": a // b}[op] == c and (op != "/" or a % b == 0)
        assert ops[-1][3] == p["answer"] and p["final"].endswith("\\boxed{" + p["answer"] + "}.")


def test_solver_agrees_with_shuffled_distractor_problems():
    from llm0b_0m.tiny_thinker import problems
    for p in problems(300, (1, 8), (0, 3), seed=7):
        assert solve(p["prompt"]) == int(p["answer"])


def test_write_data_files_and_no_eval_overlap(tmp_path):
    from llm0b_0m.tiny_thinker import write_data
    counts = write_data(str(tmp_path), n_think=60, n_nothink=20, n_rl=30, train_steps=(1, 2), n_eval=5, eval_steps=(1, 4))
    assert counts["sft_think"] == 60 and counts["sft_nothink"] == 20 and counts["eval"] > 0
    rows = lambda f: [json.loads(l) for l in open(tmp_path / f)]
    train = {r["prompt"] for f in ("sft_think.jsonl", "sft_nothink.jsonl", "rl_tasks.jsonl") for r in rows(f)}
    evals = rows("eval.jsonl")
    assert {r["steps"] for r in evals} == {1, 2, 3, 4} and not train & {r["prompt"] for r in evals}
    assert all(r["kind"] == "math" for r in rows("rl_tasks.jsonl")) and (tmp_path / "manifest.json").exists()


def test_sft_rows_format_for_think_and_nothink():
    from llm0b_0m.sft import format_example, to_messages
    from llm0b_0m.tiny_thinker import make_problem
    import random
    tok, p = CharTok(), make_problem(random.Random(0), 2)
    ex, why = format_example(tok, to_messages({"prompt": p["prompt"], "thinking": p["thinking"], "answer": p["final"]}), True)
    assert why == "ok" and tok.decode(ex["ids"][ex["prompt_len"]:]).startswith("<think>\n")
    ex, why = format_example(tok, to_messages({"prompt": p["prompt"], "answer": p["final"]}), False)
    assert why == "ok" and tok.decode(ex["ids"]).endswith(p["final"] + "<|im_end|>")


def test_gsm8k_rows_strip_calculator_notes():
    from llm0b_0m.trace_data import gsm8k_rows
    r = list(gsm8k_rows([{"question": "Q?", "answer": "He has 2*3 = <<2*3=6>>6 now.\n#### 1,234"}]))[0]
    assert r["thinking"] == "He has 2*3 = 6 now." and r["answer"].endswith("\\boxed{1234}.") and r["gold"] == "1234"


def test_teacher_traces_keep_only_correct_clean_traces():
    from llm0b_0m.trace_data import teacher_traces
    loop = " ".join(f"w{i}" for i in range(60))
    outs = ["<think>\n3 + 3 = 6\n</think>\n\nThe answer is \\boxed{6}.", "<think>\nhmm\n</think>\n\n\\boxed{7}",
            f"<think>{' '.join([loop] * 3)}</think>\\boxed{{6}}", "just \\boxed{6}"]
    rows, stats = teacher_traces([{"kind": "math", "prompt": "q", "answer": "6"}], lambda p, n: outs, n=4, keep=2)
    assert len(rows) == 1 and rows[0]["thinking"] == "3 + 3 = 6"
    assert stats["wrong"] == 1 and stats["loop"] == 1 and stats["no_think_or_answer"] == 1


def test_mix_keeps_every_row(tmp_path):
    from llm0b_0m.trace_data import mix
    (tmp_path / "a.jsonl").write_text("".join(json.dumps({"i": i}) + "\n" for i in range(5)))
    (tmp_path / "b.jsonl").write_text("".join(json.dumps({"i": i}) + "\n" for i in range(5, 8)))
    assert mix([str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")], str(tmp_path / "c.jsonl")) == 8
    assert sorted(json.loads(l)["i"] for l in open(tmp_path / "c.jsonl")) == list(range(8))


def test_think_eval_runs_on_tiny_model():
    from llm0b_0m.think_eval import compare, report
    from llm0b_0m.tiny_thinker import problems, task_of
    torch.manual_seed(0)
    model = MoETransformer(get_config("tiny_test")).eval()
    tasks = [task_of(p) for p in problems(3, (1, 1), (0, 0), seed=1)]
    res = compare(model, CharTok(), tasks, max_new_tokens=4)
    assert set(res) == {"think", "nothink"} and set(res["think"]["by_steps"]) == {"1"}
    assert 0.0 <= res["nothink"]["acc"] <= 1.0 and "steps" in report(res)


def test_rl_loads_tiny_tasks(tmp_path):
    from llm0b_0m.rl_data import load_tasks
    from llm0b_0m.tiny_thinker import write_data
    write_data(str(tmp_path), n_think=5, n_nothink=5, n_rl=40, train_steps=(1, 2), n_eval=2, eval_steps=(1, 2))
    train, dev = load_tasks({"math": str(tmp_path / "rl_tasks.jsonl"), "code": "none"}, limit=100)
    assert len(train) + len(dev) > 30 and all(t["kind"] == "math" for t in train + dev)
