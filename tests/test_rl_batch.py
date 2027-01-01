# Tests for batched left-padded sampling with our model, and choosing rl tasks the teacher did not use.
import torch

from llm0b_0m.config import ModelConfig
from llm0b_0m.model import MoETransformer
from llm0b_0m.rollout import sample, sample_batch
from llm0b_0m.trace_data import unused_tasks


def tiny():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=320, d_model=64, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=32,
                      dense_ffn_hidden=128, expert_hidden=32, n_experts=8, top_k=2, dense_layers=[0],
                      max_seq_len=256, init_std=0.5)
    return MoETransformer(cfg).eval()


def test_padded_batch_greedy_matches_one_by_one():
    m = tiny()
    prompts = [[5, 6, 7], [9, 10, 11, 12, 13, 14, 15], [20]]
    together, done = sample_batch(m, prompts, 1, 12, temperature=0.0)
    for p, group in zip(prompts, together):
        alone, _ = sample(m, p, 1, 12, 0.0, 1.0, ())
        assert group[0] == alone[0]
    assert [len(d) for d in done] == [1, 1, 1]


def test_groups_and_stop_tokens():
    m = tiny()
    outs, done = sample_batch(m, [[1, 2], [3, 4, 5]], 3, 5, temperature=1.0, stop_ids=range(320))
    assert [len(g) for g in outs] == [3, 3]
    assert all(len(o) == 1 for g in outs for o in g) and all(all(d) for d in done)


def test_unused_tasks():
    tasks = [{"prompt": "a", "answer": "1"}, {"prompt": "b", "answer": "2"}, {"prompt": "c", "answer": "3"}]
    assert unused_tasks(tasks, [{"prompt": "b"}]) == [tasks[0], tasks[2]]


def test_rl_loads_tasks_from_jsonl(tmp_path):
    import json
    from llm0b_0m.rl_data import load_tasks
    p = tmp_path / "tasks.jsonl"
    p.write_text("".join(json.dumps({"id": f"t{i}", "kind": "math", "prompt": f"{i} + 1?", "answer": str(i + 1)}) + "\n"
                         for i in range(40)))
    train, dev = load_tasks({"math": str(p), "code": "none"}, limit=100)
    assert len(train) == 36 and len(dev) == 4 and all(t["kind"] == "math" for t in train + dev)
