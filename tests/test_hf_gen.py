# Tests for batched hugging face generation and think_eval on an export.
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from llm0b_0m.hf_gen import generate, stop_ids


def tiny():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(0)
    # float32 and default attention like real runs; large init so greedy picks are decisive, not decided by rounding
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
                      tie_word_embeddings=True, initializer_range=1.0)
    return tok, Qwen3ForCausalLM(cfg).eval()


def test_batched_greedy_matches_one_by_one():
    tok, m = tiny()
    prompts = ["hi", "What is 12 times 7? Show your steps.", "Name three colors of the rainbow please."]
    together = generate(tok, m, prompts, 1, think=False, max_new_tokens=12, batch_size=8)
    alone = [generate(tok, m, [p], 1, think=False, max_new_tokens=12, batch_size=8)[0] for p in prompts]
    assert together == alone


def test_n_samples_per_prompt_and_stop_flags():
    tok, m = tiny()
    out = generate(tok, m, ["a", "bb bb"], 3, think=True, max_new_tokens=5, temperature=1.0, top_p=1.0, batch_size=6)
    assert [len(o) for o in out] == [3, 3]
    for o in out:
        for text, n, stopped in o:
            assert isinstance(text, str) and 1 <= n <= 5 and (stopped or n == 5)
    assert stop_ids(tok)


def test_generate_accepts_message_lists():
    tok, m = tiny()
    a = generate(tok, m, ["hello"], 1, think=False, max_new_tokens=6)
    b = generate(tok, m, [[{"role": "user", "content": "hello"}]], 1, think=False, max_new_tokens=6)
    assert a == b


def test_think_eval_on_an_export():
    from llm0b_0m.think_eval import evaluate, report
    tok, m = tiny()
    tasks = [{"kind": "math", "prompt": "What is 2 + 3?", "answer": "5"},
             {"kind": "math", "prompt": "What is 4 + 4?", "answer": "8"}]
    r = evaluate(tok, m, tasks, think=False, max_new_tokens=4, batch_size=2)
    assert r["n"] == 2 and 0.0 <= r["acc"] <= 1.0 and r["tokens"] <= 4
    assert report({"nothink": r}).startswith("nothink")
