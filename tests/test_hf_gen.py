# Tests for batched hugging face generation and the batched teacher path.
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from llm0b_0m.hf_gen import generate, stop_ids
from llm0b_0m.trace_data import teacher_traces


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


def test_teacher_traces_batched_matches_single():
    tasks = [{"prompt": f"q{i}", "kind": "math", "answer": str(i)} for i in range(5)]
    text = lambda i, ok: f"<think>\nstep one\n</think>\n\nThe answer is \\boxed{{{i if ok else i + 1}}}."
    single = lambda p, n: [text(int(p[1:]), False), text(int(p[1:]), True)]
    batched = lambda ps, n: [single(p, n) for p in ps]
    a = teacher_traces(tasks, single, n=2, keep=1)
    b = teacher_traces(tasks, batched, n=2, keep=1, batch=2)
    assert a == b and a[1]["kept"] == 5 and a[1]["wrong"] == 5
