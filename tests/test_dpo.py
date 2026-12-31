# Tests for dpo: the loss, and building preference pairs that share one prompt.
import math

import torch
from transformers import AutoTokenizer

from llm0b_0m.dpo import build_pairs, dpo_loss, pair_example

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")


def row(user, good, bad):
    return {"chosen": [{"role": "user", "content": user}, {"role": "assistant", "content": good}],
            "rejected": [{"role": "user", "content": user}, {"role": "assistant", "content": bad}]}


def test_loss_at_reference_and_direction():
    z = torch.zeros(3)
    loss, acc, margin = dpo_loss(z, z, z, z, beta=0.1)
    assert abs(loss.item() - math.log(2)) < 1e-6 and acc.item() == 0 and margin.item() == 0
    up = torch.full((3,), 2.0)
    loss2, acc2, margin2 = dpo_loss(up, z, z, z, beta=0.1)
    assert loss2.item() < loss.item() and acc2.item() == 1 and abs(margin2.item() - 2.0) < 1e-6


def test_pairs_share_the_prompt_and_differ_in_the_reply():
    a, b = pair_example(tok, row("How do I boil an egg?", "Boil it for about 9 minutes.", "Eggs are nice."))
    p = a["prompt_len"]
    assert p == b["prompt_len"] and a["ids"][:p] == b["ids"][:p] and a["ids"] != b["ids"]


def test_bad_pairs_are_dropped():
    mismatched = row("Q1", "A", "B")
    mismatched["rejected"][0]["content"] = "Q2"
    same = row("Q", "same", "same")
    long = row("Q", "word " * 3000, "short")
    assert build_pairs(tok, [mismatched, same, long], max_len=512) == []
