import argparse
import json
import os

import torch

from .hf_gen import generate, load_hf
from .loop_detector import LoopDetector
from .verifiers import answer_section

system = "You are llm0b, a small AI assistant trained by Piyush. You are friendly, helpful and brief."
single = [
    "hello", "hi", "Hi! How are you?", "good morning", "hey, what's up?", "thanks!", "bye, see you later",
    "what's your name?", "I had a long day at work.", "What should I cook for dinner tonight?",
    "Can you recommend a good hobby?", "I'm feeling a bit bored.", "Tell me a fun fact.",
    "How do I make a cup of tea?", "Give me three tips for better sleep.", "How can I save money on groceries?",
    "Write a short birthday message for my friend.", "What should I pack for a weekend trip?",
    "How do I stay focused while studying?", "Suggest a name for my new cat.", "How often should I water a cactus?",
    "How do I politely decline an invitation?", "Why is the sky blue?", "What is photosynthesis?",
    "Explain what a computer program is to a child.", "Why do we need sleep?",
    "What is the difference between weather and climate?",
]
math = ["What is 15 + 27?", "If I buy 3 apples at 2 dollars each, how much do I pay in total?"]
multi = [
    [{"role": "user", "content": "Hi, I'm Rahul."},
     {"role": "assistant", "content": "Hi Rahul, nice to meet you! How can I help you today?"},
     {"role": "user", "content": "Do you remember my name?"}],
    [{"role": "user", "content": "I want to learn to cook."},
     {"role": "assistant", "content": "That's a great goal! Would you like to start with some simple recipes?"},
     {"role": "user", "content": "Yes please, what should I make first?"}],
    [{"role": "user", "content": "Can you help me plan my day?"},
     {"role": "assistant", "content": "Of course! What do you need to get done today?"},
     {"role": "user", "content": "Groceries, laundry and a 30 minute walk."}],
]


def items():
    user = lambda p: [{"role": "user", "content": p}]
    out = [{"id": f"chat_{i}", "messages": user(p), "math": False} for i, p in enumerate(single)]
    out += [{"id": f"math_{i}", "messages": user(p), "math": True} for i, p in enumerate(math)]
    out += [{"id": f"multi_{i}", "messages": ms, "math": False} for i, ms in enumerate(multi)]
    out += [{"id": f"system_{i}", "messages": [{"role": "system", "content": system}] + user(p), "math": False}
            for i, p in enumerate(["hello", "Who are you?", "Who made you?"])]
    return out


def summarize_chat(rows, think):
    # simple health metrics; boxed answers are only expected on the math prompts
    det, n = LoopDetector(), max(len(rows), 1)
    answers = [answer_section(r["reply"]) for r in rows]
    chat = [a for r, a in zip(rows, answers) if not r["math"]]
    words = [len(a.split()) for a in answers]
    leak = 0 if think else sum("<think>" in r["reply"] or "</think>" in r["reply"] for r in rows)
    return {"n": len(rows), "stopped": sum(r["stopped"] for r in rows) / n,
            "loop": sum(det.check(r["reply"])["loop"] for r in rows) / n,
            "boxed_in_chat": sum("\\boxed" in a for a in chat) / max(len(chat), 1),
            "think_leak": leak / n, "empty": sum(w == 0 for w in words) / n, "words": sum(words) / n}


def write_md(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(f"## {r['mode']} | {r['id']}\n\n")
            for ms in r["messages"]:
                f.write(f"**{ms['role']}:** {ms['content']}\n\n")
            f.write(f"**reply:** {r['reply']}\n\n---\n\n")


def main():
    ap = argparse.ArgumentParser(description="fixed everyday chat prompts: replies and simple health metrics")
    ap.add_argument("--model", required=True, help="hugging face export dir")
    ap.add_argument("--out", required=True, help="output prefix: writes .jsonl, .md and _summary.json")
    ap.add_argument("--modes", nargs="+", default=["nothink", "think"], choices=["nothink", "think"])
    ap.add_argument("--max_new_tokens", type=int, default=0, help="0 means 256 without thinking, 512 with")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    from .rollout import pick_device
    tok, m = load_hf(a.model, pick_device(a.device))
    its, rows, summary = items(), [], {}
    for mode in a.modes:
        think = mode == "think"
        torch.manual_seed(a.seed)
        new = a.max_new_tokens or (512 if think else 256)
        outs = generate(tok, m, [it["messages"] for it in its], 1, think, new, a.temperature, a.top_p, 0, a.batch_size)
        part = [{"id": it["id"], "mode": mode, "math": it["math"], "messages": it["messages"], "reply": text,
                 "tokens": n, "stopped": stopped} for it, ((text, n, stopped),) in zip(its, outs)]
        summary[mode] = summarize_chat(part, think)
        rows += part
        for r in part[:8]:
            print(f"[{mode}] {repr(r['messages'][-1]['content'])} -> {repr(r['reply'][:200])}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    write_md(a.out + ".md", rows)
    with open(a.out + "_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
