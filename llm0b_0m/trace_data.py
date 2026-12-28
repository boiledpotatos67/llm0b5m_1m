import argparse
import json
import os
import random
import re
from collections import Counter

from .chat_format import render
from .loop_detector import LoopDetector
from .rl_data import gsm8k_tasks, jsonl_tasks, math_suffix
from .sft import split_think
from .verifiers import verify


def gsm8k_rows(rows):
    # human step-by-step solutions as thinking traces; calculator annotations removed
    for r in rows:
        steps, ans = r["answer"].split("####")
        ans = ans.strip().replace(",", "")
        yield {"prompt": r["question"] + math_suffix, "thinking": re.sub(r"<<[^>]*>>", "", steps).strip(),
               "answer": f"The answer is \\boxed{{{ans}}}.", "gold": ans}


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            n += 1
    return n


def mix(paths, out, seed=0):
    lines = [l for p in paths for l in open(p) if l.strip()]
    random.Random(seed).shuffle(lines)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        f.writelines(l if l.endswith("\n") else l + "\n" for l in lines)
    return len(lines)


def teacher_traces(tasks, generate, n=4, keep=1, max_think_words=None, detector=None):
    # off-policy distillation data: keep teacher traces that are correct, loop-free and within budget
    det, stats, rows = detector or LoopDetector(), Counter(), []
    for t in tasks:
        kept = 0
        for text in generate(t["prompt"], n):
            if kept >= keep:
                break
            thinking, answer = split_think(text)
            if not thinking or not answer:
                stats["no_think_or_answer"] += 1
            elif det.check(text)["loop"]:
                stats["loop"] += 1
            elif max_think_words and len(thinking.split()) > max_think_words:
                stats["too_long"] += 1
            elif not verify(t, text)["correct"]:
                stats["wrong"] += 1
            else:
                stats["kept"] += 1
                kept += 1
                rows.append({"prompt": t["prompt"], "thinking": thinking, "answer": answer, "source": "teacher"})
    return rows, stats


def hf_generator(name, device, max_new_tokens=1024, temperature=0.6, top_p=0.95):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .opd import teacher_dtype
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=teacher_dtype(device)).to(device).eval()

    def gen(prompt, n):
        ids = tok(render([{"role": "user", "content": prompt}], think=True), return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = m.generate(ids, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=top_p,
                             num_return_sequences=n, pad_token_id=tok.eos_token_id)
        texts = [tok.decode(o[ids.shape[1]:], skip_special_tokens=False) for o in out]
        return [t.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip() for t in texts]
    return gen


def main():
    ap = argparse.ArgumentParser(description="reasoning trace data: gsm8k traces, teacher traces, mixing")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gsm8k")
    g.add_argument("--out", required=True)
    g.add_argument("--split", default="train")
    t = sub.add_parser("teacher")
    t.add_argument("--teacher", default="Qwen/Qwen3-1.7B")
    t.add_argument("--tasks", default="gsm8k", help="gsm8k or a tasks jsonl")
    t.add_argument("--limit", type=int, default=300)
    t.add_argument("--n", type=int, default=4)
    t.add_argument("--keep", type=int, default=1)
    t.add_argument("--max_new_tokens", type=int, default=1024)
    t.add_argument("--max_think_words", type=int, default=600)
    t.add_argument("--device", default="auto")
    t.add_argument("--out", required=True)
    m = sub.add_parser("mix")
    m.add_argument("--inputs", nargs="+", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "gsm8k":
        from datasets import load_dataset
        print("wrote", write_jsonl(a.out, gsm8k_rows(load_dataset("openai/gsm8k", "main", split=a.split))), "rows to", a.out)
    elif a.cmd == "mix":
        print("wrote", mix(a.inputs, a.out, a.seed), "rows to", a.out)
    else:
        from .rollout import pick_device
        tasks = gsm8k_tasks("train", a.limit) if a.tasks == "gsm8k" else jsonl_tasks(a.tasks)[:a.limit]
        gen = hf_generator(a.teacher, pick_device(a.device), a.max_new_tokens)
        rows, stats = teacher_traces(tasks, gen, a.n, a.keep, a.max_think_words)
        write_jsonl(a.out, rows)
        print("teacher traces:", dict(stats), "->", a.out)


if __name__ == "__main__":
    main()
