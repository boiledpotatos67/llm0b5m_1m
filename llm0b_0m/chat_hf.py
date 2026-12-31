import argparse, re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from llm0b_0m.sft import render

# think-mode prompts were always trained with this instruction
suffix = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
chat_samples = [
    "hi",
    "How are you today?",
    "What should I eat for breakfast?",
    "Can you give me one tip to sleep better?",
    "Tell me a fun fact about the ocean.",
]
think_samples = [
    "Ali has 4 apples. Sara has 3 more apples than Ali. Tom has twice as many apples as Sara. How many apples does Tom have?",
    "Mia has 20 books. Ken has half as many books as Mia. Leo has 6 more books than Ken. How many books does Leo have?",
    "What is 7 + 5?",
]


def load(path, tokenizer=None):
    tok = AutoTokenizer.from_pretrained(tokenizer or path)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(path).float().to(dev).eval()
    stops = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    return tok, model, stops


def ask(u, think):
    return u + suffix if think and "boxed" not in u else u


def reply(tok, model, stops, messages, think, temperature=0.7, max_new_tokens=384):
    ids = tok(render(messages, think=think), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    kw = dict(do_sample=True, temperature=temperature, top_p=0.9, repetition_penalty=1.1) if temperature > 0 else dict(do_sample=False)
    with torch.no_grad():
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                             eos_token_id=stops, pad_token_id=stops[-1], **kw)
    text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)
    for t in ("<|im_end|>", "<|endoftext|>"):
        text = text.split(t)[0]
    return text.strip()


def history(msgs, keep=7):
    h = msgs[-keep:]
    while h and h[0]["role"] != "user":
        h = h[1:]
    return h


def samples(tok, model, stops):
    torch.manual_seed(0)
    for p in chat_samples:
        r = reply(tok, model, stops, [{"role": "user", "content": p}], False)
        print(f"\n[chat] you> {p}\nmodel> {r}")
    for p in think_samples:
        for think in (True, False):
            r = reply(tok, model, stops, [{"role": "user", "content": ask(p, think)}], think, temperature=0)
            print(f"\n[{'think' if think else 'nothink'}] you> {p}\nmodel> {r}")


def interactive(tok, model, stops, mode):
    msgs = []
    print("modes: /auto (numbers -> think, default)  /think  /chat   /reset clears   empty line quits")
    while True:
        u = input(f"\nyou [{mode}]> ").strip()
        if not u:
            break
        if u in ("/auto", "/think", "/chat"):
            mode, msgs = u[1:], []
            print("mode:", mode, "(conversation cleared)")
            continue
        if u == "/reset":
            msgs = []
            print("(cleared)")
            continue
        think = mode == "think" or (mode == "auto" and re.search(r"\d", u) is not None)
        if think:
            # word problems are answered on their own, kept out of chat history
            r = reply(tok, model, stops, [{"role": "user", "content": ask(u, True)}], True, temperature=0)
            print("model (think)>", r)
        else:
            msgs.append({"role": "user", "content": u})
            r = reply(tok, model, stops, history(msgs), False, temperature=0.7)
            print("model (chat)>", r)
            msgs.append({"role": "assistant", "content": r})


def main():
    ap = argparse.ArgumentParser(description="chat with an exported hf model in our chat format")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--mode", choices=["auto", "think", "chat"], default="auto")
    a = ap.parse_args()
    tok, model, stops = load(a.model, a.tokenizer)
    if a.samples:
        samples(tok, model, stops)
    else:
        interactive(tok, model, stops, a.mode)


if __name__ == "__main__":
    main()
