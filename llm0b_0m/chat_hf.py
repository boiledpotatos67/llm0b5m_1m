import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from llm0b_0m.sft import render

chat_samples = [
    "hi",
    "How are you today?",
    "What should I eat for breakfast?",
    "Can you give me one tip to sleep better?",
    "Tell me a fun fact about the ocean.",
]
think_samples = [
    "Ali has 4 apples. Sara has 3 more apples than Ali. Tom has twice as many apples as Sara. How many apples does Tom have?",
    "A shop sells pens for 3 dollars each. Riya buys 5 pens and pays with a 20 dollar note. How much change does she get?",
]


def load(path):
    tok = AutoTokenizer.from_pretrained(path)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(path).float().to(dev).eval()
    stops = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    return tok, model, stops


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
            r = reply(tok, model, stops, [{"role": "user", "content": p}], think, temperature=0)
            print(f"\n[{'think' if think else 'nothink'}] you> {p}\nmodel> {r}")


def interactive(tok, model, stops, think):
    msgs = []
    print("commands: /think  /chat  /reset   (empty line quits)")
    while True:
        u = input(f"\nyou [{'think' if think else 'chat'}]> ").strip()
        if not u:
            break
        if u in ("/think", "/chat"):
            think = u == "/think"
            print("mode:", "think" if think else "chat")
            continue
        if u == "/reset":
            msgs = []
            print("(cleared)")
            continue
        msgs.append({"role": "user", "content": u})
        r = reply(tok, model, stops, history(msgs), think, temperature=0 if think else 0.7)
        print("model>", r)
        msgs.append({"role": "assistant", "content": r.split("</think>")[-1].strip()})


def main():
    ap = argparse.ArgumentParser(description="chat with an exported hf model in our chat format")
    ap.add_argument("--model", required=True)
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--think", action="store_true")
    a = ap.parse_args()
    tok, model, stops = load(a.model)
    if a.samples:
        samples(tok, model, stops)
    else:
        interactive(tok, model, stops, a.think)


if __name__ == "__main__":
    main()
