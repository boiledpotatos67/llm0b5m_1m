import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from llm0b_0m.chat_format import render


def load(path, tokenizer=None):
    tok = AutoTokenizer.from_pretrained(tokenizer or path)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(path).float().to(dev).eval()
    stops = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    return tok, model, stops


def reply(tok, model, stops, messages, think, temperature=0.7, top_p=0.9, max_new_tokens=384):
    ids = tok(render(messages, think=think), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    kw = dict(do_sample=True, temperature=temperature, top_p=top_p) if temperature > 0 else dict(do_sample=False)
    with torch.no_grad():
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                             eos_token_id=stops, pad_token_id=stops[-1], **kw)
    text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)
    for t in ("<|im_end|>", "<|endoftext|>"):
        text = text.split(t)[0]
    return text.strip()


def final(text):
    # thinking from earlier turns is not kept in history, same rule as the chat template
    return text.split("</think>")[-1].strip()


def chat(tok, model, stops, think, temperature, top_p):
    msgs = []
    print("commands: /think  /no_think  /reset   (empty line quits)")
    while True:
        u = input(f"\nyou [{'think' if think else 'no_think'}]> ").strip()
        if not u:
            break
        if u in ("/think", "/no_think"):
            think = u == "/think"
            print("thinking:", "on" if think else "off")
            continue
        if u == "/reset":
            msgs = []
            print("(cleared)")
            continue
        msgs.append({"role": "user", "content": u})
        r = reply(tok, model, stops, msgs, think, temperature, top_p)
        print("model>", r)
        msgs.append({"role": "assistant", "content": final(r)})


def prompts(tok, model, stops, think, temperature, top_p, path):
    torch.manual_seed(0)
    for p in open(path):
        p = p.strip()
        if p:
            r = reply(tok, model, stops, [{"role": "user", "content": p}], think, temperature, top_p)
            print(f"\nyou> {p}\nmodel> {r}")


def main():
    ap = argparse.ArgumentParser(description="chat with an exported hf model in our chat format")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--prompts", default="", help="text file, one prompt per line")
    a = ap.parse_args()
    tok, model, stops = load(a.model, a.tokenizer)
    if a.prompts:
        prompts(tok, model, stops, a.think, a.temperature, a.top_p, a.prompts)
    else:
        chat(tok, model, stops, a.think, a.temperature, a.top_p)


if __name__ == "__main__":
    main()
