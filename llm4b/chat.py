import argparse
import sys

import torch

from .chat_format import render
from .ckpt import load_model
from .model import sample_next


@torch.no_grad()
def stream(model, ids, max_new_tokens=2048, temperature=0.6, top_p=0.95, stop_ids=(), think_open=None,
           think_close=None, close_seq=(), budget=0, thinking=False):
    model.eval()
    cache = [{} for _ in model.layers]
    logits, _ = model(ids, cache=cache)
    limit = max(model.cfg.max_seq_len - ids.shape[1], 0)
    forced, n_think = [], 0
    for _ in range(min(max_new_tokens, limit)):
        # thinking budget: force the model to close its reasoning
        if not forced and thinking and budget and n_think >= budget:
            forced = list(close_seq)
        nxt = forced.pop(0) if forced else int(sample_next(logits[:, -1], temperature, top_p)[0, 0])
        if nxt in stop_ids:
            return
        if nxt == think_open:
            thinking = True
        elif nxt == think_close:
            thinking = False
        elif thinking:
            n_think += 1
        yield nxt
        logits, _ = model(torch.tensor([[nxt]], device=ids.device), cache=cache)


class Printer:
    def __init__(self, tok, think_open, think_close, color):
        self.tok, self.open, self.close = tok, think_open, think_close
        self.dim, self.reset = ("\033[2m", "\033[0m") if color else ("", "")
        self.seg, self.lead = [], True

    def feed(self, t):
        out = sys.stdout
        if t == self.open or t == self.close:
            self.seg, self.lead = [], True
            out.write(f"{self.dim}Thinking...\n" if t == self.open else f"\n...done thinking.{self.reset}\n\n")
            out.flush()
            return
        self.seg.append(t)
        text = self.tok.decode(self.seg)
        if text.endswith("\ufffd") and len(self.seg) < 8:
            return
        self.seg = []
        if self.lead:
            text = text.lstrip("\n")
            if not text:
                return
            self.lead = False
        out.write(text)
        out.flush()

    def end(self):
        sys.stdout.write(self.reset + "\n")
        sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser(description="chat with a checkpoint")
    ap.add_argument("ckpt")
    ap.add_argument("prompt", nargs="?")
    ap.add_argument("--think", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--budget", type=int, default=4096)
    ap.add_argument("--max_new_tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--raw", action="store_true", help="plain text continuation, for models before sft")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if a.seed is not None:
        torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    model = load_model(a.ckpt, dev)
    tid = tok.convert_tokens_to_ids
    think_open, think_close = tid("<think>"), tid("</think>")
    stops = {tid("<|im_end|>"), tok.eos_token_id}
    close_seq = tok.encode("\n</think>\n\n", add_special_tokens=False)
    color = sys.stdout.isatty()
    history, state = [], {"think": a.think}

    def reply(q):
        if a.raw:
            ids = tok.encode(q, add_special_tokens=False)
            sys.stdout.write(q)
        else:
            history.append({"role": "user", "content": q})
            room = model.cfg.max_seq_len - 512
            while len(history) > 1 and len(tok.encode(render(history, state["think"]), add_special_tokens=False)) > room:
                del history[:2]
            ids = tok.encode(render(history, state["think"]), add_special_tokens=False)
        printer, got = Printer(tok, think_open, think_close, color), []
        try:
            for t in stream(model, torch.tensor([ids], device=dev), a.max_new_tokens, a.temperature, a.top_p,
                            {tok.eos_token_id} if a.raw else stops, think_open, think_close, close_seq,
                            0 if a.raw else a.budget):
                got.append(t)
                printer.feed(t)
        finally:
            printer.end()
            if not a.raw:
                history.append({"role": "assistant", "content": tok.decode(got)})

    if a.prompt:
        reply(a.prompt)
        return
    print("send a message (/set think, /set nothink, /clear, /bye)")
    while True:
        try:
            q = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q == "/bye":
            break
        if q == "/clear":
            history.clear()
            print("cleared")
            continue
        if q in ("/set think", "/set nothink"):
            state["think"] = q == "/set think"
            print(f"thinking {'on' if state['think'] else 'off'}")
            continue
        try:
            reply(q)
        except KeyboardInterrupt:
            print("(stopped)")


if __name__ == "__main__":
    main()
