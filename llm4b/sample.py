import argparse

import torch

from .ckpt import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", default="The meaning of life is")
    ap.add_argument("--max_new_tokens", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    model = load_model(a.ckpt, dev)
    idx = torch.tensor([tok.encode(a.prompt)], device=dev)
    out = model.generate(idx, a.max_new_tokens, a.temperature, a.top_p, eos_id=tok.eos_token_id)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
