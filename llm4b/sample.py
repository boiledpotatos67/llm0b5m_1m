"""Generate text from a checkpoint:  python -m llm4b.sample --ckpt runs/micro/latest.pt --prompt "Once"."""
import argparse

import torch

from .config import ModelConfig
from .model import MoETransformer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", default="The history of mathematics")
    ap.add_argument("--max_new_tokens", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B-Base")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = MoETransformer(ModelConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ids = torch.tensor([tok(args.prompt, add_special_tokens=False)["input_ids"]])
    out = model.generate(ids, args.max_new_tokens, args.temperature,
                         eos_id=tok.convert_tokens_to_ids("<|endoftext|>"))
    print(tok.decode(out[0]))


if __name__ == "__main__":
    main()
