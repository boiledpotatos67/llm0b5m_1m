import argparse
import glob
import json
import os
import re

import torch

from .config import ModelConfig
from .model import MoETransformer
from .post_io import save_model


def config_from_hf(h, name="imported"):
    mt = h.get("model_type")
    if mt not in ("qwen3", "qwen3_moe"):
        raise SystemExit(f"unsupported model_type {mt}; only qwen3 and qwen3_moe")
    if h.get("attention_bias"):
        raise SystemExit("attention_bias=true is not supported")
    n = h["num_hidden_layers"]
    kw = dict(name=name, vocab_size=h["vocab_size"], d_model=h["hidden_size"], n_layers=n,
              n_heads=h["num_attention_heads"], n_kv_heads=h["num_key_value_heads"],
              head_dim=h.get("head_dim") or h["hidden_size"] // h["num_attention_heads"],
              rope_theta=float(h.get("rope_theta") or (h.get("rope_parameters") or {}).get("rope_theta") or 1e6), max_seq_len=int(h.get("max_position_embeddings", 32768)),
              rms_norm_eps=float(h.get("rms_norm_eps", 1e-6)), tie_embeddings=bool(h.get("tie_word_embeddings", False)))
    if mt == "qwen3":
        kw.update(dense_layers=list(range(n)), dense_ffn_hidden=h["intermediate_size"])
    else:
        step = h.get("decoder_sparse_step", 1) or 1
        only = set(h.get("mlp_only_layers") or [])
        dense = [i for i in range(n) if i in only or (i + 1) % step != 0]
        kw.update(dense_layers=dense, dense_ffn_hidden=h.get("intermediate_size", 0), n_experts=h["num_experts"],
                  top_k=h["num_experts_per_tok"], expert_hidden=h["moe_intermediate_size"],
                  norm_topk_prob=bool(h.get("norm_topk_prob", True)))
    return ModelConfig(**kw)


def load_hf_state(src):
    from safetensors.torch import load_file
    if not os.path.isdir(src):
        from huggingface_hub import snapshot_download
        src = snapshot_download(src, allow_patterns=["*.json", "*.safetensors"])
    with open(os.path.join(src, "config.json")) as f:
        h = json.load(f)
    sd = {}
    for p in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
        sd.update(load_file(p))
    return h, sd, src


def convert(sd, cfg):
    out, experts = {}, {}
    hid = cfg.expert_hidden
    for k, v in sd.items():
        k = k[6:] if k.startswith("model.") else k
        if k == "lm_head.weight" and cfg.tie_embeddings:
            continue
        m = re.match(r"(layers\.\d+\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$", k)
        if m:
            experts.setdefault((m[1], m[3]), {})[int(m[2])] = v
            continue
        m = re.match(r"(layers\.\d+\.mlp)\.experts\.(gate_up_proj|down_proj)$", k)
        if m and m[2] == "gate_up_proj":
            g, u = (v[:, :hid], v[:, hid:]) if v.shape[1] == 2 * hid else (v[..., :hid].transpose(1, 2), v[..., hid:].transpose(1, 2))
            out[f"{m[1]}.gate_proj"], out[f"{m[1]}.up_proj"] = g.contiguous(), u.contiguous()
            continue
        if m:
            out[f"{m[1]}.down_proj"] = (v if v.shape[1] == cfg.d_model else v.transpose(1, 2)).contiguous()
            continue
        out[k] = v
    for (prefix, name), d in experts.items():
        out[f"{prefix}.{name}"] = torch.stack([d[e] for e in range(len(d))])
    return out


def load_into(model, sd):
    buffers = {k for k, _ in model.named_buffers()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k not in buffers]
    if missing or unexpected:
        raise SystemExit(f"import mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")


def build(src):
    h, sd, path = load_hf_state(src)
    cfg = config_from_hf(h, name=os.path.basename(str(src).rstrip("/")))
    model = MoETransformer(cfg)
    load_into(model, convert(sd, cfg))
    return model.eval(), cfg, path


@torch.no_grad()
def check(model, path, seq_len=32, tol=2e-3):
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval()
    idx = torch.randint(0, model.cfg.vocab_size, (2, seq_len), generator=torch.Generator().manual_seed(0))
    ours, _ = model.float()(idx, all_logits=True)
    diff = (ours.float() - hf(idx).logits.float()).abs().max().item()
    print(f"import parity max_diff={diff:.2e} {'ok' if diff < tol else 'FAIL'}")
    return diff


def main():
    ap = argparse.ArgumentParser(description="import a qwen3 / qwen3_moe hf checkpoint")
    ap.add_argument("--repo", required=True, help="hub id or local dir, e.g. Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    model, cfg, path = build(a.repo)
    if a.check and check(model, path) >= 2e-3:
        raise SystemExit(1)
    p = save_model(a.out, model, cfg, extra={"source": a.repo, "tokenizer": a.repo})
    print(f"saved {p} layers={cfg.n_layers} d={cfg.d_model} vocab={cfg.vocab_size}")


if __name__ == "__main__":
    main()
