import argparse
import copy
import glob
import json
import os

import torch

from .ckpt import load_model

dtypes = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
expert_suffixes = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def hf_config(cfg, dtype, bos_id, eos_id):
    return {
        "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
        "vocab_size": cfg.vocab_size, "hidden_size": cfg.d_model,
        "intermediate_size": cfg.dense_ffn_hidden, "moe_intermediate_size": cfg.expert_hidden,
        "num_hidden_layers": cfg.n_layers, "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.n_kv_heads, "head_dim": cfg.head_dim, "hidden_act": "silu",
        "max_position_embeddings": cfg.max_seq_len, "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta, "rope_parameters": {"rope_type": "default", "rope_theta": cfg.rope_theta},
        "rope_scaling": None, "attention_bias": False, "attention_dropout": 0.0,
        "use_sliding_window": False, "sliding_window": None, "max_window_layers": cfg.n_layers,
        "num_experts": cfg.n_experts, "num_experts_per_tok": cfg.top_k, "norm_topk_prob": cfg.norm_topk_prob,
        "decoder_sparse_step": 1, "mlp_only_layers": list(cfg.dense_layers),
        "output_router_logits": False, "router_aux_loss_coef": cfg.aux_loss_coef,
        "tie_word_embeddings": cfg.tie_embeddings, "use_cache": True, "initializer_range": cfg.init_std,
        "bos_token_id": bos_id, "eos_token_id": eos_id, "torch_dtype": dtype, "dtype": dtype,
    }


def hf_state_dict(model, dtype):
    out = {}
    for k, v in model.state_dict().items():
        if k.startswith("mtp."):
            continue
        v = v.detach().to("cpu", dtype)
        if k.endswith(expert_suffixes):
            base, name = k.rsplit(".", 1)
            for e in range(v.shape[0]):
                out[f"model.{base}.experts.{e}.{name}.weight"] = v[e].clone()
        elif k.startswith("lm_head."):
            out[k] = v.clone()
        else:
            out["model." + k] = v.clone()
    return out


def save_shards(sd, out_dir, max_shard_gb):
    from safetensors.torch import save_file
    limit = max(1, int(max_shard_gb * 1e9))
    shards, cur, size = [], {}, 0
    for k in sorted(sd):
        n = sd[k].numel() * sd[k].element_size()
        if cur and size + n > limit:
            shards.append(cur)
            cur, size = {}, 0
        cur[k] = sd[k]
        size += n
    shards.append(cur)
    if len(shards) == 1:
        save_file(shards[0], os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
        return
    weight_map, total = {}, 0
    for i, shard in enumerate(shards):
        name = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, os.path.join(out_dir, name), metadata={"format": "pt"})
        for k, v in shard.items():
            weight_map[k] = name
            total += v.numel() * v.element_size()
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)


def check_exportable(cfg):
    bad = []
    if cfg.router != "softmax":
        bad.append("sigmoid router (a3)")
    if cfg.shared_experts:
        bad.append("shared expert (a4)")
    if "local" in cfg.attn_pattern:
        bad.append("local attention (a5)")
    if bad:
        raise ValueError("the qwen3_moe export can't represent " + ", ".join(bad) + "; these need a custom model class (doc D5)")


def export(model, out_dir, dtype="bfloat16", tokenizer=None, bos_id=151643, eos_id=151643, max_shard_gb=2.0):
    check_exportable(model.cfg)
    os.makedirs(out_dir, exist_ok=True)
    for f in glob.glob(os.path.join(out_dir, "model*.safetensors*")):
        os.remove(f)
    save_shards(hf_state_dict(model, dtypes[dtype]), out_dir, max_shard_gb)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(hf_config(model.cfg, dtype, bos_id, eos_id), f, indent=2)
    with open(os.path.join(out_dir, "generation_config.json"), "w") as f:
        json.dump({"bos_token_id": bos_id, "eos_token_id": eos_id, "do_sample": True, "temperature": 0.6, "top_p": 0.95}, f, indent=2)
    if tokenizer is not None:
        from .chat_format import chat_template
        tokenizer.chat_template = chat_template
        tokenizer.save_pretrained(out_dir)


def rounded_copy(model, dtype):
    m = copy.deepcopy(model).float().eval()
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(p.to(dtype).float())
    return m


def load_hf(out_dir, device):
    from transformers import AutoModelForCausalLM
    model, info = AutoModelForCausalLM.from_pretrained(out_dir, torch_dtype=torch.float32, output_loading_info=True)
    return model.float().to(device).eval(), info


@torch.no_grad()
def check_parity(model, out_dir, dtype="bfloat16", device="cpu", seq_len=64, gen_tokens=20, tol=1e-3):
    # both sides run in fp32 on the same rounded weights, so any gap is a layout bug
    ref = rounded_copy(model, dtypes[dtype]).to(device)
    hf, info = load_hf(out_dir, device)
    idx = torch.randint(0, model.cfg.vocab_size, (2, seq_len), generator=torch.Generator().manual_seed(0)).to(device)
    ours, _ = ref(idx, all_logits=True)
    theirs = hf(input_ids=idx).logits.float()
    diff = (ours - theirs).abs().max().item()
    top1 = (ours.argmax(-1) == theirs.argmax(-1)).float().mean().item()
    prompt = idx[:1, :16]
    a, b = ref.generate(prompt, gen_tokens, temperature=0), prompt
    for _ in range(gen_tokens):
        b = torch.cat([b, hf(input_ids=b).logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    missing, unexpected = list(info.get("missing_keys", [])), list(info.get("unexpected_keys", []))
    greedy = bool(torch.equal(a, b))
    return {"max_logit_diff": diff, "top1_agreement": top1, "greedy_match": greedy,
            "missing_keys": missing, "unexpected_keys": unexpected,
            "ok": bool(diff < tol and greedy and not missing and not unexpected)}


def check_vllm(model, out_dir, dtype="bfloat16", prompts=4, seq_len=32, gen_tokens=16):
    from vllm import LLM, SamplingParams
    llm = LLM(model=out_dir, dtype=dtype, skip_tokenizer_init=True, enforce_eager=True, gpu_memory_utilization=0.5)
    idx = torch.randint(0, model.cfg.vocab_size, (prompts, seq_len), generator=torch.Generator().manual_seed(1))
    outs = llm.generate([{"prompt_token_ids": r.tolist()} for r in idx],
                        SamplingParams(temperature=0, max_tokens=gen_tokens, detokenize=False))
    ref = rounded_copy(model, dtypes[dtype]).cuda()
    agree = []
    for r, o in zip(idx, outs):
        ours = ref.generate(r[None].cuda(), gen_tokens, temperature=0)[0, seq_len:].tolist()
        n = 0
        for a, b in zip(ours, list(o.outputs[0].token_ids)):
            if a != b:
                break
            n += 1
        agree.append(n / gen_tokens)
    return {"vllm_prefix_agreement": sum(agree) / len(agree)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=list(dtypes))
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--no_tokenizer", action="store_true")
    ap.add_argument("--max_shard_gb", type=float, default=2.0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--vllm", action="store_true")
    ap.add_argument("--vllm_dtype", default="bfloat16")
    a = ap.parse_args()
    model = load_model(a.ckpt, "cpu")
    tok = None
    if not a.no_tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    export(model, a.out, a.dtype, tok, max_shard_gb=a.max_shard_gb)
    print(f"exported to {a.out}")
    if a.check:
        print(json.dumps(check_parity(model, a.out, a.dtype, a.device), indent=2))
    if a.vllm:
        print(json.dumps(check_vllm(model, a.out, a.vllm_dtype), indent=2))


if __name__ == "__main__":
    main()
