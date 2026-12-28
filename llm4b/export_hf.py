import argparse
import copy
import json
import os

import torch

from .config import ModelConfig
from .model import MoETransformer

dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
expert_keys = ("gate_proj", "up_proj", "down_proj")


def hf_config(cfg, dtype, bos_id, eos_id):
    return {
        "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
        "vocab_size": cfg.vocab_size, "hidden_size": cfg.d_model,
        "intermediate_size": cfg.dense_ffn_hidden, "moe_intermediate_size": cfg.expert_hidden,
        "num_hidden_layers": cfg.n_layers, "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.n_kv_heads, "head_dim": cfg.head_dim, "hidden_act": "silu",
        "max_position_embeddings": cfg.max_seq_len, "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta, "rope_scaling": None,
        "rope_parameters": {"rope_type": "default", "rope_theta": cfg.rope_theta},
        "attention_bias": False, "attention_dropout": 0.0, "use_qk_norm": cfg.qk_norm,
        "use_sliding_window": False, "sliding_window": None, "max_window_layers": cfg.n_layers,
        "decoder_sparse_step": 1, "mlp_only_layers": list(cfg.dense_layers),
        "num_experts": cfg.n_experts, "num_experts_per_tok": cfg.top_k,
        "norm_topk_prob": cfg.norm_topk_prob, "output_router_logits": False, "router_aux_loss_coef": 0.001,
        "tie_word_embeddings": cfg.tie_embeddings, "bos_token_id": bos_id, "eos_token_id": eos_id,
        "initializer_range": cfg.init_std, "use_cache": True, "torch_dtype": dtype, "dtype": dtype,
    }


def hf_state_dict(model, dtype):
    out = {}
    for name, t in model.state_dict().items():
        t = t.detach().to(dtypes[dtype])
        parts = name.split(".")
        if len(parts) == 4 and parts[0] == "layers" and parts[2] == "mlp" and parts[3] in expert_keys:
            for e in range(t.shape[0]):
                out[f"model.layers.{parts[1]}.mlp.experts.{e}.{parts[3]}.weight"] = t[e].clone().contiguous()
        elif name.startswith("lm_head."):
            out[name] = t.clone().contiguous()
        else:
            out["model." + name] = t.clone().contiguous()
    return out


def save_shards(tensors, out_dir, max_shard_bytes):
    from safetensors.torch import save_file
    shards, cur, size = [], {}, 0
    for k, t in tensors.items():
        n = t.numel() * t.element_size()
        if cur and size + n > max_shard_bytes:
            shards.append(cur)
            cur, size = {}, 0
        cur[k] = t
        size += n
    shards.append(cur)
    if len(shards) == 1:
        save_file(shards[0], os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
        return
    weight_map = {}
    for i, shard in enumerate(shards, 1):
        fname = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, os.path.join(out_dir, fname), metadata={"format": "pt"})
        weight_map.update({k: fname for k in shard})
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)


def export(model, out_dir, dtype="bfloat16", tokenizer=None, bos_id=151643, eos_id=151643, max_shard_gb=2.0):
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.endswith(".safetensors") or f == "model.safetensors.index.json":
            os.remove(os.path.join(out_dir, f))  # drop stale shards from an earlier export
    save_shards(hf_state_dict(model, dtype), out_dir, int(max_shard_gb * 1e9))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(hf_config(model.cfg, dtype, bos_id, eos_id), f, indent=2)
    with open(os.path.join(out_dir, "generation_config.json"), "w") as f:
        json.dump({"bos_token_id": bos_id, "eos_token_id": eos_id, "do_sample": True,
                   "temperature": 0.6, "top_p": 0.95}, f, indent=2)
    if tokenizer:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(tokenizer).save_pretrained(out_dir)


def rounded_copy(model, dtype):
    ref = copy.deepcopy(model).float().eval()
    if dtype != "float32":
        with torch.no_grad():
            for p in ref.parameters():
                p.copy_(p.to(dtypes[dtype]).float())
    return ref


def load_hf(out_dir, device="cpu"):
    from transformers import AutoModelForCausalLM
    try:
        m, info = AutoModelForCausalLM.from_pretrained(out_dir, dtype=torch.float32, output_loading_info=True)
    except TypeError:
        m, info = AutoModelForCausalLM.from_pretrained(out_dir, torch_dtype=torch.float32, output_loading_info=True)
    return m.float().to(device).eval(), (info if isinstance(info, dict) else {})


@torch.no_grad()
def check_parity(model, out_dir, dtype="float32", device="cpu", seq_len=64, gen_tokens=20, seed=0):
    ref = rounded_copy(model, dtype).to(device)
    hf, info = load_hf(out_dir, device)
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, model.cfg.vocab_size, (2, seq_len), generator=g).to(device)
    a, _ = ref(x, all_logits=True)
    b = hf(input_ids=x).logits.float()
    prompt = x[:1, :16]
    ours = ref.generate(prompt, gen_tokens, temperature=0)
    theirs = prompt
    for _ in range(gen_tokens):
        theirs = torch.cat([theirs, hf(input_ids=theirs).logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    missing = [k for k in info.get("missing_keys", []) if not (model.cfg.tie_embeddings and k == "lm_head.weight")]
    r = {"max_logit_diff": (a - b).abs().max().item(),
         "top1_agreement": (a.argmax(-1) == b.argmax(-1)).float().mean().item(),
         "greedy_match": torch.equal(ours, theirs),
         "missing_keys": list(missing), "unexpected_keys": list(info.get("unexpected_keys", []))}
    r["ok"] = r["greedy_match"] and r["top1_agreement"] >= 0.999 and not r["missing_keys"] and not r["unexpected_keys"]
    return r


@torch.no_grad()
def check_vllm(model, out_dir, run_dtype, gen_tokens=16, n_prompts=4, seed=0):
    from vllm import LLM, SamplingParams
    g = torch.Generator().manual_seed(seed)
    prompts = torch.randint(0, model.cfg.vocab_size, (n_prompts, 16), generator=g)
    llm = LLM(model=out_dir, dtype=run_dtype, enforce_eager=True, skip_tokenizer_init=True, gpu_memory_utilization=0.5)
    params = SamplingParams(temperature=0.0, max_tokens=gen_tokens, ignore_eos=True, detokenize=False)
    outs = llm.generate([{"prompt_token_ids": p.tolist()} for p in prompts], params)
    ref = rounded_copy(model, run_dtype).to("cuda")
    agree = []
    for p, o in zip(prompts, outs):
        ours = ref.generate(p[None].cuda(), gen_tokens, temperature=0)[0, 16:].tolist()
        theirs = list(o.outputs[0].token_ids)
        n = 0
        while n < min(len(ours), len(theirs)) and ours[n] == theirs[n]:
            n += 1
        agree.append(n / gen_tokens)
    return {"vllm_greedy_prefix_agreement": sum(agree) / len(agree)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",
