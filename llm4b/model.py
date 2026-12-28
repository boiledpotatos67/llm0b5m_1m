import math
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def full_precision(device_type):
    if device_type in ("cuda", "cpu"):
        return torch.autocast(device_type=device_type, enabled=False)
    return nullcontext()


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, theta, max_seq_len):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        freqs = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, start, length):
        return self.cos[start:start + length], self.sin[start:start + length]


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    return x * cos + rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps) if cfg.qk_norm else nn.Identity()

    def forward(self, x, cos, sin, cache=None):
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin).to(v.dtype)
        k = apply_rope(k, cos, sin).to(v.dtype)
        past = 0
        if cache is not None:
            if "k" in cache:
                past = cache["k"].shape[2]
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if past == 0:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif t == 1:
            y = F.scaled_dot_product_attention(q, k, v)
        else:
            mask = torch.ones(t, past + t, dtype=torch.bool, device=x.device).tril(diagonal=past)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(y.transpose(1, 2).reshape(b, t, self.n_heads * self.head_dim))


class DenseMLP(nn.Module):
    def __init__(self, d_model, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden, bias=False)
        self.up_proj = nn.Linear(d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_experts, self.top_k, self.norm_topk_prob = cfg.n_experts, cfg.top_k, cfg.norm_topk_prob
        d, h = cfg.d_model, cfg.expert_hidden
        self.gate = nn.Linear(d, cfg.n_experts, bias=False)
        self.gate_proj = nn.Parameter(torch.empty(cfg.n_experts, h, d))
        self.up_proj = nn.Parameter(torch.empty(cfg.n_experts, h, d))
        self.down_proj = nn.Parameter(torch.empty(cfg.n_experts, d, h))
        self.register_buffer("count_accum", torch.zeros(cfg.n_experts, dtype=torch.long), persistent=False)

    def route(self, x):
        with full_precision(x.device.type):
            logits = F.linear(x.float(), self.gate.weight.float())
        probs = logits.softmax(dim=-1)
        topk_w, topk_idx = probs.topk(self.top_k, dim=-1)
        if self.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        return logits, probs, topk_w, topk_idx

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        n_tokens = x.shape[0]
        logits, probs, topk_w, topk_idx = self.route(x)
        flat_e = topk_idx.reshape(-1)
        flat_w = topk_w.reshape(-1)
        flat_t = torch.arange(n_tokens, device=x.device).repeat_interleave(self.top_k)
        order = torch.argsort(flat_e, stable=True)
        token_ids = flat_t[order]
        counts = torch.zeros(self.n_experts, dtype=torch.long, device=x.device)
        counts.scatter_add_(0, flat_e, torch.ones_like(flat_e))
        xs = x[token_ids]
        outs, start = [], 0
        for e, c in enumerate(counts.tolist()):
            seg = xs[start:start + c]  # may be empty; keeps every expert in the graph
            start += c
            hidden = F.silu(F.linear(seg, self.gate_proj[e])) * F.linear(seg, self.up_proj[e])
            outs.append(F.linear(hidden, self.down_proj[e]))
        ys = torch.cat(outs, dim=0).float() * flat_w[order].unsqueeze(-1)
        out = torch.zeros(n_tokens, shape[-1], device=x.device, dtype=torch.float32)
        out.index_add_(0, token_ids, ys)
        frac_tokens = counts.float() / (n_tokens * self.top_k)
        aux = self.n_experts * (frac_tokens * probs.mean(dim=0)).sum()  # 1.0 when balanced
        z = torch.logsumexp(logits, dim=-1).pow(2).mean()
        if self.training:
            self.count_accum += counts.detach()
        return out.reshape(shape).to(x.dtype), aux, z


class DecoderLayer(nn.Module):
    def __init__(self, cfg, layer_idx):
        super().__init__()
        self.is_moe = layer_idx not in cfg.dense_layers
        self.input_layernorm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.mlp = MoE(cfg) if self.is_moe else DenseMLP(cfg.d_model, cfg.dense_ffn_hidden)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache)
        h = self.post_attention_layernorm(x)
        if self.is_moe:
            m, aux, z = self.mlp(h)
            return x + m, aux, z
        return x + self.mlp(h), None, None


def _ce_chunk(h, w, t):
    return F.cross_entropy(F.linear(h, w).float(), t, ignore_index=-100, reduction="sum")


def chunked_cross_entropy(h, w, targets, chunk=8192):
    total = torch.zeros((), device=h.device, dtype=torch.float32)
    for i in range(0, h.size(0), chunk):
        hc, tc = h[i:i + chunk], targets[i:i + chunk]
        if torch.is_grad_enabled() and hc.requires_grad:
            total = total + checkpoint(_ce_chunk, hc, w, tc, use_reentrant=False)
        else:
            total = total + _ce_chunk(hc, w, tc)
    return total / (targets != -100).sum().clamp(min=1)


def sample_next(logits, temperature, top_p):
    logits = logits.float()
    if temperature <= 0:
        return logits.argmax(-1, keepdim=True)
    probs = (logits / temperature).softmax(-1)
    sp, si = probs.sort(descending=True)
    sp[(sp.cumsum(-1) - sp) > top_p] = 0
    return si.gather(-1, torch.multinomial(sp / sp.sum(-1, keepdim=True), 1))


class MoETransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([DecoderLayer(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.rotary = RotaryEmbedding(cfg.head_dim, cfg.rope_theta, cfg.max_seq_len)
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        std = self.cfg.init_std
        out_std = std / math.sqrt(2 * self.cfg.n_layers)  # smaller init for residual outputs
        for name, p in self.named_parameters():
            if p.dim() == 1:
                continue
            nn.init.normal_(p, 0.0, out_std if name.endswith(("o_proj.weight", "down_proj.weight", "down_proj")) else std)

    def output_weight(self):
        return self.embed_tokens.weight if self.cfg.tie_embeddings else self.lm_head.weight

    def forward(self, idx, targets=None, all_logits=False, cache=None):
        _, t = idx.shape
        start = cache[0]["k"].shape[2] if cache is not None and "k" in cache[0] else 0
        assert start + t <= self.cfg.max_seq_len, "sequence longer than max_seq_len"
        cos, sin = self.rotary(start, t)
        x = self.embed_tokens(idx)
        aux_total = torch.zeros((), device=idx.device)
        z_total = torch.zeros((), device=idx.device)
        n_moe = 0
        for i, layer in enumerate(self.layers):
            x, aux, z = layer(x, cos, sin, None if cache is None else cache[i])
            if aux is not None:
                aux_total, z_total, n_moe = aux_total + aux, z_total + z, n_moe + 1
        x = self.norm(x)
        if targets is None:
            h = x if all_logits else x[:, -1:, :]
            return F.linear(h, self.output_weight()), None
        aux_loss, z_loss = aux_total / max(n_moe, 1), z_total / max(n_moe, 1)
        ce = chunked_cross_entropy(x.reshape(-1, x.size(-1)), self.output_weight(), targets.reshape(-1))
        loss = ce + self.cfg.aux_loss_coef * aux_loss + self.cfg.router_z_loss_coef * z_loss
        return loss, {"ce": ce.detach(), "aux": aux_loss.detach(), "z": z_loss.detach()}

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_p=0.95, eos_id=None, use_cache=True):
        max_len = self.cfg.max_seq_len
        cache = [{} for _ in self.layers] if use_cache else None
        logits, _ = self(idx[:, -max_len:], cache=cache)
        for i in range(max_new_tokens):
            nxt = sample_next(logits[:, -1, :], temperature, top_p)
            idx = torch.cat([idx, nxt], dim=1)
            if (eos_id is not None and bool((nxt == eos_id).all())) or i == max_new_tokens - 1:
                break
            if use_cache:
                if cache[0]["k"].shape[2] >= max_len:
                    break
                logits, _ = self(nxt, cache=cache)
            else:
                logits, _ = self(idx[:, -max_len:])
        return idx


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    inactive = 0
    for layer in model.layers:
        if layer.is_moe:
            m = layer.mlp
            per_expert = m.gate_proj[0].numel() + m.up_proj[0].numel() + m.down_proj[0].numel()
            inactive += (m.n_experts - m.top_k) * per_expert
    return total, total - inactive
