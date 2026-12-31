import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

align = 16
hidden_out = ("o_proj.weight", "down_proj.weight", "down_proj")
expert_suffixes = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def compute_dtype(x):
    try:
        if torch.is_autocast_enabled(x.device.type):
            return torch.get_autocast_dtype(x.device.type)
    except (RuntimeError, TypeError):
        pass
    return x.dtype


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dt = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(dt)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, theta):
        super().__init__()
        self.head_dim, self.theta = head_dim, theta
        self.register_buffer("inv_freq", torch.empty(head_dim // 2), persistent=False)
        self.reset()

    def reset(self):
        idx = torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=self.inv_freq.device)
        with torch.no_grad():
            self.inv_freq.copy_(1.0 / (self.theta ** (idx / self.head_dim)))

    def forward(self, start, length):
        dev = self.inv_freq.device
        with torch.autocast(dev.type, enabled=False):
            t = torch.arange(start, start + length, device=dev, dtype=torch.float32)
            f = torch.outer(t, self.inv_freq.float())
            emb = torch.cat([f, f], dim=-1)
            return emb.cos(), emb.sin()


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


def apply_rope(q, k, cos, sin):
    cos, sin = cos.to(q.dtype)[None, None], sin.to(q.dtype)[None, None]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def band_mask(qstart, t, kstart, kend, window, device):
    q = torch.arange(qstart, qstart + t, device=device)[:, None]
    k = torch.arange(kstart, kend, device=device)[None, :]
    return (k <= q) & (q - k < window)


class Attention(nn.Module):
    def __init__(self, cfg, window=0):
        super().__init__()
        self.n_heads, self.n_kv, self.hd, self.window = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, window
        d = cfg.d_model
        self.q_proj = nn.Linear(d, self.n_heads * self.hd, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv * self.hd, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.hd, d, bias=False)
        self.q_norm = RMSNorm(self.hd, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.hd, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, cache=None):
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, self.n_heads, self.hd)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, t, self.n_kv, self.hd)).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        past = 0
        if cache is not None:
            past = cache.get("pos", 0)
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            # local layers only ever need the last window-1 keys again
            keep = k.shape[2] if not self.window else max(self.window - 1, 0)
            cut = max(k.shape[2] - keep, 0)
            cache["k"], cache["v"], cache["pos"] = k[:, :, cut:], v[:, :, cut:], past + t
        n = past + t
        kstart = n - k.shape[2]
        rep = self.n_heads // self.n_kv
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        pad = cache.get("pad") if cache is not None else None
        if pad is not None:
            # left-padded batch: pad keys are hidden; a pad query sees only itself so no row is fully masked
            ok = band_mask(past, t, kstart, n, self.window or n + 1, x.device)
            kpos = torch.arange(kstart, n, device=x.device)
            diag = kpos[None, :] == torch.arange(past, n, device=x.device)[:, None]
            ok = ok[None] & ((kpos[None, None, :] >= pad[:, None, None]) | diag[None])
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=ok[:, None])
        elif self.window and n > self.window:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=band_mask(past, t, kstart, n, self.window, x.device))
        elif past == 0:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif t == 1:
            y = F.scaled_dot_product_attention(q, k, v)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=band_mask(past, t, kstart, n, n, x.device))
        return self.o_proj(y.transpose(1, 2).reshape(b, t, -1))


class DenseMLP(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.gate_proj = nn.Linear(d, h, bias=False)
        self.up_proj = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def gmm(a, b, offs):
    fn = getattr(torch, "_grouped_mm", None) or F.grouped_mm
    return fn(a, b, offs=offs)


def gmm_reference(a, b, offs):
    outs, start = [], 0
    for g, end in enumerate(offs.tolist()):
        outs.append(a[start:end] @ b[g])
        start = end
    return torch.cat(outs)


def loop_experts(xs, counts, wg, wu, wd):
    outs = []
    for e, chunk in enumerate(xs.split(counts.tolist())):
        h = F.silu(F.linear(chunk, wg[e])) * F.linear(chunk, wu[e])
        outs.append(F.linear(h, wd[e]))
    return torch.cat(outs)


def grouped_experts(xs, counts, wg, wu, wd, mm=gmm):
    dt = compute_dtype(xs)
    n, e = xs.shape[0], counts.numel()
    # each expert's rows padded to a multiple of 16 (min 16) for the kernel
    padded = ((counts + align - 1) // align).clamp(min=1) * align
    ends = padded.cumsum(0)
    first = counts.cumsum(0) - counts
    owner = torch.repeat_interleave(torch.arange(e, device=xs.device), counts, output_size=n)
    pos = (ends - padded)[owner] + torch.arange(n, device=xs.device) - first[owner]
    buf = xs.new_zeros(int(ends[-1]), xs.shape[1], dtype=dt).index_copy(0, pos, xs.to(dt))
    offs = ends.to(torch.int32)
    h = F.silu(mm(buf, wg.to(dt).transpose(1, 2), offs)) * mm(buf, wu.to(dt).transpose(1, 2), offs)
    return mm(h, wd.to(dt).transpose(1, 2), offs)[pos]


class AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, out_splits, in_splits, group):
        ctx.out_splits, ctx.in_splits, ctx.group = out_splits, in_splits, group
        x = x.contiguous()
        out = x.new_empty((sum(out_splits),) + tuple(x.shape[1:]))
        dist.all_to_all_single(out, x, out_splits, in_splits, group=group)
        return out

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        out = grad.new_empty((sum(ctx.in_splits),) + tuple(grad.shape[1:]))
        dist.all_to_all_single(out, grad, ctx.in_splits, ctx.out_splits, group=ctx.group)
        return out, None, None, None


class MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        e, d, h = cfg.n_experts, cfg.d_model, cfg.expert_hidden
        self.n_experts, self.top_k, self.norm_topk = e, cfg.top_k, cfg.norm_topk_prob
        self.router, self.bias_speed = cfg.router, cfg.bias_update_speed
        self.balance_scope = getattr(cfg, "balance_scope", "micro")
        self.gate = nn.Linear(d, e, bias=False)
        self.gate_proj = nn.Parameter(torch.empty(e, h, d))
        self.up_proj = nn.Parameter(torch.empty(e, h, d))
        self.down_proj = nn.Parameter(torch.empty(e, d, h))
        self.shared = DenseMLP(d, h * cfg.shared_experts) if cfg.shared_experts else None
        self.register_buffer("count_accum", torch.zeros(e), persistent=False)
        self.register_buffer("step_counts", torch.zeros(e), persistent=False)
        self.register_buffer("expert_bias", torch.zeros(e), persistent=cfg.router == "sigmoid")
        self.impl = "loop"
        self.ep_size, self.ep_rank, self.ep_group = 1, 0, None

    def route(self, x):
        with torch.autocast(x.device.type, enabled=False):
            logits = F.linear(x.float(), self.gate.weight.float())
            if self.router == "sigmoid":
                scores = logits.sigmoid()
                # bias only picks experts; weights come from the raw scores
                idx = (scores + self.expert_bias).topk(self.top_k, dim=-1).indices
                w = scores.gather(-1, idx)
            else:
                scores = logits.softmax(-1)
                w, idx = scores.topk(self.top_k, dim=-1)
            if self.norm_topk:
                w = w / w.sum(-1, keepdim=True)
        return w, idx, scores, logits

    def balance_loss(self, idx, scores, counts, batch):
        e = self.n_experts
        if self.router == "sigmoid":
            s = (scores / scores.sum(-1, keepdim=True)).view(batch, -1, e)
            hits = F.one_hot(idx, e).sum(1).view(batch, -1, e).float()
            return (hits.mean(1) * e / self.top_k * s.mean(1)).sum(-1).mean()
        f = counts.float()
        # a7: expert frequencies summed over every gpu (global-batch balancing, as in qwen3-moe)
        if self.balance_scope == "global" and self.training and dist.is_available() and dist.is_initialized():
            dist.all_reduce(f)
        return e * (f / f.sum().clamp(min=1.0) * scores.mean(0)).sum()

    def experts(self, xs, counts):
        args = (xs, counts, self.gate_proj, self.up_proj, self.down_proj)
        if self.impl == "grouped":
            return grouped_experts(*args)
        if self.impl == "grouped_ref":
            return grouped_experts(*args, mm=gmm_reference)
        return loop_experts(*args)

    def ep_experts(self, xs, counts):
        ep, g = self.ep_size, self.ep_group
        el = self.n_experts // ep
        send = counts.view(ep, el).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=g)
        in_splits, out_splits = send.sum(1).tolist(), recv.sum(1).tolist()
        xr = AllToAll.apply(xs, out_splits, in_splits, g)
        owner = torch.arange(el, device=xs.device).repeat(ep)
        eid = torch.repeat_interleave(owner, recv.flatten(), output_size=xr.shape[0])
        order = eid.argsort(stable=True)
        y = self.experts(xr[order], recv.sum(0))
        y = y.new_empty(y.shape).index_copy(0, order, y)
        return AllToAll.apply(y, in_splits, out_splits, g)

    def forward(self, x):
        shape = x.shape
        batch = shape[0] if x.dim() == 3 else 1
        x = x.reshape(-1, shape[-1])
        w, idx, scores, logits = self.route(x)
        flat = idx.flatten()
        counts = torch.bincount(flat, minlength=self.n_experts)
        aux = self.balance_loss(idx, scores, counts, batch)
        z = torch.logsumexp(logits, -1).pow(2).mean()
        order = flat.argsort(stable=True)
        tok = order // self.top_k
        xs = x[tok].to(compute_dtype(x))
        ys = self.ep_experts(xs, counts) if self.ep_size > 1 else self.experts(xs, counts)
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        out.index_add_(0, tok, ys.float() * w.flatten()[order].unsqueeze(-1))
        if self.shared is not None:
            out = out + self.shared(x).float()
        return out.to(x.dtype).view(shape), aux, z, counts


class DecoderLayer(nn.Module):
    def __init__(self, cfg, layer_idx, dense=False, kind=None):
        super().__init__()
        self.layer_idx = layer_idx
        kind = kind or cfg.attn_pattern[layer_idx % len(cfg.attn_pattern)]
        self.input_layernorm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, cfg.sliding_window if kind == "local" else 0)
        self.post_attention_layernorm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.is_moe = not dense and layer_idx not in cfg.dense_layers
        self.mlp = MoE(cfg) if self.is_moe else DenseMLP(cfg.d_model, cfg.dense_ffn_hidden)
        self.ac = False

    def block(self, x, cos, sin, cache=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache)
        h = self.post_attention_layernorm(x)
        if self.is_moe:
            y, aux, z, counts = self.mlp(h)
            return x + y, aux, z, counts
        return x + self.mlp(h), None, None, None

    def forward(self, x, cos, sin, cache=None):
        if self.ac and self.training and cache is None and torch.is_grad_enabled():
            return checkpoint(self.block, x, cos, sin, use_reentrant=False)
        return self.block(x, cos, sin, cache)


class MTPBlock(nn.Module):
    # deepseek-v3 style multi-token prediction; training only, dropped at export
    def __init__(self, cfg, depth):
        super().__init__()
        d = cfg.d_model
        self.norm_h = RMSNorm(d, cfg.rms_norm_eps)
        self.norm_e = RMSNorm(d, cfg.rms_norm_eps)
        self.proj = nn.Linear(2 * d, d, bias=False)
        self.block = DecoderLayer(cfg, cfg.n_layers + depth, dense=True, kind="global")
        self.norm = RMSNorm(d, cfg.rms_norm_eps)

    def forward(self, h, emb, cos, sin):
        h = self.proj(torch.cat([self.norm_h(h), self.norm_e(emb)], dim=-1))
        h = self.block(h, cos, sin)[0]
        return h, self.norm(h)


def _ce_chunk(h, w, y):
    return F.cross_entropy(F.linear(h, w).float(), y, reduction="sum")


def chunked_cross_entropy(x, w, targets, chunk=8192):
    h, y = x.reshape(-1, x.shape[-1]), targets.reshape(-1)
    total = torch.zeros((), dtype=torch.float32, device=h.device)
    for i in range(0, h.shape[0], chunk):
        total = total + checkpoint(_ce_chunk, h[i:i + chunk], w, y[i:i + chunk], use_reentrant=False)
    return total / y.numel()


def sample_next(logits, temperature=0.8, top_p=0.95):
    if temperature <= 0:
        return logits.argmax(-1, keepdim=True)
    probs = (logits.float() / temperature).softmax(-1)
    sp, si = probs.sort(-1, descending=True)
    sp = sp * ((sp.cumsum(-1) - sp) < top_p)
    return si.gather(-1, torch.multinomial(sp / sp.sum(-1, keepdim=True), 1))


class MoETransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([DecoderLayer(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.rotary = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.mtp = nn.ModuleList([MTPBlock(cfg, i) for i in range(cfg.mtp_depth)]) if cfg.mtp_depth else None
        self.mtp_weight = cfg.mtp_loss_weight
        self.reset_parameters()

    def reset_parameters(self):
        std = self.cfg.init_std
        out_std = std / math.sqrt(2 * self.cfg.n_layers)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.dim() == 1:
                    p.fill_(1.0)
                else:
                    p.normal_(0.0, out_std if name.endswith(hidden_out) else std)
        self.reset_buffers()

    def reset_buffers(self):
        self.rotary.reset()
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, MoE):
                    m.count_accum.zero_()
                    m.step_counts.zero_()
                    m.expert_bias.zero_()

    def output_weight(self):
        return self.embed_tokens.weight if self.cfg.tie_embeddings else self.lm_head.weight

    def _track(self, mlp, counts):
        if self.training:
            c = counts.float()
            mlp.count_accum += c
            if mlp.router == "sigmoid":
                mlp.step_counts += c

    def forward(self, idx, targets=None, all_logits=False, cache=None):
        t = idx.shape[1]
        start = cache[0].get("pos", 0) if cache is not None else 0
        cos, sin = self.rotary(start, t)
        x = self.embed_tokens(idx)
        aux = z = None
        n_moe = 0
        for i, layer in enumerate(self.layers):
            x, a, zz, counts = layer(x, cos, sin, None if cache is None else cache[i])
            if a is not None:
                aux = a if aux is None else aux + a
                z = zz if z is None else z + zz
                n_moe += 1
                self._track(layer.mlp, counts)
        h = x
        x = self.norm(x)
        w = self.output_weight()
        if targets is None:
            return F.linear(x if all_logits else x[:, -1:], w), None
        ce = chunked_cross_entropy(x, w, targets)
        zero = torch.zeros_like(ce)
        aux = aux / n_moe if n_moe else zero
        z = z / n_moe if n_moe else zero
        coef = self.cfg.seq_aux_coef if self.cfg.router == "sigmoid" else self.cfg.aux_loss_coef
        loss = ce + coef * aux + self.cfg.router_z_loss_coef * z
        mtp = zero
        if self.mtp is not None:
            losses = []
            for k, m in enumerate(self.mtp, start=1):
                if t - k < 1:
                    break
                h, hn = m(h[:, :-1], self.embed_tokens(idx[:, k:]), cos[:t - k], sin[:t - k])
                losses.append(chunked_cross_entropy(hn, w, targets[:, k:]))
            if losses:
                mtp = torch.stack(losses).mean()
                loss = loss + self.mtp_weight * mtp
        return loss, {"ce": ce.detach(), "aux": aux.detach(), "z": z.detach(), "mtp": mtp.detach()}

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_p=0.95, eos_id=None, use_cache=True):
        was = self.training
        self.eval()
        cache = [{} for _ in self.layers] if use_cache else None
        out, inp = idx, idx
        for _ in range(max_new_tokens):
            logits, _ = self(inp if use_cache else out, cache=cache)
            nxt = sample_next(logits[:, -1], temperature, top_p)
            out = torch.cat([out, nxt], dim=1)
            inp = nxt
            if eos_id is not None and bool((nxt == eos_id).all()):
                break
        self.train(was)
        return out


def moe_layers(model):
    return [l.mlp for l in model.layers if l.is_moe]


def count_parameters(model):
    total = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("mtp."))
    experts = sum(p.numel() for m in moe_layers(model) for p in (m.gate_proj, m.up_proj, m.down_proj))
    return total, total - experts + experts * model.cfg.top_k // model.cfg.n_experts


def init_local(model, seed=0, rank=0, ep_rank=0):
    # init after to_empty: each rank fills its own shard; expert replicas share a seed per ep rank
    std = model.cfg.init_std
    out_std = std / math.sqrt(2 * model.cfg.n_layers)
    first = next(model.parameters())
    dev = (first.to_local() if hasattr(first, "to_local") else first).device
    g_main = torch.Generator(device=dev).manual_seed(seed + 7919 * (rank + 1))
    g_exp = torch.Generator(device=dev).manual_seed(seed + 104729 * (ep_rank + 1))
    with torch.no_grad():
        for name, p in model.named_parameters():
            t = p.to_local() if hasattr(p, "to_local") else p
            if p.dim() == 1:
                t.fill_(1.0)
                continue
            g = g_exp if name.endswith(expert_suffixes) else g_main
            t.normal_(0.0, out_std if name.endswith(hidden_out) else std, generator=g)
    model.reset_buffers()


def grouped_supported(device, dtype):
    device = torch.device(device)
    if device.type != "cuda":
        return False
    try:
        a = torch.randn(32, 16, device=device, dtype=dtype, requires_grad=True)
        w = torch.randn(2, 8, 16, device=device, dtype=dtype, requires_grad=True)
        gmm(a, w.transpose(1, 2), torch.tensor([16, 32], device=device, dtype=torch.int32)).sum().backward()
        return True
    except Exception:
        return False


def set_expert_impl(model, impl="auto", device=None, dtype=torch.bfloat16):
    if impl == "auto":
        impl = "grouped" if device is not None and grouped_supported(device, dtype) else "loop"
    for m in moe_layers(model):
        m.impl = impl
    return impl


def set_activation_checkpointing(model, mode="none", every=2):
    for i, layer in enumerate(model.layers):
        layer.ac = mode == "full" or (mode == "selective" and i % every == 0)


# batch 8: mean ce over tokens that are not -100, smaller chunks for t4 memory
from torch.utils.checkpoint import checkpoint as _ckpt


def _masked_ce_chunk(h, w, y):
    return F.cross_entropy(F.linear(h, w).float(), y, ignore_index=-100, reduction="sum")


def chunked_cross_entropy(x, w, targets, chunk=2048):
    h = x.reshape(-1, x.size(-1))
    y = targets.reshape(-1)
    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.size(0), chunk):
        total = total + _ckpt(_masked_ce_chunk, h[i:i + chunk], w, y[i:i + chunk], use_reentrant=False)
    return total / (y != -100).sum().clamp(min=1)
