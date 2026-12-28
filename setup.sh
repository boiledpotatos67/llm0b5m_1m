#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p llm4b tests

cat > requirements.txt <<'EOF'
torch>=2.6
numpy
transformers>=4.51
datasets>=3.0
safetensors
pytest
EOF

cat > llm4b/model.py <<'EOF'
import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

align = 16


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


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.n_kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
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
            if "k" in cache:
                past = cache["k"].shape[2]
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        rep = self.n_heads // self.n_kv
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if past == 0:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif t == 1:
            y = F.scaled_dot_product_attention(q, k, v)
        else:
            mask = torch.ones(t, past + t, dtype=torch.bool, device=x.device).tril(diagonal=past)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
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
        self.gate = nn.Linear(d, e, bias=False)
        self.gate_proj = nn.Parameter(torch.empty(e, h, d))
        self.up_proj = nn.Parameter(torch.empty(e, h, d))
        self.down_proj = nn.Parameter(torch.empty(e, d, h))
        self.register_buffer("count_accum", torch.zeros(e), persistent=False)
        self.impl = "loop"
        self.ep_size, self.ep_rank, self.ep_group = 1, 0, None

    def route(self, x):
        with torch.autocast(x.device.type, enabled=False):
            logits = F.linear(x.float(), self.gate.weight.float())
            probs = logits.softmax(-1)
            w, idx = probs.topk(self.top_k, dim=-1)
            if self.norm_topk:
                w = w / w.sum(-1, keepdim=True)
        return w, idx, probs, logits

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
        # received rows are ordered (source rank, local expert); regroup by local expert
        owner = torch.arange(el, device=xs.device).repeat(ep)
        eid = torch.repeat_interleave(owner, recv.flatten(), output_size=xr.shape[0])
        order = eid.argsort(stable=True)
        y = self.experts(xr[order], recv.sum(0))
        y = y.new_empty(y.shape).index_copy(0, order, y)
        return AllToAll.apply(y, in_splits, out_splits, g)

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        w, idx, probs, logits = self.route(x)
        flat = idx.flatten()
        counts = torch.bincount(flat, minlength=self.n_experts)
        aux = self.n_experts * (counts.float() / flat.numel() * probs.mean(0)).sum()
        z = torch.logsumexp(logits, -1).pow(2).mean()
        order = flat.argsort(stable=True)
        tok = order // self.top_k
        xs = x[tok].to(compute_dtype(x))
        ys = self.ep_experts(xs, counts) if self.ep_size > 1 else self.experts(xs, counts)
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        out.index_add_(0, tok, ys.float() * w.flatten()[order].unsqueeze(-1))
        return out.to(x.dtype).view(shape), aux, z, counts


class DecoderLayer(nn.Module):
    def __init__(self, cfg, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.is_moe = layer_idx not in cfg.dense_layers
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
        self.reset_parameters()

    def reset_parameters(self):
        std = self.cfg.init_std
        out_std = std / math.sqrt(2 * self.cfg.n_layers)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.dim() == 1:
                    p.fill_(1.0)
                elif name.endswith(("o_proj.weight", "down_proj.weight", "down_proj")):
                    p.normal_(0.0, out_std)
                else:
                    p.normal_(0.0, std)
        self.rotary.reset()

    def output_weight(self):
        return self.embed_tokens.weight if self.cfg.tie_embeddings else self.lm_head.weight

    def forward(self, idx, targets=None, all_logits=False, cache=None):
        t = idx.shape[1]
        start = cache[0]["k"].shape[2] if cache is not None and "k" in cache[0] else 0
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
                if self.training:
                    layer.mlp.count_accum += counts.float()
        x = self.norm(x)
        if targets is None:
            return F.linear(x if all_logits else x[:, -1:], self.output_weight()), None
        ce = chunked_cross_entropy(x, self.output_weight(), targets)
        if n_moe:
            aux, z = aux / n_moe, z / n_moe
            loss = ce + self.cfg.aux_loss_coef * aux + self.cfg.router_z_loss_coef * z
        else:
            aux = z = torch.zeros_like(ce)
            loss = ce
        return loss, {"ce": ce.detach(), "aux": aux.detach(), "z": z.detach()}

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
    total = sum(p.numel() for p in model.parameters())
    experts = sum(p.numel() for m in moe_layers(model) for p in (m.gate_proj, m.up_proj, m.down_proj))
    return total, total - experts + experts * model.cfg.top_k // model.cfg.n_experts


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
EOF

cat > llm4b/parallel.py <<'EOF'
import os
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

from .model import MoE


@dataclass
class Dist:
    rank: int = 0
    world: int = 1
    local: int = 0
    mode: str = "single"
    ep: int = 1
    ep_rank: int = 0
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    dp_mesh: object = None
    ep_mesh: object = None
    ep_group: object = None
    edp_group: object = None

    @property
    def edp(self):
        return self.world // self.ep

    @property
    def main(self):
        return self.rank == 0


def setup(mode="ddp", ep=1, device="auto"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if "RANK" not in os.environ or world == 1:
        if ep > 1 or mode == "fsdp":
            raise SystemExit("fsdp and expert parallelism need torchrun with 2 or more processes")
        return Dist(device=torch.device(device))
    rank, local = int(os.environ["RANK"]), int(os.environ.get("LOCAL_RANK", "0"))
    if device == "cuda":
        torch.cuda.set_device(local)
        dev = torch.device("cuda", local)
    else:
        dev = torch.device(device)
    dist.init_process_group("nccl" if device == "cuda" else "gloo")
    d = Dist(rank=rank, world=world, local=local, mode=mode, ep=ep, device=dev)
    if mode == "fsdp":
        from torch.distributed.device_mesh import init_device_mesh
        d.dp_mesh = init_device_mesh(dev.type, (world,), mesh_dim_names=("dp",))
    if ep > 1:
        if mode == "ddp":
            raise SystemExit("expert parallelism needs --parallel fsdp")
        make_ep(d)
    return d


def make_ep(d):
    from torch.distributed.device_mesh import init_device_mesh
    if d.world % d.ep:
        raise SystemExit(f"world size {d.world} is not a multiple of ep {d.ep}")
    # ep groups are blocks of consecutive ranks (one node), replicated across nodes
    d.ep_mesh = init_device_mesh(d.device.type, (d.world // d.ep, d.ep), mesh_dim_names=("edp", "ep"))
    d.ep_group = d.ep_mesh.get_group("ep")
    d.edp_group = d.ep_mesh.get_group("edp")
    d.ep_rank = d.rank % d.ep


def moe_modules(model):
    return [m for m in model.modules() if isinstance(m, MoE)]


def expert_names(model):
    return [n for n, _ in model.named_parameters() if n.endswith(("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"))]


def expert_params(model):
    return [p for m in moe_modules(model) for p in (m.gate_proj, m.up_proj, m.down_proj)]


def shard_experts(model, d):
    for m in moe_modules(model):
        if m.n_experts % d.ep:
            raise SystemExit(f"{m.n_experts} experts can't be split over ep={d.ep}")
        el = m.n_experts // d.ep
        lo = d.ep_rank * el
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(m, name, torch.nn.Parameter(getattr(m, name).data[lo:lo + el].clone()))
        m.ep_size, m.ep_rank, m.ep_group = d.ep, d.ep_rank, d.ep_group


def fsdp_api():
    try:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    except ImportError:
        from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
    return fully_shard, MixedPrecisionPolicy


def apply_fsdp(model, d, bf16_params=False):
    fully_shard, mixed = fsdp_api()
    kw = {"mesh": d.dp_mesh}
    if bf16_params:
        kw["mp_policy"] = mixed(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    if d.ep > 1:
        kw["ignored_params"] = set(expert_params(model))
    try:
        for layer in model.layers:
            fully_shard(layer, **kw)
        fully_shard(model, **kw)
    except TypeError as e:
        if "ignored_params" in str(e):
            raise SystemExit("this PyTorch is too old for fsdp + expert parallelism (fully_shard has no ignored_params); upgrade torch") from e
        raise
    return model


def _local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def finish_expert_grads(model, d):
    if d.ep <= 1:
        return
    # expert grads already hold the sum over their ep group; finish the global mean
    for p in expert_params(model):
        if p.grad is None:
            continue
        if d.edp > 1:
            dist.all_reduce(p.grad, group=d.edp_group)
        p.grad.div_(d.world)


def clip_grads(model, max_norm, d):
    experts = set(map(id, expert_params(model))) if d.ep > 1 else set()
    dev = next(model.parameters()).device
    rest = torch.zeros((), device=dev)
    ex = torch.zeros((), device=dev)
    grads = []
    for p in model.parameters():
        if p.grad is None:
            continue
        g = _local(p.grad)
        grads.append(g)
        sq = g.detach().float().pow(2).sum()
        if id(p) in experts:
            ex += sq
        else:
            rest += sq
    if d.mode == "fsdp":
        dist.all_reduce(rest)
    if d.ep > 1:
        dist.all_reduce(ex, group=d.ep_group)
    total = (rest + ex).sqrt()
    if max_norm and max_norm > 0:
        coef = (max_norm / (total + 1e-6)).clamp(max=1.0)
        for g in grads:
            g.mul_(coef.to(g.dtype))
    return total


def full_state(model, d):
    names = set(expert_names(model)) if d.ep > 1 else set()
    out = {}
    for k, v in model.state_dict().items():
        if hasattr(v, "full_tensor"):
            v = v.full_tensor()
        if k in names:
            parts = [torch.empty_like(v) for _ in range(d.ep)]
            dist.all_gather(parts, v.contiguous(), group=d.ep_group)
            v = torch.cat(parts)
        out[k] = v.detach().cpu().clone()
    return out
EOF

cat > llm4b/ckpt.py <<'EOF'
import dataclasses
import glob
import os
import shutil

import torch
import torch.distributed as dist

from . import parallel as par
from .config import ModelConfig
from .model import MoETransformer


def save_pt(out_dir, step, model, opt, scaler, cfg, args, keep=3):
    state = {"model": model.state_dict(), "optimizer": opt.state_dict(),
             "scaler": scaler.state_dict() if scaler else None,
             "step": step, "config": dataclasses.asdict(cfg), "args": args}
    path = os.path.join(out_dir, f"step_{step:07d}.pt")
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    latest = os.path.join(out_dir, "latest.pt")
    shutil.copyfile(path, latest + ".tmp")
    os.replace(latest + ".tmp", latest)
    for old in sorted(glob.glob(os.path.join(out_dir, "step_*.pt")))[:-keep]:
        os.remove(old)


def load_pt(path, model, opt=None, scaler=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    if opt is not None:
        opt.load_state_dict(ck["optimizer"])
    if scaler is not None and ck.get("scaler"):
        scaler.load_state_dict(ck["scaler"])
    return ck


def _expert_dtensor(t, d):
    try:
        from torch.distributed.tensor import DTensor, Replicate, Shard
    except ImportError:
        from torch.distributed._tensor import DTensor, Replicate, Shard
    return DTensor.from_local(t, d.ep_mesh, [Replicate(), Shard(0)], run_check=False)


def _sharded_state(model, opt, d):
    from torch.distributed.checkpoint.state_dict import get_state_dict
    msd, osd = get_state_dict(model, opt)
    wrapped = []
    # expert-parallel tensors are plain local slices; describe them as shards so dcp saves every rank's part
    if d.ep > 1:
        for k in par.expert_names(model):
            msd[k] = _expert_dtensor(msd[k], d)
            wrapped.append((msd, k))
            st = osd["state"].get(k, {})
            for s in ("exp_avg", "exp_avg_sq"):
                if s in st:
                    st[s] = _expert_dtensor(st[s], d)
                    wrapped.append((st, s))
    return msd, osd, wrapped


def save_dcp(out_dir, step, model, opt, cfg, args, d, keep=3):
    import torch.distributed.checkpoint as dcp
    path = os.path.join(out_dir, f"dcp_{step:07d}")
    msd, osd, _ = _sharded_state(model, opt, d)
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=path)
    if d.main:
        torch.save({"step": step, "config": dataclasses.asdict(cfg), "args": args, "world": d.world, "ep": d.ep},
                   os.path.join(path, "extra.pt"))
        tmp = os.path.join(out_dir, "latest_dcp.tmp")
        with open(tmp, "w") as f:
            f.write(os.path.basename(path))
        os.replace(tmp, os.path.join(out_dir, "latest_dcp"))
        for old in sorted(glob.glob(os.path.join(out_dir, "dcp_*")))[:-keep]:
            shutil.rmtree(old, ignore_errors=True)
    dist.barrier()


def load_dcp(path, model, opt, d):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import set_state_dict
    msd, osd, wrapped = _sharded_state(model, opt, d)
    dcp.load({"model": msd, "optim": osd}, checkpoint_id=path)
    for holder, key in wrapped:
        holder[key] = holder[key].to_local()
    set_state_dict(model, opt, model_state_dict=msd, optim_state_dict=osd)
    return torch.load(os.path.join(path, "extra.pt"), map_location="cpu", weights_only=False)


def resolve(path):
    if os.path.isdir(path):
        ptr = os.path.join(path, "latest_dcp")
        if os.path.exists(ptr):
            with open(ptr) as f:
                return os.path.join(path, f.read().strip())
        if os.path.exists(os.path.join(path, "latest.pt")):
            return os.path.join(path, "latest.pt")
    return path


def load_model(path, device="cpu"):
    path = resolve(path)
    if os.path.isdir(path):
        import torch.distributed.checkpoint as dcp
        extra = torch.load(os.path.join(path, "extra.pt"), map_location="cpu", weights_only=False)
        model = MoETransformer(ModelConfig(**extra["config"]))
        sd = {"model": model.state_dict()}
        dcp.load(sd, checkpoint_id=path)
        model.load_state_dict(sd["model"])
    else:
        ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        model = MoETransformer(ModelConfig(**ck["config"]))
        model.load_state_dict(ck["model"])
    return model.to(device).eval()
EOF

cat > llm4b/data.py <<'EOF'
import glob
import os

import numpy as np
import torch


class TokenShards:
    def __init__(self, data_dir, split):
        files = sorted(glob.glob(os.path.join(data_dir, f"{split}_*.bin")))
        if not files:
            raise FileNotFoundError(f"no {split}_*.bin files in {data_dir}")
        self.shards = [np.memmap(f, dtype=np.uint32, mode="r") for f in files]
        self.sizes = np.array([len(s) for s in self.shards], dtype=np.int64)
        self.total = int(self.sizes.sum())

    def window(self, shard, start, seq_len):
        return torch.from_numpy(self.shards[shard][start:start + seq_len + 1].astype(np.int64))

    def sample(self, rng, batch_size, seq_len):
        room = np.maximum(self.sizes - seq_len - 1, 0)
        shard = rng.choice(len(self.shards), size=batch_size, p=room / room.sum())
        start = (rng.random(batch_size) * (room[shard] + 1)).astype(np.int64)
        rows = torch.stack([self.window(int(s), int(i), seq_len) for s, i in zip(shard, start)])
        return rows[:, :-1].contiguous(), rows[:, 1:].contiguous()


def batch_rng(seed, step, micro, rank):
    return np.random.default_rng([seed, step, micro, rank])


class OnePass:
    # every seq_len window is visited once per epoch, in a seeded order derived from the sample index
    def __init__(self, shards, seq_len, seed):
        self.shards, self.seq_len, self.seed = shards, seq_len, seed
        per = (shards.sizes - 1) // seq_len
        self.starts = np.concatenate([[0], np.cumsum(per)])
        self.n = int(self.starts[-1])
        if self.n == 0:
            raise ValueError("not enough tokens for one window")
        self._epoch, self._perm = None, None

    def get(self, g):
        epoch, pos = divmod(int(g), self.n)
        if epoch != self._epoch:
            self._epoch, self._perm = epoch, np.random.default_rng([self.seed, epoch]).permutation(self.n)
        w = int(self._perm[pos])
        s = int(np.searchsorted(self.starts, w, side="right") - 1)
        return self.shards.window(s, (w - int(self.starts[s])) * self.seq_len, self.seq_len)

    def batch(self, first, batch_size):
        rows = torch.stack([self.get(first + i) for i in range(batch_size)])
        return rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
EOF

cat > llm4b/train.py <<'EOF'
import argparse
import dataclasses
import math
import os
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist

from . import ckpt
from . import parallel as par
from .config import get_config
from .data import OnePass, TokenShards, batch_rng
from .model import MoETransformer, count_parameters, moe_layers, set_activation_checkpointing, set_expert_impl


def lr_at(step, total, peak, warmup, decay_fraction):
    if step < warmup:
        return peak * (step + 1) / warmup
    start = int(total * (1 - decay_fraction))
    if step < start:
        return peak
    return peak * max(0.0, 1 - (step - start) / max(1, total - start))


def build_optimizer(model, lr, weight_decay, fused=False, separate=()):
    sep = set(map(id, separate))
    decay, plain, other = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in sep:
            other.append(p)
        elif p.dim() < 2 or "embed_tokens" in n:
            plain.append(p)
        else:
            decay.append(p)
    groups = [{"params": g, "weight_decay": wd} for g, wd in ((decay, weight_decay), (plain, 0.0), (other, weight_decay)) if g]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)


def train_step(model, opt, batches, amp, scaler, grad_clip, lr, d=None, ddp=False):
    d = d or par.Dist()
    for g in opt.param_groups:
        g["lr"] = lr
    n, tot = len(batches), None
    for i, (x, y) in enumerate(batches):
        with model.no_sync() if ddp and i < n - 1 else nullcontext():
            with amp:
                loss, parts = model(x, y)
            scaled = loss / n
            (scaler.scale(scaled) if scaler else scaled).backward()
        cur = torch.stack([loss.detach(), parts["ce"], parts["aux"], parts["z"]])
        tot = cur if tot is None else tot + cur
    if scaler:
        scaler.unscale_(opt)
    raw = getattr(model, "module", model)
    raw = getattr(raw, "_orig_mod", raw)
    par.finish_expert_grads(raw, d)
    gnorm = par.clip_grads(raw, grad_clip, d)
    if scaler:
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()
    opt.zero_grad(set_to_none=True)
    return tot / n, gnorm


def pick_precision(name, dev):
    if name != "auto":
        return name
    if dev.type == "cuda":
        return "bf16" if torch.cuda.get_device_capability(dev)[0] >= 8 else "fp16"
    return "fp32"


def expert_stats(model, d):
    layers = moe_layers(model)
    if not layers:
        return 0.0, 0.0, 0, True
    counts = torch.stack([m.count_accum for m in layers])
    if d.world > 1:
        dist.all_reduce(counts)
    for m in layers:
        m.count_accum.zero_()
    mean = counts.mean(1).clamp(min=1e-9)
    mx = (counts.max(1).values / mean).max().item()
    mn = (counts.min(1).values / mean).min().item()
    dead = int((counts == 0).sum().item())
    return mx, mn, dead, mx <= 2.0 and mn >= 0.25


@torch.no_grad()
def evaluate(model, val, n_batches, batch_size, seq_len, d, amp, seed):
    model.eval()
    tot = torch.zeros((), device=d.device)
    for i in range(n_batches):
        x, y = val.sample(batch_rng(seed + 7919, 0, i, d.rank), batch_size, seq_len)
        with amp:
            _, parts = model(x.to(d.device), y.to(d.device))
        tot += parts["ce"]
    if d.world > 1:
        dist.all_reduce(tot)
        tot /= d.world
    model.train()
    return (tot / n_batches).item()


def should_stop(out_dir, max_hours, t_start, d):
    stop = os.path.exists(os.path.join(out_dir, "STOP")) or (max_hours > 0 and time.time() - t_start > max_hours * 3600)
    if d.world > 1:
        f = torch.tensor([float(stop)], device=d.device)
        dist.all_reduce(f, op=dist.ReduceOp.MAX)
        stop = bool(f.item())
    return stop


def same_config(saved, cfg):
    if saved != dataclasses.asdict(cfg):
        raise SystemExit("the checkpoint in --out_dir was made with a different model config; use a new --out_dir")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="micro_0p1b")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--micro_batch", type=int, default=8)
    ap.add_argument("--global_batch_tokens", type=int, default=262144)
    ap.add_argument("--train_tokens", type=float, default=1e9)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup_steps", type=int, default=200)
    ap.add_argument("--decay_fraction", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_batches", type=int, default=20)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--keep_checkpoints", type=int, default=3)
    ap.add_argument("--max_hours", type=float, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--parallel", default="ddp", choices=["ddp", "fsdp"])
    ap.add_argument("--ep", type=int, default=1)
    ap.add_argument("--expert_impl", default="auto", choices=["auto", "loop", "grouped"])
    ap.add_argument("--ac", default="none", choices=["none", "selective", "full"])
    ap.add_argument("--ac_every", type=int, default=2)
    ap.add_argument("--fsdp_bf16_params", action="store_true")
    ap.add_argument("--sampler", default="onepass", choices=["onepass", "random"])
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    d = par.setup(args.parallel, args.ep, args.device)
    dev = d.device
    precision = pick_precision(args.precision, dev)
    if d.mode == "fsdp" and precision == "fp16":
        raise SystemExit("fsdp mode has no fp16 loss scaling; use --precision bf16 (A100/L4/H100) or fp32 (T4)")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    amp = torch.autocast(dev.type, dtype=amp_dtype) if amp_dtype else nullcontext()
    scaler = torch.amp.GradScaler("cuda") if precision == "fp16" else None

    cfg = get_config(args.preset)
    torch.manual_seed(args.seed)
    model = MoETransformer(cfg)
    total, active = count_parameters(model)
    set_activation_checkpointing(model, args.ac, args.ac_every)
    if d.ep > 1:
        par.shard_experts(model, d)
    model.to(dev)
    impl = set_expert_impl(model, args.expert_impl, dev, amp_dtype or torch.float32)
    raw = model
    if d.mode == "fsdp":
        par.apply_fsdp(model, d, args.fsdp_bf16_params)
    opt = build_optimizer(raw, args.lr, args.weight_decay, fused=dev.type == "cuda",
                          separate=par.expert_params(raw) if d.ep > 1 else ())

    os.makedirs(args.out_dir, exist_ok=True)
    start = 0
    if d.mode == "fsdp":
        ptr = os.path.join(args.out_dir, "latest_dcp")
        if os.path.exists(ptr):
            extra = ckpt.load_dcp(ckpt.resolve(args.out_dir), raw, opt, d)
            same_config(extra["config"], cfg)
            start = extra["step"] + 1
    else:
        latest = os.path.join(args.out_dir, "latest.pt")
        if os.path.exists(latest):
            ck = ckpt.load_pt(latest, raw, opt, scaler)
            same_config(ck["config"], cfg)
            start = ck["step"] + 1

    ddp = d.mode == "ddp" and d.world > 1
    if ddp:
        from torch.nn.parallel import DistributedDataParallel
        model = DistributedDataParallel(model, device_ids=[d.local] if dev.type == "cuda" else None, broadcast_buffers=False)
    if args.compile and d.mode != "fsdp":
        model = torch.compile(model)

    train_data, val_data = TokenShards(args.data_dir, "train"), TokenShards(args.data_dir, "val")
    per_micro = args.micro_batch * args.seq_len * d.world
    if args.global_batch_tokens % per_micro:
        raise SystemExit(f"--global_batch_tokens must be a multiple of micro_batch*seq_len*gpus = {per_micro}")
    accum = args.global_batch_tokens // per_micro
    steps = max(1, int(args.train_tokens // args.global_batch_tokens))
    sampler = OnePass(train_data, args.seq_len, args.seed) if args.sampler == "onepass" else None

    if d.main:
        print(f"preset={cfg.name} total={total / 1e6:.1f}M active={active / 1e6:.1f}M device={dev.type} amp={precision} "
              f"gpus={d.world} parallel={d.mode} ep={d.ep} experts={impl} ac={args.ac} grad_accum={accum} steps={steps}", flush=True)
        if sampler:
            print(f"sampler=onepass windows={sampler.n:,} epochs={steps * args.global_batch_tokens / (sampler.n * args.seq_len):.2f}", flush=True)
        if start:
            print(f"resumed from step {start - 1}", flush=True)

    def save(step):
        if d.mode == "fsdp":
            ckpt.save_dcp(args.out_dir, step, raw, opt, cfg, vars(args), d, args.keep_checkpoints)
        elif d.main:
            ckpt.save_pt(args.out_dir, step, raw, opt, scaler, cfg, vars(args), args.keep_checkpoints)

    t_start = t_log = time.time()
    seen = 0
    model.train()
    for step in range(start, steps):
        batches = []
        for m in range(accum):
            if sampler:
                x, y = sampler.batch(((step * accum + m) * d.world + d.rank) * args.micro_batch, args.micro_batch)
            else:
                x, y = train_data.sample(batch_rng(args.seed, step, m, d.rank), args.micro_batch, args.seq_len)
            batches.append((x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)))
        lr = lr_at(step, steps, args.lr, args.warmup_steps, args.decay_fraction)
        stats, gnorm = train_step(model, opt, batches, amp, scaler, args.grad_clip, lr, d, ddp)
        seen += args.global_batch_tokens
        gn = gnorm.item()
        if scaler is None and not math.isfinite(gn):
            if d.main:
                print(f"step {step}: non-finite gradient norm, stopping (resume from the last checkpoint with a lower --lr)", flush=True)
            break
        last = step == steps - 1
        if step % args.log_every == 0 or last:
            if d.world > 1:
                dist.all_reduce(stats)
                stats = stats / d.world
            loss, ce, aux, z = stats.tolist()
            mx, mn, dead, ok = expert_stats(raw, d)
            rate = seen / max(time.time() - t_log, 1e-9)
            mem = f" | mem {torch.cuda.max_memory_allocated(dev) / 1e9:.1f}GB" if dev.type == "cuda" else ""
            if d.main:
                print(f"step {step}/{steps} | loss {loss:.4f} ce {ce:.4f} aux {aux:.3f} z {z:.3f} | lr {lr:.2e} | gnorm {gn:.2f} "
                      f"| max/mean {mx:.2f} min/mean {mn:.2f} dead {dead} [{'ok' if ok else 'WATCH'}] | {rate:,.0f} tok/s{mem}", flush=True)
            t_log, seen = time.time(), 0
        if (step + 1) % args.eval_every == 0 or last:
            val = evaluate(model, val_data, args.eval_batches, args.micro_batch, args.seq_len, d, amp, args.seed)
            if d.main:
                print(f"step {step} | val ce {val:.4f}", flush=True)
            t_log = time.time()
        stop = should_stop(args.out_dir, args.max_hours, t_start, d)
        if (step + 1) % args.save_every == 0 or last or stop:
            save(step)
            t_log = time.time()
        if stop:
            if d.main:
                print(f"stopping at step {step} (STOP file or --max_hours)", flush=True)
            break
    if d.world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
EOF

cat > llm4b/export_hf.py <<'EOF'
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


def export(model, out_dir, dtype="bfloat16", tokenizer=None, bos_id=151643, eos_id=151643, max_shard_gb=2.0):
    os.makedirs(out_dir, exist_ok=True)
    for f in glob.glob(os.path.join(out_dir, "model*.safetensors*")):
        os.remove(f)
    save_shards(hf_state_dict(model, dtypes[dtype]), out_dir, max_shard_gb)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(hf_config(model.cfg, dtype, bos_id, eos_id), f, indent=2)
    with open(os.path.join(out_dir, "generation_config.json"), "w") as f:
        json.dump({"bos_token_id": bos_id, "eos_token_id": eos_id, "do_sample": True, "temperature": 0.6, "top_p": 0.95}, f, indent=2)
    if tokenizer is not None:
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
EOF

cat > llm4b/sample.py <<'EOF'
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
EOF

cat > llm4b/dist_check.py <<'EOF'
import argparse
import json
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist

from . import ckpt
from . import parallel as par
from .config import get_config
from .model import MoETransformer
from .train import build_optimizer, train_step

rows, seq_len, lr = 2, 32, 1e-3


def make_batch(step, cfg, world):
    data = torch.randint(0, cfg.vocab_size, (rows * world, seq_len + 1), generator=torch.Generator().manual_seed(1000 + step))
    return data[:, :-1], data[:, 1:]


def mine(t, d):
    return t[d.rank * rows:(d.rank + 1) * rows].to(d.device)


def build(cfg, d, seed=0):
    torch.manual_seed(seed)
    model = MoETransformer(cfg)
    if d.ep > 1:
        par.shard_experts(model, d)
    model.to(d.device)
    if d.mode == "fsdp":
        par.apply_fsdp(model, d)
    opt = build_optimizer(model, lr, 0.1, separate=par.expert_params(model) if d.ep > 1 else ())
    return model, opt


def run(model, opt, cfg, d, steps):
    for s in steps:
        x, y = make_batch(s, cfg, d.world)
        train_step(model, opt, [(mine(x, d), mine(y, d))], nullcontext(), None, 1.0, lr, d)


def reference(cfg, d, steps):
    torch.manual_seed(0)
    ref = MoETransformer(cfg).to(d.device)
    opt = build_optimizer(ref, lr, 0.1)
    for s in steps:
        x, y = make_batch(s, cfg, d.world)
        train_step(ref, opt, [(x.to(d.device), y.to(d.device))], nullcontext(), None, 1.0, lr)
    return {k: v.detach().cpu() for k, v in ref.state_dict().items()}


def max_diff(a, b):
    return max((a[k].float() - b[k].float()).abs().max().item() for k in b)


def case_ep(cfg, d):
    torch.manual_seed(0)
    full = MoETransformer(cfg).to(d.device)
    model, _ = build(cfg, d)
    x, y = make_batch(0, cfg, d.world)
    full(x.to(d.device), y.to(d.device))[0].backward()
    model(mine(x, d), mine(y, d))[0].backward()
    experts = set(par.expert_names(model))
    for n, p in model.named_parameters():
        if n not in experts:
            dist.all_reduce(p.grad)
            p.grad.div_(d.world)
    par.finish_expert_grads(model, d)
    ref = dict(full.named_parameters())
    diff = 0.0
    for n, p in model.named_parameters():
        g = p.grad
        if n in experts:
            parts = [torch.empty_like(g) for _ in range(d.ep)]
            dist.all_gather(parts, g.contiguous(), group=d.ep_group)
            g = torch.cat(parts)
        diff = max(diff, (g - ref[n].grad).abs().max().item())
    return {"max_diff": diff, "ok": diff < 1e-5}


def case_train(cfg, d):
    ref = reference(cfg, d, range(3))
    model, opt = build(cfg, d)
    run(model, opt, cfg, d, range(3))
    diff = max_diff(par.full_state(model, d), ref)
    return {"max_diff": diff, "ok": diff < 1e-4}


def case_dcp(cfg, d, out):
    model, opt = build(cfg, d)
    run(model, opt, cfg, d, range(2))
    ckpt.save_dcp(out, 1, model, opt, cfg, {}, d)
    s2 = par.full_state(model, d)
    run(model, opt, cfg, d, range(2, 4))
    s4 = par.full_state(model, d)
    model2, opt2 = build(cfg, d, seed=1)
    extra = ckpt.load_dcp(os.path.join(out, "dcp_0000001"), model2, opt2, d)
    run(model2, opt2, cfg, d, range(2, 4))
    diff = max_diff(par.full_state(model2, d), s4)
    if d.main:
        torch.save(s2, os.path.join(out, "s2.pt"))
    return {"max_diff": diff, "ok": diff < 1e-5 and extra["step"] == 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=["ep", "fsdp", "fsdp_ep", "dcp"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    d = par.setup("none" if a.case == "ep" else "fsdp", 1 if a.case == "fsdp" else world, a.device)
    os.makedirs(a.out, exist_ok=True)
    # aux loss is a batch-level statistic, so it is switched off to make sharded and single runs comparable
    cfg = get_config("tiny_test", aux_loss_coef=0.0)
    if a.case == "ep":
        res = case_ep(cfg, d)
    elif a.case == "dcp":
        res = case_dcp(cfg, d, a.out)
    else:
        res = case_train(cfg, d)
    res.update(case=a.case, world=d.world, device=str(d.device))
    if d.main:
        with open(os.path.join(a.out, f"{a.case}.json"), "w") as f:
            json.dump(res, f)
        print(json.dumps(res))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
EOF

cat > tests/test_model.py <<'EOF'
import copy
import dataclasses
import math
import os
import re
from contextlib import nullcontext

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from llm4b import ckpt
from llm4b.config import get_config
from llm4b.data import OnePass, TokenShards, batch_rng
from llm4b.model import (MoETransformer, count_parameters, gmm_reference, grouped_experts, grouped_supported,
                         loop_experts, set_activation_checkpointing)
from llm4b.train import build_optimizer, train_step

size_fields = {"name", "d_model", "n_layers", "dense_ffn_hidden", "n_heads", "n_kv_heads", "expert_hidden", "max_seq_len"}


def tiny(**kw):
    return get_config("tiny_test", **kw)


def batch(seed, rows=4, t=32, vocab=1024):
    data = torch.randint(0, vocab, (rows, t + 1), generator=torch.Generator().manual_seed(seed))
    return data[:, :-1], data[:, 1:]


def signature(cfg):
    with torch.device("meta"):
        m = MoETransformer(cfg)
    names = sorted({re.sub(r"layers\.\d+\.", "layers.N.", n) for n, _ in m.named_parameters()})
    kinds = [type(l.mlp).__name__ for l in m.layers]
    fixed = {k: v for k, v in dataclasses.asdict(cfg).items() if k not in size_fields}
    return names, kinds[0], sorted(set(kinds[1:])), fixed


def test_presets_share_one_structure():
    sigs = [signature(get_config(n)) for n in ("micro_0p1b", "mini_0p5b", "4b_a08b")]
    assert sigs[0] == sigs[1] == sigs[2]
    assert sigs[0][1] == "DenseMLP" and sigs[0][2] == ["MoE"]


@pytest.mark.parametrize("name,total,active", [("micro_0p1b", 109.2e6, 67.9e6), ("mini_0p5b", 556.0e6, 192.7e6),
                                               ("4b_a08b", 4.036e9, 0.865e9)])
def test_parameter_counts(name, total, active):
    with torch.device("meta"):
        m = MoETransformer(get_config(name))
    t, a = count_parameters(m)
    assert abs(t - total) / total < 0.01 and abs(a - active) / active < 0.01


def test_causal():
    torch.manual_seed(0)
    m = MoETransformer(tiny()).eval()
    x, _ = batch(1, rows=2)
    x2 = x.clone()
    x2[:, 10] = (x2[:, 10] + 1) % 1024
    with torch.no_grad():
        a, _ = m(x, all_logits=True)
        b, _ = m(x2, all_logits=True)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-5)
    assert not torch.allclose(a[:, 10:], b[:, 10:], atol=1e-5)


def test_router_picks_distinct_experts():
    torch.manual_seed(0)
    moe = MoETransformer(tiny()).layers[1].mlp
    w, idx, _, _ = moe.route(torch.randn(64, 96))
    assert idx.shape == (64, 8)
    assert all(len(set(r.tolist())) == 8 for r in idx)
    assert torch.allclose(w.sum(-1), torch.ones(64), atol=1e-5)


def naive_moe(moe, x):
    w, idx, _, _ = moe.route(x)
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(moe.top_k):
            e = idx[t, j]
            h = F.silu(moe.gate_proj[e] @ x[t]) * (moe.up_proj[e] @ x[t])
            out[t] += w[t, j] * (moe.down_proj[e] @ h)
    return out


@pytest.mark.parametrize("impl", ["loop", "grouped_ref"])
def test_moe_matches_naive_reference(impl):
    torch.manual_seed(0)
    moe = MoETransformer(tiny()).layers[1].mlp
    moe.impl = impl
    x = torch.randn(40, 96)
    with torch.no_grad():
        out, _, _, counts = moe(x)
        ref = naive_moe(moe, x)
    assert torch.allclose(out, ref, atol=1e-5)
    assert int(counts.sum()) == 40 * 8


def test_grouped_padding_matches_loop_with_empty_experts():
    torch.manual_seed(0)
    e, d, h = 8, 24, 16
    wg, wu, wd = torch.randn(e, h, d), torch.randn(e, h, d), torch.randn(e, d, h)
    counts = torch.tensor([0, 5, 17, 0, 1, 33, 16, 0])
    xs = torch.randn(int(counts.sum()), d, requires_grad=True)
    a = loop_experts(xs, counts, wg, wu, wd)
    b = grouped_experts(xs, counts, wg, wu, wd, mm=gmm_reference)
    assert torch.allclose(a, b, atol=1e-4)
    ga, = torch.autograd.grad(a.sum(), xs)
    gb, = torch.autograd.grad(b.sum(), xs)
    assert torch.allclose(ga, gb, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_grouped_kernel_matches_loop_on_gpu():
    dev = torch.device("cuda")
    if not grouped_supported(dev, torch.bfloat16):
        pytest.skip("grouped GEMM kernel not supported on this GPU/PyTorch")
    torch.manual_seed(0)
    e, d, h = 8, 64, 32
    wg, wu = torch.randn(e, h, d, device=dev) * 0.1, torch.randn(e, h, d, device=dev) * 0.1
    wd = torch.randn(e, d, h, device=dev) * 0.1
    counts = torch.tensor([0, 5, 17, 0, 1, 33, 16, 0], device=dev)
    xs = torch.randn(int(counts.sum()), d, device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a = loop_experts(xs, counts, wg, wu, wd).float()
        b = grouped_experts(xs, counts, wg, wu, wd).float()
    assert torch.allclose(a, b, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("impl", ["loop", "grouped_ref"])
def test_every_expert_gets_gradient(impl):
    torch.manual_seed(0)
    moe = MoETransformer(tiny()).layers[1].mlp
    moe.impl = impl
    out, aux, z, _ = moe(torch.randn(512, 96))
    (out.sum() + aux + z).backward()
    for p in (moe.gate_proj, moe.up_proj, moe.down_proj):
        assert (p.grad.flatten(1).abs().sum(1) > 0).all()
    assert moe.gate.weight.grad.abs().sum() > 0


def test_uniform_router_gives_reference_losses():
    torch.manual_seed(0)
    moe = MoETransformer(tiny()).layers[1].mlp
    with torch.no_grad():
        moe.gate.weight.zero_()
        _, aux, z, _ = moe(torch.randn(256, 96))
    assert abs(aux.item() - 1.0) < 1e-5
    assert abs(z.item() - math.log(64) ** 2) < 1e-4


def test_model_memorizes_one_batch():
    torch.manual_seed(0)
    m = MoETransformer(tiny())
    opt = build_optimizer(m, 2e-3, 0.0)
    x, y = batch(0)
    first = None
    for _ in range(150):
        stats, _ = train_step(m, opt, [(x, y)], nullcontext(), None, 1.0, 2e-3)
        first = stats[1].item() if first is None else first
    assert first - stats[1].item() > 2.0


@pytest.mark.parametrize("mode", ["full", "selective"])
def test_activation_checkpointing_changes_nothing(mode):
    torch.manual_seed(0)
    a = MoETransformer(tiny())
    b = copy.deepcopy(a)
    set_activation_checkpointing(b, mode)
    x, y = batch(3)
    la, _ = a(x, y)
    lb, _ = b(x, y)
    la.backward()
    lb.backward()
    assert torch.allclose(la, lb, atol=1e-6)
    for (n, p), q in zip(a.named_parameters(), b.parameters()):
        assert torch.allclose(p.grad, q.grad, atol=1e-5), n
    for x_, y_ in zip(a.layers, b.layers):
        if x_.is_moe:
            assert torch.equal(x_.mlp.count_accum, y_.mlp.count_accum)


def write_shards(tmp, per=5000, shards=2):
    for i in range(shards):
        np.arange(i * per, (i + 1) * per, dtype=np.uint32).tofile(os.path.join(tmp, f"train_{i:03d}.bin"))


def test_random_batches_are_deterministic_and_shifted(tmp_path):
    write_shards(str(tmp_path))
    ds = TokenShards(str(tmp_path), "train")
    x1, y1 = ds.sample(batch_rng(1, 5, 0, 0), 4, 16)
    x2, y2 = ds.sample(batch_rng(1, 5, 0, 0), 4, 16)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert torch.equal(x1[:, 1:], y1[:, :-1])
    assert torch.equal(y1 - x1, torch.ones_like(x1))


def test_onepass_visits_every_window_once(tmp_path):
    write_shards(str(tmp_path))
    ds = TokenShards(str(tmp_path), "train")
    s = OnePass(ds, 16, seed=3)
    firsts = sorted(int(s.get(g)[0]) for g in range(s.n))
    expected = sorted(i * 5000 + k * 16 for i in range(2) for k in range((5000 - 1) // 16))
    assert firsts == expected
    x, y = s.batch(7, 4)
    assert torch.equal(y - x, torch.ones_like(x))


def test_qwen3_tokenizer_special_tokens():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
    except Exception as e:
        pytest.skip(f"tokenizer not available: {e}")
    assert len(tok) == 151669 and tok.eos_token_id == 151643
    for s in ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
              "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"]:
        assert len(tok.encode(s, add_special_tokens=False)) == 1, s
    text = "def f(x):\n    return x  # tab\there\n"
    assert tok.decode(tok.encode(text, add_special_tokens=False)) == text


def _steps(m, opt, steps):
    for s in steps:
        x, y = batch(s)
        train_step(m, opt, [(x, y)], nullcontext(), None, 1.0, 1e-3)


def _fresh(cfg):
    m = MoETransformer(cfg)
    return m, build_optimizer(m, 1e-3, 0.1)


def test_checkpoint_roundtrip_is_exact(tmp_path):
    cfg = tiny()
    torch.manual_seed(0)
    m, o = _fresh(cfg)
    _steps(m, o, range(3))
    ckpt.save_pt(str(tmp_path), 2, m, o, None, cfg, {}, keep=2)
    torch.manual_seed(1)
    m2, o2 = _fresh(cfg)
    ck = ckpt.load_pt(str(tmp_path / "latest.pt"), m2, o2)
    assert ck["step"] == 2
    for k, v in m.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k]), k
    for p, q in zip(m.parameters(), m2.parameters()):
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(o.state[p][key], o2.state[q][key])


def test_resumed_training_matches_uninterrupted(tmp_path):
    cfg = tiny()
    torch.manual_seed(0)
    m, o = _fresh(cfg)
    _steps(m, o, range(3))
    ckpt.save_pt(str(tmp_path), 2, m, o, None, cfg, {}, keep=2)
    _steps(m, o, range(3, 6))
    m2, o2 = _fresh(cfg)
    ckpt.load_pt(str(tmp_path / "latest.pt"), m2, o2)
    _steps(m2, o2, range(3, 6))
    m3, o3 = _fresh(cfg)
    ckpt.load_pt(str(tmp_path / "latest.pt"), m3)
    _steps(m3, o3, range(3, 6))

    def diff(a, b):
        return max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))

    assert diff(m, m2) < 1e-5
    assert diff(m, m3) > 1e-4
EOF

cat > tests/test_export.py <<'EOF'
import os

import pytest
import torch

from llm4b.config import get_config
from llm4b.model import MoETransformer


def model():
    torch.manual_seed(0)
    return MoETransformer(get_config("tiny_test")).eval()


def tokens(rows, t):
    return torch.randint(0, 1024, (rows, t), generator=torch.Generator().manual_seed(0))


def test_kv_cache_matches_full_forward():
    m, x = model(), tokens(2, 24)
    with torch.no_grad():
        full, _ = m(x, all_logits=True)
        cache = [{} for _ in m.layers]
        first, _ = m(x[:, :8], all_logits=True, cache=cache)
        assert torch.allclose(first, full[:, :8], atol=1e-4)
        for t in range(8, 24):
            step, _ = m(x[:, t:t + 1], cache=cache)
            assert torch.allclose(step[:, 0], full[:, t], atol=1e-4)


def test_chunked_prefill_matches_full_forward():
    m, x = model(), tokens(2, 24)
    with torch.no_grad():
        full, _ = m(x, all_logits=True)
        cache = [{} for _ in m.layers]
        outs = [m(x[:, i:i + 5], all_logits=True, cache=cache)[0] for i in range(0, 24, 5)]
    assert torch.allclose(torch.cat(outs, 1), full, atol=1e-4)


def test_generate_with_and_without_cache_agree():
    m, x = model(), tokens(1, 10)
    assert torch.equal(m.generate(x, 20, temperature=0), m.generate(x, 20, temperature=0, use_cache=False))


@pytest.mark.parametrize("dtype,shard_gb", [("float32", 2.0), ("bfloat16", 0.001)])
def test_export_matches_transformers(tmp_path, dtype, shard_gb):
    pytest.importorskip("transformers")
    from llm4b.export_hf import check_parity, export
    m = model()
    export(m, str(tmp_path), dtype=dtype, max_shard_gb=shard_gb)
    if shard_gb < 1:
        assert os.path.exists(tmp_path / "model.safetensors.index.json")
    r = check_parity(m, str(tmp_path), dtype=dtype)
    assert r["ok"], r
EOF

cat > tests/test_parallel.py <<'EOF'
import json
import os
import subprocess
import sys

import torch

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_case(case, out, nproc=2):
    device = "cuda" if torch.cuda.device_count() >= nproc else "cpu"
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
           "-m", "llm4b.dist_check", "--case", case, "--out", str(out), "--device", device]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    if device == "cpu":
        env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    r = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
    with open(os.path.join(out, f"{case}.json")) as f:
        return json.load(f)


def test_expert_parallel_matches_single_process(tmp_path):
    r = run_case("ep", tmp_path)
    assert r["ok"], r


def test_fsdp_matches_single_process(tmp_path):
    r = run_case("fsdp", tmp_path)
    assert r["ok"], r


def test_fsdp_with_expert_parallel_matches_single_process(tmp_path):
    r = run_case("fsdp_ep", tmp_path)
    assert r["ok"], r


def test_sharded_checkpoint_resume_and_offline_load(tmp_path):
    r = run_case("dcp", tmp_path)
    assert r["ok"], r
    from llm4b.ckpt import load_model
    got = load_model(str(tmp_path / "dcp_0000001")).state_dict()
    for k, v in torch.load(tmp_path / "s2.pt").items():
        assert torch.equal(got[k], v), k
EOF

echo "update_step3 done"
