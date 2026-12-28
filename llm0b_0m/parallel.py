import os
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

from .model import MoE, expert_suffixes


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
    dist.init_process_group("nccl" if device == "cuda" else "gloo", device_id=torch.device("cuda", local) if device == "cuda" else None)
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
    return [n for n, _ in model.named_parameters() if n.endswith(expert_suffixes)]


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
        for block in model.mtp or []:
            fully_shard(block, **kw)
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


def update_router_bias(model, d):
    # a3: push overloaded experts down and idle ones up, identically on every rank
    layers = [m for m in moe_modules(model) if m.router == "sigmoid"]
    if not layers:
        return
    counts = torch.stack([m.step_counts for m in layers])
    if d.world > 1:
        dist.all_reduce(counts)
    with torch.no_grad():
        for m, c in zip(layers, counts):
            m.expert_bias += m.bias_speed * torch.sign(c.mean() - c)
            m.step_counts.zero_()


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
