import os
import math

import torch


def zeropower(g, steps=5):
    # newton-schulz quintic iteration, approximately orthogonalizes the last two dims
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16() if g.is_cuda and os.environ.get("LLM0B_MUON_NS_FP32") != "1" else g.float()
    flip = x.size(-2) > x.size(-1)
    if flip:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    if flip:
        x = x.mT
    return x.to(g.dtype)


def muon_params(model):
    return [p for n, p in model.named_parameters()
            if p.requires_grad and p.dim() >= 2 and "embed_tokens" not in n and "lm_head" not in n
            and not n.endswith("mlp.gate.weight")]


def _local_rows(full, p):
    mesh = p.device_mesh
    chunks = full.chunk(mesh.size(), dim=0)
    r = mesh.get_local_rank()
    return chunks[r] if r < len(chunks) else full[:0]


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, momentum=0.95, nesterov=True, weight_decay=0.1, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay,
                                      ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(p.grad)
                buf = st["momentum_buffer"]
                buf.mul_(mom).add_(p.grad)
                u = p.grad.add(buf, alpha=mom) if group["nesterov"] else buf
                sharded = hasattr(u, "full_tensor")
                o = zeropower(u.full_tensor() if sharded else u, group["ns_steps"])
                # moonlight scaling keeps the update rms close to adamw's
                o = o * (0.2 * math.sqrt(max(o.size(-2), o.size(-1))))
                if sharded:
                    o = _local_rows(o, p)
                tgt = p.to_local() if sharded else p
                tgt.mul_(1 - lr * wd)
                tgt.add_(o, alpha=-lr)
        return None


class Combined:
    def __init__(self, *optimizers):
        self.optimizers = list(optimizers)

    @property
    def param_groups(self):
        return [g for o in self.optimizers for g in o.param_groups]

    @property
    def state(self):
        st = {}
        for o in self.optimizers:
            st.update(o.state)
        return st

    def step(self, closure=None):
        for o in self.optimizers:
            o.step()

    def zero_grad(self, set_to_none=True):
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return [o.state_dict() for o in self.optimizers]

    def load_state_dict(self, sd):
        for o, s in zip(self.optimizers, sd):
            o.load_state_dict(s)
