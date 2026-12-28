import yaml

truthy_words = {"1", "true", "yes", "on"}
ablation_keys = {"mtp": "a2_mtp", "sigmoid_bias_balancing": "a3_sigmoid_bias", "shared_expert": "a4_shared_expert",
                 "local_global_attention": "a5_local_global", "experts_128_top16": "a6_fine_experts",
                 "global_balance": "a7_global_balance"}
train_keys = {
    "run.seed": "seed", "run.output_dir": "out_dir", "run.precision": "precision",
    "model.preset": "preset",
    "optim.name": "optimizer", "optim.lr": "lr", "optim.weight_decay": "weight_decay", "optim.schedule": "schedule",
    "optim.warmup_steps": "warmup_steps", "optim.decay_fraction": "decay_fraction", "optim.grad_clip": "grad_clip",
    "optim.global_batch_tokens": "global_batch_tokens", "optim.seq_len": "seq_len", "optim.micro_batch": "micro_batch",
    "parallel.expert_parallel": "ep", "parallel.activation_checkpointing": "ac", "parallel.init": "init",
    "parallel.bf16_params": "fsdp_bf16_params", "parallel.expert_impl": "expert_impl",
    "pretrain.total_tokens": "train_tokens", "pretrain.data": "mix", "pretrain.data_dir": "data_dir",
    "pretrain.mix_stage": "mix_stage", "pretrain.init_from": "init_from", "pretrain.init_mode": "init_mode",
    "logging.log_every": "log_every", "logging.eval_every": "eval_every", "logging.eval_batches": "eval_batches",
    "logging.save_every": "save_every", "logging.keep_checkpoints": "keep_checkpoints",
    "logging.max_hours": "max_hours", "logging.pin_steps": "pin_steps",
    "guard.spike_factor": "spike_factor", "guard.spike_patience": "spike_patience",
    "guard.max_rollbacks": "max_rollbacks", "guard.rollback_lr_scale": "rollback_lr_scale",
}
model_keys = {
    "model.vocab_size": "vocab_size", "model.d_model": "d_model", "model.n_layers": "n_layers",
    "model.dense_layers": "dense_layers", "model.dense_ffn_hidden": "dense_ffn_hidden",
    "model.max_seq_len": "max_seq_len", "model.tie_embeddings": "tie_embeddings",
    "model.attention.n_heads": "n_heads", "model.attention.n_kv_heads": "n_kv_heads",
    "model.attention.head_dim": "head_dim", "model.attention.qk_norm": "qk_norm",
    "model.attention.rope_theta": "rope_theta", "model.attention.pattern": "attn_pattern",
    "model.attention.sliding_window": "sliding_window",
    "model.moe.n_experts": "n_experts", "model.moe.top_k": "top_k", "model.moe.expert_hidden": "expert_hidden",
    "model.moe.shared_experts": "shared_experts", "model.moe.router": "router",
    "model.moe.balance_scope": "balance_scope",
    "model.moe.balancing.aux_loss_coef": "aux_loss_coef", "model.moe.balancing.router_z_loss_coef": "router_z_loss_coef",
    "model.moe.balancing.bias_update_speed": "bias_update_speed", "model.moe.balancing.seq_aux_coef": "seq_aux_coef",
    "model.mtp.depth": "mtp_depth", "model.mtp.loss_weight": "mtp_loss_weight",
}
quiet = ("run.name", "model.variant", "model.tokenizer", "model.moe.dropless", "model.moe.balancing.method",
         "model.mtp.enabled", "pretrain.decision_points", "pretrain.decay_branch_tokens", "pretrain.fim_rate_code",
         "pretrain.long_context", "pretrain.stages")
checked = ("run", "model", "optim", "parallel", "pretrain", "logging", "guard", "ablations")


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def truthy(v):
    return v if isinstance(v, bool) else str(v).strip().lower() in truthy_words


def parse_value(s):
    if not isinstance(s, str):
        return s
    low = s.strip().lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("null", "~"):
        return None
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    try:
        return yaml.safe_load(s)
    except yaml.YAMLError:
        return s


def set_path(d, dotted, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        if not isinstance(d.get(k), dict):
            d[k] = {}
        d = d[k]
    d[keys[-1]] = value


def flatten(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def split_overrides(argv):
    # --a.b.c=value or --a.b.c value are config overrides; everything else is a normal flag
    sets, rest, i = [], [], 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--") and "." in a.split("=", 1)[0]:
            if "=" in a:
                k, v = a[2:].split("=", 1)
            else:
                k, v = a[2:], argv[i + 1]
                i += 1
            sets.append((k, v))
        else:
            rest.append(a)
        i += 1
    return sets, rest


def load(path, argv):
    cfg = load_yaml(path)
    sets, rest = split_overrides(argv)
    for k, v in sets:
        set_path(cfg, k, parse_value(v))
    defaults, model, ablations, unknown, muon = {}, {}, [], [], False
    for k, v in flatten(cfg).items():
        if k in train_keys:
            defaults[train_keys[k]] = v
        elif k in model_keys:
            model[model_keys[k]] = v
        elif k == "parallel.fsdp":
            defaults["parallel"] = "fsdp" if truthy(v) else "ddp"
        elif k.startswith("ablations."):
            name = k.split(".", 1)[1]
            if name == "muon":
                muon = truthy(v)
            elif name in ablation_keys:
                if truthy(v):
                    ablations.append(ablation_keys[name])
            else:
                unknown.append(k)
        elif k.split(".")[0] in checked and not k.startswith(quiet):
            unknown.append(k)
    if muon:
        defaults["optimizer"] = "muon"
    if ablations:
        defaults["ablation"] = ",".join(ablations)
    return cfg, defaults, model, rest, unknown, [k for k, _ in sets]


def parse_sets(items):
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--model_set needs key=value, got {item}")
        k, v = item.split("=", 1)
        out[k.strip()] = v
    return out


def coerce_model(overrides):
    from dataclasses import fields

    from .config import ModelConfig
    types = {f.name: f.type for f in fields(ModelConfig)}
    out = {}
    for k, v in overrides.items():
        if k not in types:
            raise SystemExit(f"unknown model field {k}; fields are {sorted(types)}")
        t, v = types[k], parse_value(v)
        if t is bool:
            v = truthy(v)
        elif t is int:
            v = int(float(v))
        elif t is float:
            v = float(v)
        elif t is list:
            v = list(v)
        else:
            v = str(v)
        out[k] = v
    return out
