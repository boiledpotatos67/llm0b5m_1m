from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    name: str = "custom"
    vocab_size: int = 151936
    d_model: int = 1536
    n_layers: int = 25
    dense_layers: list = field(default_factory=lambda: [0])
    dense_ffn_hidden: int = 4096
    n_heads: int = 12
    n_kv_heads: int = 4
    head_dim: int = 128
    qk_norm: bool = True
    rope_theta: float = 1e6
    max_seq_len: int = 4096
    n_experts: int = 64
    top_k: int = 8
    expert_hidden: int = 512
    norm_topk_prob: bool = True
    aux_loss_coef: float = 0.01
    router_z_loss_coef: float = 1e-3
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = True
    init_std: float = 0.02
    # ablations; defaults are baseline v0
    router: str = "softmax"
    bias_update_speed: float = 1e-3
    seq_aux_coef: float = 1e-4
    shared_experts: int = 0
    attn_pattern: list = field(default_factory=lambda: ["global"])
    sliding_window: int = 2048
    mtp_depth: int = 0
    mtp_loss_weight: float = 0.3
    balance_scope: str = "micro"

    def __post_init__(self):
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be a multiple of n_kv_heads"
        assert 0 < self.top_k <= self.n_experts
        assert all(0 <= i < self.n_layers for i in self.dense_layers)
        assert self.router in ("softmax", "sigmoid")
        assert self.attn_pattern and set(self.attn_pattern) <= {"global", "local"}
        assert self.mtp_depth >= 0 and self.shared_experts >= 0
        assert self.balance_scope in ("micro", "global")


presets = {
    "tiny_test": dict(vocab_size=1024, d_model=96, n_layers=3, dense_ffn_hidden=128, n_heads=3, n_kv_heads=1,
                      head_dim=32, expert_hidden=16, max_seq_len=256),
    "micro_0p1b": dict(d_model=384, n_layers=6, dense_ffn_hidden=1024, n_heads=3, n_kv_heads=1, expert_hidden=128),
    "mini_0p5b": dict(d_model=768, n_layers=12, dense_ffn_hidden=2048, n_heads=6, n_kv_heads=2, expert_hidden=256),
    "4b_a08b": dict(d_model=1536, n_layers=25, dense_ffn_hidden=4096, n_heads=12, n_kv_heads=4, expert_hidden=512),
    "20b_a4b": dict(d_model=2560, n_layers=34, dense_ffn_hidden=8192, n_heads=20, n_kv_heads=4, n_experts=48,
                    expert_hidden=1536),
}
# doc 13 dense controls: every layer dense with ffn = top_k x expert_hidden, so active compute matches the moe preset
presets["micro_dense"] = dict(presets["micro_0p1b"], dense_layers=list(range(6)))
presets["mini_dense"] = dict(presets["mini_0p5b"], dense_layers=list(range(12)))
presets["4b_dense"] = dict(presets["4b_a08b"], dense_layers=list(range(25)))


def ablation_overrides(name, kw):
    e, k, h = kw.get("n_experts", 64), kw.get("top_k", 8), kw.get("expert_hidden", 512)
    table = {
        "a2_mtp": dict(mtp_depth=1),
        "a3_sigmoid_bias": dict(router="sigmoid"),
        "a4_shared_expert": dict(shared_experts=1, n_experts=e - 1),
        "a5_local_global": dict(attn_pattern=["local", "local", "local", "global"]),
        "a6_fine_experts": dict(n_experts=e * 2, top_k=k * 2, expert_hidden=h // 2),
        "a7_global_balance": dict(balance_scope="global"),
    }
    if name not in table:
        raise KeyError(f"unknown ablation {name}; choose from {sorted(table)} (a1 muon is --optimizer muon)")
    return table[name]


def get_config(name, ablation=None, **overrides):
    if name not in presets:
        raise KeyError(f"unknown preset {name}; choose from {sorted(presets)}")
    kw = dict(presets[name], name=name)
    for a in [s for s in (ablation or "").split(",") if s]:
        kw.update(ablation_overrides(a, kw))
        kw["name"] += "+" + a
    kw.update(overrides)
    return ModelConfig(**kw)
