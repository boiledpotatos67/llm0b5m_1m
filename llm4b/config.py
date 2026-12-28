"""Model presets. Every preset is the same architecture (work doc §2.1, baseline v0);
only the size numbers change. tiny_test exists only so unit tests run fast on a laptop."""
from dataclasses import dataclass, field
from typing import List


@dataclass
class ModelConfig:
    name: str = "micro_0p1b"
    vocab_size: int = 151936            # Qwen3 tokenizer, padded
    d_model: int = 384
    n_layers: int = 6
    dense_layers: List[int] = field(default_factory=lambda: [0])
    dense_ffn_hidden: int = 1024
    n_heads: int = 3
    n_kv_heads: int = 1
    head_dim: int = 128
    qk_norm: bool = True
    rope_theta: float = 1.0e6
    max_seq_len: int = 4096
    n_experts: int = 64
    top_k: int = 8
    expert_hidden: int = 128
    norm_topk_prob: bool = True
    aux_loss_coef: float = 0.01
    router_z_loss_coef: float = 1.0e-3
    rms_norm_eps: float = 1.0e-6
    tie_embeddings: bool = True
    init_std: float = 0.02

    def __post_init__(self):
        assert self.n_heads % self.n_kv_heads == 0, "query heads must be a multiple of KV heads"
        assert 0 < self.top_k <= self.n_experts
        assert all(0 <= i < self.n_layers for i in self.dense_layers)


PRESETS = {
    "tiny_test": dict(vocab_size=1024, d_model=96, n_layers=3, dense_ffn_hidden=128,
                      n_heads=3, n_kv_heads=1, head_dim=32, expert_hidden=16, max_seq_len=256),
    "micro_0p1b": dict(d_model=384, n_layers=6, dense_ffn_hidden=1024,
                       n_heads=3, n_kv_heads=1, expert_hidden=128),
    "mini_0p5b": dict(d_model=768, n_layers=12, dense_ffn_hidden=2048,
                      n_heads=6, n_kv_heads=2, expert_hidden=256),
    "4b_a08b": dict(d_model=1536, n_layers=25, dense_ffn_hidden=4096,
                    n_heads=12, n_kv_heads=4, expert_hidden=512),
}


def get_config(name: str, **overrides) -> ModelConfig:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    kw = dict(PRESETS[name])
    kw.update(overrides)
    return ModelConfig(name=name, **kw)
