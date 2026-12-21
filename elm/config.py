"""Configuration and model presets for ELM (ExpertLayerModel)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ELMConfig:
    """Configuration for ELM (ExpertLayerModel).

    Each ELM Transformer block executes a 3-stage Hierarchical Expert Funnel:
      1. Layer 1 routing: chooses `l1_top_k` (default 4) experts from `l1_num_experts`.
      2. Layer 2 branching: each chosen L1 expert chooses `l2_top_k_per_l1` (default 4)
         child experts from its pool of `l2_experts_per_l1`, yielding
         `l1_top_k * l2_top_k_per_l1` (default 16) Layer-2 candidate experts.
      3. Progressive narrowing: tournament judges narrow the 16 candidates step-by-step
         along `narrowing_schedule` (default [16, 8, 4, 2, 1]) until 1 best expert wins.
    """

    # Core transformer backbone
    vocab_size: int = 4096
    context_length: int = 512
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    dropout: float = 0.0
    tie_word_embeddings: bool = True

    # Stage 1: Layer 1 Experts (choose 4)
    l1_num_experts: int = 8
    l1_top_k: int = 4
    l1_ffn_dim: int = 128

    # Stage 2: Layer 2 Child Experts (each L1 chooses 4 -> 16 total)
    l2_experts_per_l1: int = 6
    l2_top_k_per_l1: int = 4
    l2_ffn_dim: int = 128

    # Stage 3: Progressive Narrowing Funnel (16 -> 8 -> 4 -> 2 -> 1)
    narrowing_schedule: list[int] = field(default_factory=lambda: [16, 8, 4, 2, 1])
    narrowing_judge_dim: int = 64
    narrowing_temperature: float = 1.0

    # Training regularization & routing stability
    router_jitter_noise: float = 0.02
    aux_loss_coef: float = 0.02
    z_loss_coef: float = 1e-3

    # Special token IDs (stored alongside model/GGUF)
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0
    unk_token_id: int = 3

    def __post_init__(self) -> None:
        self.narrowing_schedule = [int(x) for x in self.narrowing_schedule]
        self.validate()

    def validate(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})."
            )
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim (d_model // n_heads) must be even for RoPE.")
        if self.l1_num_experts < self.l1_top_k:
            raise ValueError(
                f"l1_num_experts ({self.l1_num_experts}) must be >= l1_top_k ({self.l1_top_k})."
            )
        if self.l2_experts_per_l1 < self.l2_top_k_per_l1:
            raise ValueError(
                f"l2_experts_per_l1 ({self.l2_experts_per_l1}) must be >= "
                f"l2_top_k_per_l1 ({self.l2_top_k_per_l1})."
            )
        expected_initial = self.l1_top_k * self.l2_top_k_per_l1
        if not self.narrowing_schedule or len(self.narrowing_schedule) < 2:
            raise ValueError("narrowing_schedule must contain at least 2 entries (e.g. [16, 8, 4, 2, 1]).")
        if self.narrowing_schedule[0] != expected_initial:
            raise ValueError(
                f"narrowing_schedule[0] ({self.narrowing_schedule[0]}) must equal "
                f"l1_top_k * l2_top_k_per_l1 ({expected_initial})."
            )
        if self.narrowing_schedule[-1] != 1:
            raise ValueError(
                f"narrowing_schedule[-1] ({self.narrowing_schedule[-1]}) must be 1 "
                "(narrows down until the single best expert is chosen)."
            )
        for prev, nxt in zip(self.narrowing_schedule[:-1], self.narrowing_schedule[1:]):
            if nxt >= prev or nxt < 1:
                raise ValueError(
                    f"narrowing_schedule must be strictly decreasing to 1, got {self.narrowing_schedule}."
                )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def l2_total_experts(self) -> int:
        return self.l1_num_experts * self.l2_experts_per_l1

    @property
    def l2_active_candidates(self) -> int:
        return self.l1_top_k * self.l2_top_k_per_l1

    @property
    def num_narrowing_stages(self) -> int:
        return len(self.narrowing_schedule) - 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ELMConfig:
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> ELMConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> ELMConfig:
        """Return a ready-to-train ELM configuration preset.

        All weight dimensions are multiples of 32 for clean GGUF Q8_0 / Q4_0 quantization.
        """
        presets: dict[str, dict[str, Any]] = {
            "nano": dict(
                vocab_size=2048,
                context_length=256,
                d_model=128,
                n_layers=2,
                n_heads=4,
                n_kv_heads=2,
                l1_num_experts=6,
                l1_top_k=4,
                l1_ffn_dim=64,
                l2_experts_per_l1=4,
                l2_top_k_per_l1=4,
                l2_ffn_dim=64,
                narrowing_schedule=[16, 8, 4, 2, 1],
                narrowing_judge_dim=64,
            ),
            "small": dict(
                vocab_size=4096,
                context_length=512,
                d_model=256,
                n_layers=4,
                n_heads=4,
                n_kv_heads=2,
                l1_num_experts=8,
                l1_top_k=4,
                l1_ffn_dim=128,
                l2_experts_per_l1=6,
                l2_top_k_per_l1=4,
                l2_ffn_dim=128,
                narrowing_schedule=[16, 8, 4, 2, 1],
                narrowing_judge_dim=64,
            ),
            "medium": dict(
                vocab_size=8192,
                context_length=1024,
                d_model=512,
                n_layers=8,
                n_heads=8,
                n_kv_heads=4,
                l1_num_experts=8,
                l1_top_k=4,
                l1_ffn_dim=256,
                l2_experts_per_l1=6,
                l2_top_k_per_l1=4,
                l2_ffn_dim=256,
                narrowing_schedule=[16, 8, 4, 2, 1],
                narrowing_judge_dim=128,
            ),
            "large": dict(
                vocab_size=32000,
                context_length=2048,
                d_model=768,
                n_layers=12,
                n_heads=12,
                n_kv_heads=4,
                l1_num_experts=8,
                l1_top_k=4,
                l1_ffn_dim=384,
                l2_experts_per_l1=6,
                l2_top_k_per_l1=4,
                l2_ffn_dim=384,
                narrowing_schedule=[16, 8, 4, 2, 1],
                narrowing_judge_dim=192,
            ),
        }
        key = name.lower().strip()
        if key not in presets:
            raise ValueError(f"Unknown preset '{name}'. Available presets: {list(presets.keys())}")
        cfg_dict = dict(presets[key])
        cfg_dict.update(overrides)
        return cls(**cfg_dict)
