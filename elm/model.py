"""PyTorch implementation of ELM (ExpertLayerModel).

Architecture overview per Transformer block:
  1. RMSNorm + Grouped-Query Causal Self-Attention with Rotary Position Embeddings (RoPE)
     and KV-cache support for fast autoregressive decoding.
  2. RMSNorm + ELMHierarchicalMoE:
     - Stage 1 (Layer 1): Router selects `l1_top_k` (4) SwiGLU Layer-1 experts.
     - Stage 2 (Layer 2): Each selected Layer-1 expert uses its own sub-router to select
       `l2_top_k_per_l1` (4) child SwiGLU Layer-2 experts -> 4 x 4 = 16 active candidates.
     - Stage 3 (Progressive Narrowing Funnel): Learned tournament judges progressively
       prune candidates along `narrowing_schedule` (16 -> 8 -> 4 -> 2 -> 1) until the
       single best expert is chosen, using straight-through finalist softmax gating so
       gradients flow smoothly through all judges, L2 sub-routers, L1 router, and experts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from elm.config import ELMConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (llama.cpp / GGUF standard)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin caches for interleaved (NeoX-half) Rotary Position Embeddings."""
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # [seq_len, half]
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary embeddings to `x` of shape [B, H, T, D]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos.unsqueeze(0).unsqueeze(0).type_as(x)  # [1, 1, T, half]
    s = sin.unsqueeze(0).unsqueeze(0).type_as(x)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def _grouped_swiglu(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    gate_exps: torch.Tensor,
    up_exps: torch.Tensor,
    down_exps: torch.Tensor,
) -> torch.Tensor:
    """Evaluate stacked SwiGLU experts efficiently using contiguous grouped GEMMs.

    Args:
        x: [M, d_model]
        expert_ids: [M] long indices in [0, num_experts - 1]
        gate_exps: [E, d_ff, d_model]
        up_exps:   [E, d_ff, d_model]
        down_exps: [E, d_model, d_ff]

    Returns:
        out: [M, d_model]
    """
    num_experts = gate_exps.shape[0]
    order = torch.argsort(expert_ids, stable=False)
    sorted_ids = expert_ids[order]
    sorted_x = x[order]

    counts = torch.bincount(sorted_ids, minlength=num_experts).tolist()
    chunks = torch.split(sorted_x, counts, dim=0)

    out_chunks: list[torch.Tensor] = []
    for e_idx, (cnt, chunk) in enumerate(zip(counts, chunks)):
        if cnt == 0:
            continue
        h = F.silu(F.linear(chunk, gate_exps[e_idx])) * F.linear(chunk, up_exps[e_idx])
        out_chunks.append(F.linear(h, down_exps[e_idx]))

    out_sorted = torch.cat(out_chunks, dim=0)
    out = torch.empty_like(out_sorted)
    out[order] = out_sorted
    return out


class NarrowingJudge(nn.Module):
    """Tournament judge that scores surviving expert candidates against token context.

    Score(x, h_c) = score(SiLU(ctx_proj(x) + cand_proj(h_c)))
    Uses only plain 2D/1D weight tensors for clean GGUF serialization and quantization.
    """

    def __init__(self, d_model: int, judge_dim: int) -> None:
        super().__init__()
        self.ctx_proj = nn.Linear(d_model, judge_dim, bias=False)
        self.cand_proj = nn.Linear(d_model, judge_dim, bias=False)
        self.score = nn.Linear(judge_dim, 1, bias=False)

    def forward(self, ctx: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """Score K candidate expert outputs for each of N tokens.

        Args:
            ctx: [N, d_model]
            candidates: [N, K, d_model]

        Returns:
            logits: [N, K]
        """
        u = self.ctx_proj(ctx).unsqueeze(1)  # [N, 1, J]
        v = self.cand_proj(candidates)  # [N, K, J]
        return self.score(F.silu(u + v)).squeeze(-1)  # [N, K]


class ELMHierarchicalMoE(nn.Module):
    """Core ExpertLayerModel (ELM) Hierarchical Narrowing Funnel.

    For each token:
      1. Layer 1: Router picks `l1_top_k` (4) Layer-1 experts -> 4 refined branches.
      2. Layer 2: Each chosen Layer-1 expert's sub-router picks `l2_top_k_per_l1` (4)
         child Layer-2 experts -> 4 x 4 = 16 Layer-2 candidates.
      3. Narrowing Funnel: Tournament judges narrow the 16 candidates step by step
         (16 -> 8 -> 4 -> 2 -> 1) until the single best expert wins.
    """

    def __init__(self, config: ELMConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.l1_num = config.l1_num_experts
        self.l1_k = config.l1_top_k
        self.l2_per_l1 = config.l2_experts_per_l1
        self.l2_k = config.l2_top_k_per_l1
        self.l2_total = config.l2_total_experts
        self.schedule = list(config.narrowing_schedule)
        self.temperature = config.narrowing_temperature

        # Stage 1: Layer-1 router & stacked SwiGLU expert weights
        self.l1_router = nn.Linear(config.d_model, config.l1_num_experts, bias=False)
        self.l1_gate_exps = nn.Parameter(
            torch.empty(config.l1_num_experts, config.l1_ffn_dim, config.d_model)
        )
        self.l1_up_exps = nn.Parameter(
            torch.empty(config.l1_num_experts, config.l1_ffn_dim, config.d_model)
        )
        self.l1_down_exps = nn.Parameter(
            torch.empty(config.l1_num_experts, config.d_model, config.l1_ffn_dim)
        )

        # Stage 2: Per-L1 sub-routers & stacked Layer-2 SwiGLU expert weights
        self.l2_routers = nn.Parameter(
            torch.empty(config.l1_num_experts, config.l2_experts_per_l1, config.d_model)
        )
        self.l2_gate_exps = nn.Parameter(
            torch.empty(self.l2_total, config.l2_ffn_dim, config.d_model)
        )
        self.l2_up_exps = nn.Parameter(
            torch.empty(self.l2_total, config.l2_ffn_dim, config.d_model)
        )
        self.l2_down_exps = nn.Parameter(
            torch.empty(self.l2_total, config.d_model, config.l2_ffn_dim)
        )

        # Stage 3: Progressive narrowing tournament judges (e.g. 16->8, 8->4, 4->2, 2->1)
        self.narrow_stages = nn.ModuleList(
            [
                NarrowingJudge(config.d_model, config.narrowing_judge_dim)
                for _ in range(config.num_narrowing_stages)
            ]
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = 1.0 / math.sqrt(self.d_model)
        down_std = std / math.sqrt(2.0 * self.config.n_layers)

        nn.init.normal_(self.l1_router.weight, mean=0.0, std=std * 0.5)
        nn.init.normal_(self.l2_routers, mean=0.0, std=std * 0.5)

        for p in (self.l1_gate_exps, self.l1_up_exps, self.l2_gate_exps, self.l2_up_exps):
            nn.init.normal_(p, mean=0.0, std=std)
        for p in (self.l1_down_exps, self.l2_down_exps):
            nn.init.normal_(p, mean=0.0, std=down_std)

        for judge in self.narrow_stages:
            nn.init.normal_(judge.ctx_proj.weight, mean=0.0, std=std)
            nn.init.normal_(judge.cand_proj.weight, mean=0.0, std=std)
            nn.init.normal_(judge.score.weight, mean=0.0, std=1.0 / math.sqrt(self.config.narrowing_judge_dim))

    def _add_jitter(self, logits: torch.Tensor) -> torch.Tensor:
        if self.training and self.config.router_jitter_noise > 0.0:
            noise = torch.randn_like(logits) * self.config.router_jitter_noise
            return logits + noise
        return logits

    def forward(
        self,
        x: torch.Tensor,
        return_trace: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any] | None]:
        """Run the 3-stage ELM funnel on `x` of shape [B, T, d_model].

        Returns:
            output: [B, T, d_model]
            aux_loss: scalar load-balancing loss across L1 & L2 experts
            z_loss: scalar router/judge logit stability z-loss
            trace: optional routing trace showing L1(4) -> L2(16) -> narrowing -> winner(1)
        """
        B, T, D = x.shape
        N = B * T
        x_flat = x.reshape(N, D)
        device = x.device

        # =====================================================================
        # STAGE 1: Layer 1 Routing (choose 4 Layer-1 experts)
        # =====================================================================
        l1_logits_raw = self.l1_router(x_flat)  # [N, N1]
        l1_logits = self._add_jitter(l1_logits_raw)
        l1_probs = F.softmax(l1_logits.float(), dim=-1)  # [N, N1]
        l1_logp_all = F.log_softmax(l1_logits.float(), dim=-1)

        l1_top_logp, l1_idx = torch.topk(l1_logp_all, k=self.l1_k, dim=-1)  # [N, 4]

        # Run the 4 selected Layer-1 experts on each token
        x_for_l1 = x_flat.unsqueeze(1).expand(N, self.l1_k, D).reshape(N * self.l1_k, D)
        l1_delta = _grouped_swiglu(
            x_for_l1,
            l1_idx.reshape(-1),
            self.l1_gate_exps,
            self.l1_up_exps,
            self.l1_down_exps,
        ).reshape(N, self.l1_k, D)

        # Refined input passed from each Layer-1 expert to its Layer-2 sub-router & children
        l1_refined = x_flat.unsqueeze(1) + l1_delta  # [N, 4, D]

        # L1 load balancing loss (Switch Transformer auxiliary loss)
        l1_one_hot = F.one_hot(l1_idx, num_classes=self.l1_num).float().sum(dim=1) / self.l1_k
        f1 = l1_one_hot.mean(dim=0)  # [N1]
        p1 = l1_probs.mean(dim=0)  # [N1]
        l1_aux_loss = self.l1_num * torch.sum(f1 * p1)
        z_loss = torch.logsumexp(l1_logits_raw.float(), dim=-1).pow(2).mean()

        # =====================================================================
        # STAGE 2: Layer 2 Branching (each of the 4 L1 experts chooses 4 -> 16)
        # =====================================================================
        # Gather the 4 active L1 sub-routers: [N, 4, M2, D]
        r2_weights = self.l2_routers[l1_idx]
        l2_logits_raw = torch.einsum("nkd,nkmd->nkm", l1_refined, r2_weights)  # [N, 4, M2]
        l2_logits = self._add_jitter(l2_logits_raw)
        l2_probs = F.softmax(l2_logits.float(), dim=-1)  # [N, 4, M2]
        l2_logp_all = F.log_softmax(l2_logits.float(), dim=-1)  # [N, 4, M2]

        l2_top_logp, l2_local_idx = torch.topk(l2_logp_all, k=self.l2_k, dim=-1)  # [N, 4, 4]

        # Map (l1_id, l2_local_id) -> global L2 expert ID in [0, N1 * M2 - 1]
        l1_parent_expanded = l1_idx.unsqueeze(-1).expand(N, self.l1_k, self.l2_k)  # [N, 4, 4]
        l2_global_idx = l1_parent_expanded * self.l2_per_l1 + l2_local_idx  # [N, 4, 4]

        # Flatten the 4 x 4 = 16 candidates per token
        C0 = self.l1_k * self.l2_k  # 16
        cand_l2_ids = l2_global_idx.reshape(N, C0)  # [N, 16]
        cand_l1_ids = l1_parent_expanded.reshape(N, C0)  # [N, 16]

        # Cumulative log-score from L1 + L2 routing
        cand_scores = (l1_top_logp.unsqueeze(-1) + l2_top_logp).reshape(N, C0)  # [N, 16]

        # Evaluate all 16 Layer-2 SwiGLU experts; include parent L1 delta for direct L1 gradient
        l1_refined_for_l2 = (
            l1_refined.unsqueeze(2).expand(N, self.l1_k, self.l2_k, D).reshape(N * C0, D)
        )
        l1_delta_for_l2 = (
            l1_delta.unsqueeze(2).expand(N, self.l1_k, self.l2_k, D).reshape(N, C0, D)
        )
        l2_delta = _grouped_swiglu(
            l1_refined_for_l2,
            cand_l2_ids.reshape(-1),
            self.l2_gate_exps,
            self.l2_up_exps,
            self.l2_down_exps,
        ).reshape(N, C0, D)

        # Candidate representations: parent L1 specialization + child L2 specialization
        cand_h = l1_delta_for_l2 + l2_delta  # [N, 16, D]

        # L2 load balancing loss across all N1 * M2 Layer-2 experts
        l2_dispatch_counts = torch.bincount(
            cand_l2_ids.reshape(-1), minlength=self.l2_total
        ).float()
        f2 = l2_dispatch_counts / (N * C0)
        # Expected probability mass per global L2 expert
        # P(l1=e1, l2=e2 | x) summed over the active L1 selections
        l1_sel_probs = torch.gather(l1_probs, 1, l1_idx)  # [N, 4]
        l1_sel_probs_norm = l1_sel_probs / l1_sel_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        weighted_l2_probs = (l1_sel_probs_norm.unsqueeze(-1) * l2_probs).reshape(N, -1)  # [N, 4*M2]
        l2_pool_global_ids = (
            l1_idx.unsqueeze(-1) * self.l2_per_l1
            + torch.arange(self.l2_per_l1, device=device).view(1, 1, -1)
        ).reshape(N, -1)  # [N, 4*M2]
        p2_accum = torch.zeros(self.l2_total, device=device, dtype=torch.float32)
        p2_accum.scatter_add_(0, l2_pool_global_ids.reshape(-1), weighted_l2_probs.reshape(-1))
        p2 = p2_accum / N
        l2_aux_loss = self.l2_total * torch.sum(f2 * p2)

        aux_loss = 0.5 * (l1_aux_loss + l2_aux_loss)
        z_loss = z_loss + torch.logsumexp(l2_logits_raw.float(), dim=-1).pow(2).mean()

        # Optional telemetry trace
        trace: dict[str, Any] | None = None
        if return_trace:
            trace = {
                "l1_experts": l1_idx.detach().reshape(B, T, self.l1_k).cpu(),
                "l2_experts": cand_l2_ids.detach().reshape(B, T, C0).cpu(),
                "l2_parent_l1": cand_l1_ids.detach().reshape(B, T, C0).cpu(),
                "narrowing_rounds": [],
            }

        # =====================================================================
        # STAGE 3: Progressive Narrowing Funnel (16 -> 8 -> 4 -> 2 -> 1)
        # =====================================================================
        cur_h = cand_h  # [N, K, D]
        cur_scores = cand_scores  # [N, K]
        cur_l2_ids = cand_l2_ids  # [N, K]
        cur_l1_ids = cand_l1_ids  # [N, K]

        final_out: torch.Tensor | None = None
        for stage_idx, judge in enumerate(self.narrow_stages):
            k_in = self.schedule[stage_idx]
            k_out = self.schedule[stage_idx + 1]

            judge_logits_raw = judge(x_flat, cur_h)  # [N, k_in]
            judge_logits = self._add_jitter(judge_logits_raw)
            z_loss = z_loss + 0.25 * torch.logsumexp(judge_logits_raw.float(), dim=-1).pow(2).mean()

            stage_scores = cur_scores + F.log_softmax(judge_logits.float(), dim=-1)

            if k_out > 1:
                top_scores, top_pos = torch.topk(stage_scores, k=k_out, dim=-1)  # [N, k_out]
                gather_h_idx = top_pos.unsqueeze(-1).expand(N, k_out, D)
                cur_h = torch.gather(cur_h, 1, gather_h_idx)
                cur_scores = top_scores
                cur_l2_ids = torch.gather(cur_l2_ids, 1, top_pos)
                cur_l1_ids = torch.gather(cur_l1_ids, 1, top_pos)

                if trace is not None:
                    trace["narrowing_rounds"].append(
                        {
                            "from_k": k_in,
                            "to_k": k_out,
                            "surviving_l2": cur_l2_ids.detach().reshape(B, T, k_out).cpu(),
                            "surviving_l1": cur_l1_ids.detach().reshape(B, T, k_out).cpu(),
                            "scores": cur_scores.detach().reshape(B, T, k_out).cpu(),
                        }
                    )
            else:
                # Final tournament round (e.g. 2 -> 1): select the SINGLE best expert!
                # Straight-through finalist softmax gate keeps forward output equal to the
                # exact winning expert while backpropagating gradients into every judge & router.
                finalist_probs = F.softmax(stage_scores / max(self.temperature, 1e-4), dim=-1)
                best_pos = torch.argmax(stage_scores, dim=-1, keepdim=True)  # [N, 1]
                best_prob = torch.gather(finalist_probs, 1, best_pos)  # [N, 1]
                best_score = torch.gather(stage_scores, 1, best_pos)  # [N, 1]

                best_h = torch.gather(
                    cur_h, 1, best_pos.unsqueeze(-1).expand(N, 1, D)
                ).squeeze(1)  # [N, D]
                winner_l2 = torch.gather(cur_l2_ids, 1, best_pos).squeeze(1)
                winner_l1 = torch.gather(cur_l1_ids, 1, best_pos).squeeze(1)

                st_gate = (1.0 + best_prob - best_prob.detach()).type_as(best_h)  # [N, 1]
                final_out = best_h * st_gate

                if trace is not None:
                    trace["narrowing_rounds"].append(
                        {
                            "from_k": k_in,
                            "to_k": 1,
                            "surviving_l2": winner_l2.detach().reshape(B, T, 1).cpu(),
                            "surviving_l1": winner_l1.detach().reshape(B, T, 1).cpu(),
                            "scores": best_score.detach().reshape(B, T, 1).cpu(),
                        }
                    )
                    trace["winner_l2"] = winner_l2.detach().reshape(B, T).cpu()
                    trace["winner_l1"] = winner_l1.detach().reshape(B, T).cpu()
                    trace["winner_confidence"] = best_prob.detach().reshape(B, T).cpu()

        assert final_out is not None
        return final_out.reshape(B, T, D), aux_loss, z_loss, trace


class ELMAttention(nn.Module):
    """Grouped-Query Causal Self-Attention with RoPE and KV-cache support."""

    def __init__(self, config: ELMConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.kv_groups = self.n_heads // self.n_kv_heads
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        new_cache = (k, v)

        # Expand KV heads for Grouped-Query Attention
        if self.kv_groups > 1:
            k_attn = k.repeat_interleave(self.kv_groups, dim=1)
            v_attn = v.repeat_interleave(self.kv_groups, dim=1)
        else:
            k_attn, v_attn = k, v

        # Causal attention (is_causal only applies when Q and K have matching length & no past cache)
        use_causal_flag = kv_cache is None and T > 1
        attn_mask: torch.Tensor | None = None
        if kv_cache is not None and T > 1:
            total_k = k_attn.shape[2]
            past_len = total_k - T
            mask = torch.ones((T, total_k), device=x.device, dtype=torch.bool).tril(diagonal=past_len)
            attn_mask = mask

        out = F.scaled_dot_product_attention(
            q,
            k_attn,
            v_attn,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=use_causal_flag,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(out), new_cache


class ELMBlock(nn.Module):
    """Single ELM Transformer block: Attention + ELM Hierarchical Expert Funnel."""

    def __init__(self, config: ELMConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = ELMAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.elm = ELMHierarchicalMoE(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_trace: bool = False,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        dict[str, Any] | None,
    ]:
        attn_out, new_cache = self.attn(self.attn_norm(x), cos, sin, kv_cache=kv_cache)
        x = x + attn_out
        elm_out, aux_loss, z_loss, trace = self.elm(self.ffn_norm(x), return_trace=return_trace)
        x = x + elm_out
        return x, new_cache, aux_loss, z_loss, trace


@dataclass
class ELMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None
    lm_loss: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    z_loss: torch.Tensor | None = None
    kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    traces: list[dict[str, Any]] | None = None


class ELMForCausalLM(nn.Module):
    """Complete Causal Language Model built on the ELM (ExpertLayerModel) architecture."""

    def __init__(self, config: ELMConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embd = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([ELMBlock(config) for _ in range(config.n_layers)])
        self.output_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        if config.tie_word_embeddings:
            self.output = None
        else:
            self.output = nn.Linear(config.d_model, config.vocab_size, bias=False)

        cos, sin = precompute_rope_cache(config.context_length, config.head_dim, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_backbone_weights()

    def _init_backbone_weights(self) -> None:
        std = 1.0 / math.sqrt(self.config.d_model)
        nn.init.normal_(self.token_embd.weight, mean=0.0, std=std)
        if self.output is not None:
            nn.init.normal_(self.output.weight, mean=0.0, std=std)
        for blk in self.blocks:
            for proj in (blk.attn.q_proj, blk.attn.k_proj, blk.attn.v_proj):
                nn.init.normal_(proj.weight, mean=0.0, std=std)
            nn.init.normal_(
                blk.attn.o_proj.weight,
                mean=0.0,
                std=std / math.sqrt(2.0 * self.config.n_layers),
            )

    def _get_rope(self, seq_len: int, past_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        needed = past_len + seq_len
        if needed > self.rope_cos.shape[0]:
            cos, sin = precompute_rope_cache(
                needed, self.config.head_dim, self.config.rope_theta, device=device
            )
            self.rope_cos = cos
            self.rope_sin = sin
        return (
            self.rope_cos[past_len:needed].to(device),
            self.rope_sin[past_len:needed].to(device),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        return_trace: bool = False,
    ) -> ELMOutput:
        B, T = input_ids.shape
        past_len = kv_caches[0][0].shape[2] if kv_caches is not None else 0
        cos, sin = self._get_rope(T, past_len, input_ids.device)

        h = self.token_embd(input_ids)
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        traces: list[dict[str, Any]] = []

        total_aux = torch.tensor(0.0, device=input_ids.device, dtype=torch.float32)
        total_z = torch.tensor(0.0, device=input_ids.device, dtype=torch.float32)

        for layer_idx, block in enumerate(self.blocks):
            layer_cache = kv_caches[layer_idx] if kv_caches is not None else None
            h, next_cache, aux_loss, z_loss, trace = block(
                h, cos, sin, kv_cache=layer_cache, return_trace=return_trace
            )
            if use_cache:
                new_caches.append(next_cache)
            if return_trace and trace is not None:
                traces.append(trace)
            total_aux = total_aux + aux_loss
            total_z = total_z + z_loss

        total_aux = total_aux / len(self.blocks)
        total_z = total_z / len(self.blocks)

        h = self.output_norm(h)
        if self.output is not None:
            logits = self.output(h)
        else:
            logits = F.linear(h, self.token_embd.weight)

        loss: torch.Tensor | None = None
        lm_loss: torch.Tensor | None = None
        if targets is not None:
            lm_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
            )
            loss = (
                lm_loss
                + self.config.aux_loss_coef * total_aux
                + self.config.z_loss_coef * total_z
            )

        return ELMOutput(
            logits=logits,
            loss=loss,
            lm_loss=lm_loss,
            aux_loss=total_aux,
            z_loss=total_z,
            kv_caches=new_caches if use_cache else None,
            traces=traces if return_trace else None,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        eos_token_id: int | None = None,
        return_traces: bool = False,
    ) -> tuple[torch.Tensor, list[list[dict[str, Any]]]]:
        """Autoregressive generation with KV caching and optional per-token expert funnel trace."""
        was_training = self.training
        self.eval()

        if eos_token_id is None:
            eos_token_id = self.config.eos_token_id

        ids = input_ids.clone()
        # Trim prompt if longer than context window
        if ids.shape[1] > self.config.context_length:
            ids = ids[:, -self.config.context_length :]

        step_traces: list[list[dict[str, Any]]] = []
        kv_caches = None

        for step in range(max_new_tokens):
            if kv_caches is None:
                model_in = ids
            else:
                model_in = ids[:, -1:]
                # If KV cache hits context limit, reset cache with sliding window
                if kv_caches[0][0].shape[2] >= self.config.context_length:
                    kv_caches = None
                    model_in = ids[:, -(self.config.context_length - 1) :]

            out = self.forward(
                model_in,
                kv_caches=kv_caches,
                use_cache=True,
                return_trace=return_traces,
            )
            kv_caches = out.kv_caches
            if return_traces and out.traces is not None:
                step_traces.append(out.traces)

            next_logits = out.logits[:, -1, :].float()

            if temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k > 0 and top_k < next_logits.shape[-1]:
                    vals, _ = torch.topk(next_logits, k=top_k, dim=-1)
                    cutoff = vals[:, -1:]
                    next_logits = torch.where(
                        next_logits < cutoff,
                        torch.full_like(next_logits, float("-inf")),
                        next_logits,
                    )
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(next_logits, descending=True, dim=-1)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    remove_mask = cum_probs > top_p
                    remove_mask[:, 1:] = remove_mask[:, :-1].clone()
                    remove_mask[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
                    next_logits = torch.full_like(next_logits, float("-inf"))
                    next_logits.scatter_(1, sorted_idx, sorted_logits)

                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            ids = torch.cat([ids, next_token], dim=1)
            if eos_token_id is not None and ids.shape[0] == 1 and next_token.item() == eos_token_id:
                break

        if was_training:
            self.train()
        return ids, step_traces

    def parameter_summary(self) -> dict[str, int]:
        """Return a breakdown of total vs active parameters per token."""
        total = sum(p.numel() for p in self.parameters())
        l1_exp_params = sum(
            blk.elm.l1_gate_exps.numel()
            + blk.elm.l1_up_exps.numel()
            + blk.elm.l1_down_exps.numel()
            for blk in self.blocks
        )
        l2_exp_params = sum(
            blk.elm.l2_gate_exps.numel()
            + blk.elm.l2_up_exps.numel()
            + blk.elm.l2_down_exps.numel()
            for blk in self.blocks
        )
        l1_active = int(l1_exp_params * (self.config.l1_top_k / self.config.l1_num_experts))
        l2_active = int(l2_exp_params * (self.config.l2_active_candidates / self.config.l2_total_experts))
        shared = total - l1_exp_params - l2_exp_params
        return {
            "total_params": total,
            "active_params_per_token": shared + l1_active + l2_active,
            "shared_backbone_and_router_params": shared,
            "l1_expert_params": l1_exp_params,
            "l2_expert_params": l2_exp_params,
        }
