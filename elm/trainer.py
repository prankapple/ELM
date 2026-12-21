"""Easy-to-use training pipeline for ELM (ExpertLayerModel).

Features:
  - Train from a single text file, a folder of text files, or an in-memory corpus
  - Automatic ByteLevel BPE tokenizer training (or reuse existing tokenizer)
  - Fine-tune directly from an existing ExpertLayerModel `.gguf` file
  - AdamW + cosine LR schedule with warmup + gradient clipping + optional AMP
  - Live validation perplexity and L1/L2 expert utilization monitoring
  - Automatic checkpoint saving and GGUF export (`f32`, `f16`, `q8_0`, `q4_0`)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from elm.config import ELMConfig
from elm.gguf_io import load_gguf, save_gguf
from elm.model import ELMForCausalLM
from elm.tokenizer import ELMTokenizer


@dataclass
class TrainConfig:
    steps: int = 300
    batch_size: int = 8
    grad_accum_steps: int = 1
    seq_len: int = 128
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 30
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    eval_interval: int = 50
    eval_batches: int = 10
    log_interval: int = 20
    val_fraction: float = 0.1
    device: str = "auto"
    use_amp: bool = False
    seed: int = 42
    output_dir: str = "runs/elm"
    export_gguf_quant: str = "f16"
    model_name: str = "ELM-ExpertLayerModel"


class PackedTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Packs tokenized corpus into fixed-length causal LM training windows."""

    def __init__(self, token_ids: list[int], seq_len: int, stride: int | None = None) -> None:
        if len(token_ids) < 4:
            raise ValueError("Training corpus is too short; need at least 4 tokens.")
        self.seq_len = min(seq_len, len(token_ids) - 1)
        self.stride = stride or max(1, self.seq_len // 2)
        self.tokens = torch.tensor(token_ids, dtype=torch.long)
        max_start = len(token_ids) - self.seq_len - 1
        self.starts = list(range(0, max_start + 1, self.stride))
        if not self.starts:
            self.starts = [0]

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.starts[idx]
        x = self.tokens[s : s + self.seq_len]
        y = self.tokens[s + 1 : s + self.seq_len + 1]
        return x, y


def load_corpus_texts(data_path: str | Path) -> list[str]:
    """Load training text from a single file or recursively from a directory of text files."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Training data path not found: {path}")

    texts: list[str] = []
    if path.is_file():
        texts.append(path.read_text(encoding="utf-8", errors="replace"))
    else:
        for ext in ("*.txt", "*.md", "*.jsonl", "*.py", "*.csv"):
            for fp in sorted(path.rglob(ext)):
                if fp.is_file():
                    texts.append(fp.read_text(encoding="utf-8", errors="replace"))
    if not texts:
        raise ValueError(f"No readable text files found in {path}")
    return texts


def resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def _cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _build_optimizer(model: ELMForCausalLM, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )


@torch.no_grad()
def evaluate_model(
    model: ELMForCausalLM,
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    max_batches: int = 10,
) -> dict[str, float]:
    """Compute validation LM loss, perplexity, and expert routing diversity."""
    model.eval()
    total_lm = 0.0
    total_aux = 0.0
    n_batches = 0
    l1_winners: set[int] = set()
    l2_winners: set[int] = set()

    for bx, by in val_loader:
        bx = bx.to(device)
        by = by.to(device)
        out = model(bx, targets=by, return_trace=(n_batches == 0))
        assert out.lm_loss is not None and out.aux_loss is not None
        total_lm += float(out.lm_loss.item())
        total_aux += float(out.aux_loss.item())
        if out.traces is not None:
            for layer_trace in out.traces:
                l1_winners.update(layer_trace["winner_l1"].reshape(-1).tolist())
                l2_winners.update(layer_trace["winner_l2"].reshape(-1).tolist())
        n_batches += 1
        if n_batches >= max_batches:
            break

    model.train()
    avg_lm = total_lm / max(1, n_batches)
    avg_aux = total_aux / max(1, n_batches)
    return {
        "val_lm_loss": avg_lm,
        "val_ppl": math.exp(min(avg_lm, 20.0)),
        "val_aux_loss": avg_aux,
        "active_l1_winners": float(len(l1_winners)),
        "active_l2_winners": float(len(l2_winners)),
    }


def save_checkpoint(
    path: str | Path,
    model: ELMForCausalLM,
    tokenizer: ELMTokenizer,
    step: int,
    metrics: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok_path = out.parent / "tokenizer.json"
    tokenizer.save(tok_path)
    model.config.save_json(out.parent / "config.json")
    torch.save(
        {
            "step": step,
            "config": model.config.to_dict(),
            "model_state_dict": model.state_dict(),
            "tokenizer_path": str(tok_path),
            "metrics": metrics or {},
        },
        out,
    )
    return out


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[ELMForCausalLM, ELMTokenizer | None, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    config = ELMConfig.from_dict(ckpt["config"])
    model = ELMForCausalLM(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    tokenizer: ELMTokenizer | None = None
    tok_path = ckpt.get("tokenizer_path")
    if tok_path and Path(tok_path).exists():
        tokenizer = ELMTokenizer.load(tok_path)
    else:
        sibling_tok = Path(path).parent / "tokenizer.json"
        if sibling_tok.exists():
            tokenizer = ELMTokenizer.load(sibling_tok)
    return model, tokenizer, ckpt


def train_elm(
    texts: list[str],
    model_config: ELMConfig | None = None,
    train_config: TrainConfig | None = None,
    tokenizer: ELMTokenizer | None = None,
    resume_gguf: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train or fine-tune an ELM (ExpertLayerModel) and export it as a GGUF file.

    Returns a dictionary containing the trained `model`, `tokenizer`, `history`,
    `checkpoint_path`, and `gguf_path`.
    """
    tcfg = train_config or TrainConfig()
    torch.manual_seed(tcfg.seed)
    device = resolve_device(tcfg.device)
    out_dir = Path(tcfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Either resume from an existing ExpertLayerModel GGUF or create a fresh model
    if resume_gguf is not None:
        model, gguf_tok, _ = load_gguf(resume_gguf, device=device, dtype=torch.float32)
        if tokenizer is None:
            tokenizer = gguf_tok
        if tokenizer is None:
            raise ValueError("Resumed GGUF has no embedded tokenizer; pass `tokenizer` explicitly.")
        cfg = model.config
    else:
        cfg = model_config or ELMConfig.from_preset("small")
        if tokenizer is None:
            tokenizer = ELMTokenizer.train_from_texts(
                texts,
                vocab_size=cfg.vocab_size,
                min_frequency=2,
            )
        # Keep model config vocab & special token IDs synchronized with tokenizer
        cfg.vocab_size = tokenizer.vocab_size
        cfg.bos_token_id = tokenizer.bos_token_id
        cfg.eos_token_id = tokenizer.eos_token_id
        cfg.pad_token_id = tokenizer.pad_token_id
        cfg.unk_token_id = tokenizer.unk_token_id
        model = ELMForCausalLM(cfg).to(device)

    # Encode corpus into a continuous token stream separated by <eos>
    all_tokens: list[int] = []
    for doc in texts:
        stripped = doc.strip()
        if not stripped:
            continue
        all_tokens.extend(tokenizer.encode(stripped, add_bos=True, add_eos=True))

    if len(all_tokens) < 16:
        raise ValueError("Encoded corpus has fewer than 16 tokens; provide more text.")

    split_idx = max(8, int(len(all_tokens) * (1.0 - tcfg.val_fraction)))
    if len(all_tokens) - split_idx < 8:
        train_tokens = all_tokens
        val_tokens = all_tokens
    else:
        train_tokens = all_tokens[:split_idx]
        val_tokens = all_tokens[split_idx:]

    effective_seq_len = min(tcfg.seq_len, cfg.context_length, len(train_tokens) - 1)
    train_ds = PackedTokenDataset(train_tokens, seq_len=effective_seq_len)
    val_ds = PackedTokenDataset(
        val_tokens,
        seq_len=min(effective_seq_len, len(val_tokens) - 1),
        stride=max(1, min(effective_seq_len, len(val_tokens) - 1)),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=min(tcfg.batch_size, len(train_ds)),
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(tcfg.batch_size, len(val_ds)),
        shuffle=False,
        drop_last=False,
    )

    optimizer = _build_optimizer(model, lr=tcfg.learning_rate, weight_decay=tcfg.weight_decay)
    use_amp = tcfg.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    summary = model.parameter_summary()
    if verbose:
        print(
            f"[ELM] Device: {device} | Total params: {summary['total_params']:,} | "
            f"Active/token: {summary['active_params_per_token']:,}"
        )
        print(
            f"[ELM] Topology: L1 chooses {cfg.l1_top_k}/{cfg.l1_num_experts} -> "
            f"L2 branches to {cfg.l2_active_candidates}/{cfg.l2_total_experts} -> "
            f"Narrowing {cfg.narrowing_schedule}"
        )
        print(
            f"[ELM] Vocab: {tokenizer.vocab_size} | Tokens: {len(all_tokens):,} "
            f"(train={len(train_tokens):,}, val={len(val_tokens):,}) | seq_len={effective_seq_len}"
        )

    model.train()
    train_iter = iter(train_loader)
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()
    tokens_processed = 0

    for step in range(1, tcfg.steps + 1):
        lr = _cosine_lr(step - 1, tcfg.steps, tcfg.learning_rate, tcfg.min_lr, tcfg.warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_lm = 0.0
        accum_aux = 0.0

        for _ in range(tcfg.grad_accum_steps):
            try:
                bx, by = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                bx, by = next(train_iter)

            bx = bx.to(device)
            by = by.to(device)
            tokens_processed += int(bx.numel())

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(bx, targets=by)
                assert out.loss is not None and out.lm_loss is not None and out.aux_loss is not None
                scaled_loss = out.loss / tcfg.grad_accum_steps

            scaler.scale(scaled_loss).backward()
            accum_loss += float(out.loss.item()) / tcfg.grad_accum_steps
            accum_lm += float(out.lm_loss.item()) / tcfg.grad_accum_steps
            accum_aux += float(out.aux_loss.item()) / tcfg.grad_accum_steps

        if tcfg.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)

        scaler.step(optimizer)
        scaler.update()

        entry: dict[str, float] = {
            "step": float(step),
            "lr": lr,
            "loss": accum_loss,
            "lm_loss": accum_lm,
            "aux_loss": accum_aux,
        }

        should_eval = step % tcfg.eval_interval == 0 or step == tcfg.steps
        if should_eval:
            val_metrics = evaluate_model(model, val_loader, device, max_batches=tcfg.eval_batches)
            entry.update(val_metrics)

        history.append(entry)

        if verbose and (step % tcfg.log_interval == 0 or step == 1 or should_eval):
            elapsed = max(1e-6, time.perf_counter() - t0)
            tok_s = tokens_processed / elapsed
            msg = (
                f"step {step:4d}/{tcfg.steps} | lr {lr:.2e} | "
                f"loss {accum_loss:.4f} (lm {accum_lm:.4f}, aux {accum_aux:.3f}) | "
                f"{tok_s:,.0f} tok/s"
            )
            if should_eval:
                msg += (
                    f" | val_lm {entry['val_lm_loss']:.4f} (ppl {entry['val_ppl']:.2f}) | "
                    f"winners L1={int(entry['active_l1_winners'])}/{cfg.l1_num_experts}, "
                    f"L2={int(entry['active_l2_winners'])}/{cfg.l2_total_experts}"
                )
            print(msg)

    ckpt_path = save_checkpoint(
        out_dir / "checkpoint.pt",
        model,
        tokenizer,
        step=tcfg.steps,
        metrics=history[-1] if history else {},
    )
    gguf_path = save_gguf(
        model,
        out_dir / f"elm_{tcfg.export_gguf_quant}.gguf",
        tokenizer=tokenizer,
        quant=tcfg.export_gguf_quant,
        model_name=tcfg.model_name,
    )
    if verbose:
        size_mb = gguf_path.stat().st_size / (1024 * 1024)
        print(f"[ELM] Saved checkpoint -> {ckpt_path}")
        print(f"[ELM] Exported GGUF    -> {gguf_path} ({size_mb:.2f} MB, arch=ExpertLayerModel)")

    return {
        "model": model,
        "tokenizer": tokenizer,
        "history": history,
        "checkpoint_path": ckpt_path,
        "gguf_path": gguf_path,
    }
