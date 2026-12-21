"""Native GGUF export, loading, quantization, and inspection for ExpertLayerModel (ELM).

All GGUF files written by this module use:
    general.architecture = "ExpertLayerModel"

and embed the full ELM configuration, quantized or float tensors, and ByteLevel BPE
tokenizer metadata inside a single self-contained `.gguf` file.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import torch

from elm.config import ELMConfig
from elm.model import ELMForCausalLM
from elm.tokenizer import ELMTokenizer

GGUF_ARCH_NAME = "ExpertLayerModel"

QUANT_MAP: dict[str, tuple[gguf.GGMLQuantizationType, gguf.LlamaFileType]] = {
    "f32": (gguf.GGMLQuantizationType.F32, gguf.LlamaFileType.ALL_F32),
    "f16": (gguf.GGMLQuantizationType.F16, gguf.LlamaFileType.MOSTLY_F16),
    "q8_0": (gguf.GGMLQuantizationType.Q8_0, gguf.LlamaFileType.MOSTLY_Q8_0),
    "q4_0": (gguf.GGMLQuantizationType.Q4_0, gguf.LlamaFileType.MOSTLY_Q4_0),
}


def pytorch_to_gguf_tensor_name(pt_name: str) -> str:
    """Map an ELMForCausalLM PyTorch state_dict key to its canonical GGUF tensor name."""
    if pt_name in ("token_embd.weight", "output_norm.weight", "output.weight"):
        return pt_name

    if pt_name.startswith("blocks."):
        parts = pt_name.split(".")
        blk_idx = parts[1]
        rest = ".".join(parts[2:])
        mapping = {
            "attn_norm.weight": f"blk.{blk_idx}.attn_norm.weight",
            "attn.q_proj.weight": f"blk.{blk_idx}.attn_q.weight",
            "attn.k_proj.weight": f"blk.{blk_idx}.attn_k.weight",
            "attn.v_proj.weight": f"blk.{blk_idx}.attn_v.weight",
            "attn.o_proj.weight": f"blk.{blk_idx}.attn_output.weight",
            "ffn_norm.weight": f"blk.{blk_idx}.ffn_norm.weight",
            "elm.l1_router.weight": f"blk.{blk_idx}.elm_l1_router.weight",
            "elm.l1_gate_exps": f"blk.{blk_idx}.elm_l1_gate_exps.weight",
            "elm.l1_up_exps": f"blk.{blk_idx}.elm_l1_up_exps.weight",
            "elm.l1_down_exps": f"blk.{blk_idx}.elm_l1_down_exps.weight",
            "elm.l2_routers": f"blk.{blk_idx}.elm_l2_routers.weight",
            "elm.l2_gate_exps": f"blk.{blk_idx}.elm_l2_gate_exps.weight",
            "elm.l2_up_exps": f"blk.{blk_idx}.elm_l2_up_exps.weight",
            "elm.l2_down_exps": f"blk.{blk_idx}.elm_l2_down_exps.weight",
        }
        if rest in mapping:
            return mapping[rest]
        if rest.startswith("elm.narrow_stages."):
            # elm.narrow_stages.{s}.{ctx_proj|cand_proj|score}.weight
            sub = rest.split(".")
            stage_idx = sub[2]
            proj = sub[3]
            return f"blk.{blk_idx}.elm_narrow.{stage_idx}.{proj}.weight"

    raise KeyError(f"Unrecognized ELM PyTorch parameter name: {pt_name}")


def gguf_to_pytorch_tensor_name(gguf_name: str) -> str:
    """Map a canonical ExpertLayerModel GGUF tensor name back to PyTorch state_dict key."""
    if gguf_name in ("token_embd.weight", "output_norm.weight", "output.weight"):
        return gguf_name

    if gguf_name.startswith("blk."):
        parts = gguf_name.split(".")
        blk_idx = parts[1]
        rest = ".".join(parts[2:])
        mapping = {
            "attn_norm.weight": f"blocks.{blk_idx}.attn_norm.weight",
            "attn_q.weight": f"blocks.{blk_idx}.attn.q_proj.weight",
            "attn_k.weight": f"blocks.{blk_idx}.attn.k_proj.weight",
            "attn_v.weight": f"blocks.{blk_idx}.attn.v_proj.weight",
            "attn_output.weight": f"blocks.{blk_idx}.attn.o_proj.weight",
            "ffn_norm.weight": f"blocks.{blk_idx}.ffn_norm.weight",
            "elm_l1_router.weight": f"blocks.{blk_idx}.elm.l1_router.weight",
            "elm_l1_gate_exps.weight": f"blocks.{blk_idx}.elm.l1_gate_exps",
            "elm_l1_up_exps.weight": f"blocks.{blk_idx}.elm.l1_up_exps",
            "elm_l1_down_exps.weight": f"blocks.{blk_idx}.elm.l1_down_exps",
            "elm_l2_routers.weight": f"blocks.{blk_idx}.elm.l2_routers",
            "elm_l2_gate_exps.weight": f"blocks.{blk_idx}.elm.l2_gate_exps",
            "elm_l2_up_exps.weight": f"blocks.{blk_idx}.elm.l2_up_exps",
            "elm_l2_down_exps.weight": f"blocks.{blk_idx}.elm.l2_down_exps",
        }
        if rest in mapping:
            return mapping[rest]
        if rest.startswith("elm_narrow."):
            sub = rest.split(".")
            stage_idx = sub[1]
            proj = sub[2]
            return f"blocks.{blk_idx}.elm.narrow_stages.{stage_idx}.{proj}.weight"

    raise KeyError(f"Unrecognized ExpertLayerModel GGUF tensor name: {gguf_name}")


def _should_keep_f32(gguf_name: str, arr: np.ndarray) -> bool:
    """Keep 1D norms, routers, and narrowing tournament judges in F32 for routing fidelity."""
    if arr.ndim == 1:
        return True
    if "norm" in gguf_name:
        return True
    if "elm_l1_router" in gguf_name or "elm_l2_routers" in gguf_name:
        return True
    if ".elm_narrow." in gguf_name:
        return True
    return False


def _prepare_tensor_for_gguf(
    gguf_name: str,
    tensor: torch.Tensor,
    target_qtype: gguf.GGMLQuantizationType,
) -> tuple[np.ndarray, gguf.GGMLQuantizationType]:
    arr = tensor.detach().cpu().to(torch.float32).numpy()

    if target_qtype == gguf.GGMLQuantizationType.F32 or _should_keep_f32(gguf_name, arr):
        return arr.astype(np.float32, copy=False), gguf.GGMLQuantizationType.F32

    if target_qtype == gguf.GGMLQuantizationType.F16:
        return arr.astype(np.float16), gguf.GGMLQuantizationType.F16

    # Match llama.cpp best practice: keep embeddings/lm_head at Q8_0 when quantizing to Q4_0
    effective_qtype = target_qtype
    if (
        target_qtype == gguf.GGMLQuantizationType.Q4_0
        and gguf_name in ("token_embd.weight", "output.weight")
    ):
        effective_qtype = gguf.GGMLQuantizationType.Q8_0

    # Block quantization (Q8_0, Q4_0) requires the innermost dimension to be a multiple of block size
    block_size, _ = gguf.GGML_QUANT_SIZES[effective_qtype]
    if arr.shape[-1] % block_size != 0:
        return arr.astype(np.float16), gguf.GGMLQuantizationType.F16

    quantized = gguf.quants.quantize(arr, effective_qtype)
    return quantized, effective_qtype


def save_gguf(
    model: ELMForCausalLM,
    output_path: str | Path,
    tokenizer: ELMTokenizer | None = None,
    quant: str = "f16",
    model_name: str = "ELM-ExpertLayerModel",
    description: str | None = None,
) -> Path:
    """Export an ELMForCausalLM model (and optional tokenizer) to a `.gguf` file.

    Args:
        model: Trained or initialized ELMForCausalLM instance.
        output_path: Destination `.gguf` path.
        tokenizer: Optional ELMTokenizer to embed inside the GGUF file.
        quant: Quantization type ('f32', 'f16', 'q8_0', 'q4_0').
        model_name: Human-readable model name stored in `general.name`.
        description: Optional model description stored in `general.description`.
    """
    qkey = quant.lower().strip()
    if qkey not in QUANT_MAP:
        raise ValueError(f"Unsupported quant '{quant}'. Choose from: {list(QUANT_MAP.keys())}")
    target_qtype, file_type = QUANT_MAP[qkey]

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = model.config

    writer = gguf.GGUFWriter(str(out), arch=GGUF_ARCH_NAME)
    writer.add_name(model_name)
    writer.add_description(
        description
        or (
            f"ELM (ExpertLayerModel): L1 chooses {cfg.l1_top_k}/{cfg.l1_num_experts}, "
            f"L2 branches to {cfg.l2_active_candidates}/{cfg.l2_total_experts}, "
            f"narrowing schedule {cfg.narrowing_schedule}"
        )
    )
    writer.add_file_type(file_type)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    # Architecture-scoped hyperparameters under `ExpertLayerModel.*`
    p = GGUF_ARCH_NAME
    writer.add_uint32(f"{p}.vocab_size", cfg.vocab_size)
    writer.add_uint32(f"{p}.context_length", cfg.context_length)
    writer.add_uint32(f"{p}.embedding_length", cfg.d_model)
    writer.add_uint32(f"{p}.block_count", cfg.n_layers)
    writer.add_uint32(f"{p}.attention.head_count", cfg.n_heads)
    writer.add_uint32(f"{p}.attention.head_count_kv", cfg.n_kv_heads)
    writer.add_float32(f"{p}.attention.layer_norm_rms_epsilon", cfg.rms_norm_eps)
    writer.add_float32(f"{p}.rope.freq_base", cfg.rope_theta)
    writer.add_bool(f"{p}.tie_word_embeddings", cfg.tie_word_embeddings)

    # ELM-specific hierarchical expert funnel parameters
    writer.add_uint32(f"{p}.expert_layer1_count", cfg.l1_num_experts)
    writer.add_uint32(f"{p}.expert_layer1_used_count", cfg.l1_top_k)
    writer.add_uint32(f"{p}.expert_layer1_ffn_length", cfg.l1_ffn_dim)
    writer.add_uint32(f"{p}.expert_layer2_per_l1_count", cfg.l2_experts_per_l1)
    writer.add_uint32(f"{p}.expert_layer2_used_per_l1_count", cfg.l2_top_k_per_l1)
    writer.add_uint32(f"{p}.expert_layer2_ffn_length", cfg.l2_ffn_dim)
    writer.add_array(f"{p}.narrowing_schedule", [int(v) for v in cfg.narrowing_schedule])
    writer.add_uint32(f"{p}.narrowing_judge_dim", cfg.narrowing_judge_dim)
    writer.add_float32(f"{p}.narrowing_temperature", cfg.narrowing_temperature)

    # Embedded tokenizer metadata
    if tokenizer is not None:
        tok_meta = tokenizer.to_gguf_metadata()
        writer.add_tokenizer_model(str(tok_meta["model"]))
        writer.add_tokenizer_pre(str(tok_meta["pre"]))
        writer.add_token_list(tok_meta["tokens"])  # type: ignore[arg-type]
        writer.add_token_types(tok_meta["token_types"])  # type: ignore[arg-type]
        if tok_meta["merges"]:
            writer.add_token_merges(tok_meta["merges"])  # type: ignore[arg-type]
        writer.add_bos_token_id(int(tok_meta["bos_token_id"]))  # type: ignore[arg-type]
        writer.add_eos_token_id(int(tok_meta["eos_token_id"]))  # type: ignore[arg-type]
        writer.add_unk_token_id(int(tok_meta["unk_token_id"]))  # type: ignore[arg-type]
        writer.add_pad_token_id(int(tok_meta["pad_token_id"]))  # type: ignore[arg-type]
    else:
        writer.add_bos_token_id(cfg.bos_token_id)
        writer.add_eos_token_id(cfg.eos_token_id)
        writer.add_unk_token_id(cfg.unk_token_id)
        writer.add_pad_token_id(cfg.pad_token_id)

    # Tensors
    state = model.state_dict()
    for pt_name, param in state.items():
        gguf_name = pytorch_to_gguf_tensor_name(pt_name)
        data, raw_dtype = _prepare_tensor_for_gguf(gguf_name, param, target_qtype)
        writer.add_tensor(gguf_name, data, raw_dtype=raw_dtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return out


def _get_field_value(reader: gguf.GGUFReader, key: str, default: Any = None) -> Any:
    field = reader.get_field(key)
    if field is None:
        return default
    return field.contents()


def _close_reader(reader: gguf.GGUFReader) -> None:
    """Release GGUFReader mmap handles cleanly (important on Windows)."""
    if hasattr(reader, "data") and hasattr(reader.data, "_mmap") and reader.data._mmap is not None:
        try:
            reader.data._mmap.close()
        except Exception:
            pass
    del reader
    gc.collect()


def load_gguf(
    path: str | Path,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[ELMForCausalLM, ELMTokenizer | None, dict[str, Any]]:
    """Load an `ExpertLayerModel` `.gguf` file into a runnable PyTorch model & tokenizer."""
    reader = gguf.GGUFReader(str(path))
    try:
        arch = _get_field_value(reader, "general.architecture")
        if arch != GGUF_ARCH_NAME:
            raise ValueError(
                f"Expected GGUF architecture '{GGUF_ARCH_NAME}', but file has '{arch}'."
            )

        p = GGUF_ARCH_NAME
        schedule_raw = _get_field_value(reader, f"{p}.narrowing_schedule")
        schedule = [int(x) for x in schedule_raw]

        bos_id = int(_get_field_value(reader, "tokenizer.ggml.bos_token_id", 1))
        eos_id = int(_get_field_value(reader, "tokenizer.ggml.eos_token_id", 2))
        unk_id = int(_get_field_value(reader, "tokenizer.ggml.unknown_token_id", 3))
        pad_id = int(_get_field_value(reader, "tokenizer.ggml.padding_token_id", 0))

        config = ELMConfig(
            vocab_size=int(_get_field_value(reader, f"{p}.vocab_size")),
            context_length=int(_get_field_value(reader, f"{p}.context_length")),
            d_model=int(_get_field_value(reader, f"{p}.embedding_length")),
            n_layers=int(_get_field_value(reader, f"{p}.block_count")),
            n_heads=int(_get_field_value(reader, f"{p}.attention.head_count")),
            n_kv_heads=int(_get_field_value(reader, f"{p}.attention.head_count_kv")),
            rms_norm_eps=float(_get_field_value(reader, f"{p}.attention.layer_norm_rms_epsilon", 1e-6)),
            rope_theta=float(_get_field_value(reader, f"{p}.rope.freq_base", 10000.0)),
            tie_word_embeddings=bool(_get_field_value(reader, f"{p}.tie_word_embeddings", True)),
            l1_num_experts=int(_get_field_value(reader, f"{p}.expert_layer1_count")),
            l1_top_k=int(_get_field_value(reader, f"{p}.expert_layer1_used_count")),
            l1_ffn_dim=int(_get_field_value(reader, f"{p}.expert_layer1_ffn_length")),
            l2_experts_per_l1=int(_get_field_value(reader, f"{p}.expert_layer2_per_l1_count")),
            l2_top_k_per_l1=int(_get_field_value(reader, f"{p}.expert_layer2_used_per_l1_count")),
            l2_ffn_dim=int(_get_field_value(reader, f"{p}.expert_layer2_ffn_length")),
            narrowing_schedule=schedule,
            narrowing_judge_dim=int(_get_field_value(reader, f"{p}.narrowing_judge_dim")),
            narrowing_temperature=float(_get_field_value(reader, f"{p}.narrowing_temperature", 1.0)),
            bos_token_id=bos_id,
            eos_token_id=eos_id,
            unk_token_id=unk_id,
            pad_token_id=pad_id,
        )

        # Reconstruct embedded tokenizer if present
        tokenizer: ELMTokenizer | None = None
        tokens = _get_field_value(reader, "tokenizer.ggml.tokens")
        if tokens is not None:
            merges = _get_field_value(reader, "tokenizer.ggml.merges", []) or []
            tokenizer = ELMTokenizer.from_gguf_metadata(
                tokens=list(tokens),
                merges=list(merges),
                bos_token_id=bos_id,
                eos_token_id=eos_id,
                unk_token_id=unk_id,
                pad_token_id=pad_id,
            )

        # Load & dequantize tensors into state_dict
        state_dict: dict[str, torch.Tensor] = {}
        tensor_types: dict[str, str] = {}
        for t in reader.tensors:
            pt_name = gguf_to_pytorch_tensor_name(t.name)
            tensor_types[t.name] = t.tensor_type.name
            if t.tensor_type == gguf.GGMLQuantizationType.F32:
                arr = np.array(t.data, dtype=np.float32, copy=True)
            elif t.tensor_type == gguf.GGMLQuantizationType.F16:
                arr = np.array(t.data, dtype=np.float16, copy=True).astype(np.float32)
            else:
                arr = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32, copy=False)
            state_dict[pt_name] = torch.from_numpy(np.ascontiguousarray(arr)).to(dtype=dtype)

        meta = {
            "architecture": arch,
            "name": _get_field_value(reader, "general.name", ""),
            "description": _get_field_value(reader, "general.description", ""),
            "file_type": _get_field_value(reader, "general.file_type"),
            "tensor_types": tensor_types,
        }
    finally:
        _close_reader(reader)

    model = ELMForCausalLM(config)
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"GGUF state_dict mismatch: missing={missing}, unexpected={unexpected}")
    model.to(device=device, dtype=dtype)
    model.eval()
    return model, tokenizer, meta


def inspect_gguf(path: str | Path) -> dict[str, Any]:
    """Inspect metadata and tensors of an ExpertLayerModel GGUF file without loading weights."""
    file_path = Path(path)
    reader = gguf.GGUFReader(str(file_path))
    try:
        arch = _get_field_value(reader, "general.architecture")
        kv_summary: dict[str, Any] = {}
        for key, field in reader.fields.items():
            # Skip huge token/merge arrays in summary printout
            if key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"):
                val = field.contents()
                kv_summary[key] = f"<{len(val)} items>"
            else:
                kv_summary[key] = field.contents()

        tensors_info = []
        total_bytes = 0
        type_counts: dict[str, int] = {}
        for t in reader.tensors:
            nbytes = int(t.n_bytes)
            total_bytes += nbytes
            tname = t.tensor_type.name
            type_counts[tname] = type_counts.get(tname, 0) + 1
            tensors_info.append(
                {
                    "name": t.name,
                    "ggml_shape": [int(x) for x in t.shape],
                    "type": tname,
                    "n_bytes": nbytes,
                }
            )

        return {
            "path": str(file_path),
            "file_size_bytes": file_path.stat().st_size,
            "architecture": arch,
            "kv": kv_summary,
            "tensor_count": len(tensors_info),
            "tensor_bytes": total_bytes,
            "tensor_type_counts": type_counts,
            "tensors": tensors_info,
        }
    finally:
        _close_reader(reader)
