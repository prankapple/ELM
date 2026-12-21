"""Command-line interface for training, exporting, inspecting, and running ELM GGUF models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from elm.config import ELMConfig
from elm.gguf_io import inspect_gguf, load_gguf, save_gguf
from elm.trainer import TrainConfig, load_checkpoint, load_corpus_texts, resolve_device, train_elm


def _format_trace(
    token_text: str,
    step_traces: list[dict],
    layer_idx: int = 0,
) -> str:
    tr = step_traces[layer_idx]
    # Take the last token position in this step
    l1 = tr["l1_experts"][0, -1].tolist()
    l2 = tr["l2_experts"][0, -1].tolist()
    rounds = []
    for r in tr["narrowing_rounds"]:
        surv = r["surviving_l2"][0, -1].tolist()
        rounds.append(f"{r['from_k']}->{r['to_k']}:{surv}")
    w_l1 = int(tr["winner_l1"][0, -1].item())
    w_l2 = int(tr["winner_l2"][0, -1].item())
    conf = float(tr["winner_confidence"][0, -1].item())
    return (
        f"  token={token_text!r:14s} | L1(4)={l1} -> L2(16)={l2}\n"
        f"    funnel: {' | '.join(rounds)}\n"
        f"    winner: L1#{w_l1} -> L2#{w_l2} (finalist_conf={conf:.2%})"
    )


def cmd_train(args: argparse.Namespace) -> int:
    texts = load_corpus_texts(args.data)

    overrides = {}
    if args.vocab_size is not None:
        overrides["vocab_size"] = args.vocab_size
    if args.context_length is not None:
        overrides["context_length"] = args.context_length
    if args.d_model is not None:
        overrides["d_model"] = args.d_model
    if args.n_layers is not None:
        overrides["n_layers"] = args.n_layers
    if args.narrowing_schedule is not None:
        overrides["narrowing_schedule"] = [int(x) for x in args.narrowing_schedule.split(",")]

    model_cfg = None if args.resume_gguf else ELMConfig.from_preset(args.preset, **overrides)
    train_cfg = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        seq_len=args.seq_len,
        learning_rate=args.lr,
        min_lr=args.lr * 0.1,
        warmup_steps=min(args.warmup, max(1, args.steps // 5)),
        eval_interval=args.eval_interval,
        log_interval=args.log_interval,
        device=args.device,
        use_amp=args.amp,
        seed=args.seed,
        output_dir=args.out,
        export_gguf_quant=args.quant,
        model_name=args.name,
    )

    train_elm(
        texts=texts,
        model_config=model_cfg,
        train_config=train_cfg,
        resume_gguf=args.resume_gguf,
        verbose=True,
    )
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    model, tokenizer, _ = load_checkpoint(args.checkpoint, device="cpu")
    out_path = save_gguf(
        model,
        args.output,
        tokenizer=tokenizer,
        quant=args.quant,
        model_name=args.name,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported ExpertLayerModel GGUF -> {out_path} ({size_mb:.2f} MB, quant={args.quant})")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    info = inspect_gguf(args.model)
    size_mb = info["file_size_bytes"] / (1024 * 1024)
    print(f"File         : {info['path']} ({size_mb:.2f} MB)")
    print(f"Architecture : {info['architecture']}")
    print(f"Tensors      : {info['tensor_count']} ({info['tensor_type_counts']})")
    print("\nMetadata:")
    for k, v in info["kv"].items():
        print(f"  {k}: {v}")
    if args.show_tensors:
        print("\nTensors:")
        for t in info["tensors"]:
            print(f"  {t['name']:44s} shape={str(t['ggml_shape']):18s} type={t['type']:6s} bytes={t['n_bytes']}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    model, tokenizer, meta = load_gguf(args.model, device=device)
    if tokenizer is None:
        print("Error: This GGUF file does not contain an embedded tokenizer.", file=sys.stderr)
        return 1

    prompt_ids = tokenizer.encode(args.prompt, add_bos=True, add_eos=False)
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    out_ids, traces = model.generate(
        input_tensor,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        return_traces=args.trace,
    )

    generated_ids = out_ids[0].tolist()
    full_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print(f"[{meta['architecture']} | {meta['name']}]")
    print(full_text)

    if args.trace and traces:
        new_ids = generated_ids[len(prompt_ids) :]
        print(f"\n--- ELM Expert Narrowing Trace (Block {args.trace_layer}) ---")
        for tok_id, step_trace in zip(new_ids[: args.trace_tokens], traces[: args.trace_tokens]):
            tok_str = tokenizer.decode([tok_id], skip_special_tokens=False)
            print(_format_trace(tok_str, step_trace, layer_idx=args.trace_layer))
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    model, tokenizer, meta = load_gguf(args.model, device=device)
    if tokenizer is None:
        print("Error: This GGUF file does not contain an embedded tokenizer.", file=sys.stderr)
        return 1

    print(f"Loaded {meta['name']} (arch={meta['architecture']}) on {device}. Type 'exit' to quit.")
    while True:
        try:
            prompt = input("\nPrompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt or prompt.lower() in ("exit", "quit"):
            break

        prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out_ids, _ = model.generate(
            input_tensor,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        print(tokenizer.decode(out_ids[0].tolist(), skip_special_tokens=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="elm",
        description="ELM (ExpertLayerModel) — Train, export, inspect, and run GGUF models.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser("train", help="Train a new ELM model (or fine-tune an ELM GGUF)")
    p_train.add_argument("--data", required=True, help="Path to a text file or folder of text files")
    p_train.add_argument("--preset", default="small", choices=["nano", "small", "medium", "large"])
    p_train.add_argument("--resume-gguf", default=None, help="Optional ExpertLayerModel .gguf to fine-tune")
    p_train.add_argument("--out", default="runs/elm", help="Output directory for checkpoint and GGUF")
    p_train.add_argument("--name", default="ELM-ExpertLayerModel", help="Model name stored in GGUF")
    p_train.add_argument("--quant", default="f16", choices=["f32", "f16", "q8_0", "q4_0"])
    p_train.add_argument("--steps", type=int, default=300)
    p_train.add_argument("--batch-size", type=int, default=8)
    p_train.add_argument("--grad-accum", type=int, default=1)
    p_train.add_argument("--seq-len", type=int, default=128)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--warmup", type=int, default=30)
    p_train.add_argument("--eval-interval", type=int, default=50)
    p_train.add_argument("--log-interval", type=int, default=20)
    p_train.add_argument("--vocab-size", type=int, default=None)
    p_train.add_argument("--context-length", type=int, default=None)
    p_train.add_argument("--d-model", type=int, default=None)
    p_train.add_argument("--n-layers", type=int, default=None)
    p_train.add_argument("--narrowing-schedule", default=None, help="Comma-separated schedule, e.g. 16,8,4,2,1")
    p_train.add_argument("--device", default="auto")
    p_train.add_argument("--amp", action="store_true", help="Enable FP16 mixed precision on CUDA")
    p_train.add_argument("--seed", type=int, default=42)
    p_train.set_defaults(func=cmd_train)

    # export
    p_exp = sub.add_parser("export", help="Export a PyTorch ELM checkpoint to .gguf")
    p_exp.add_argument("--checkpoint", required=True, help="Path to checkpoint.pt")
    p_exp.add_argument("--output", required=True, help="Destination .gguf file")
    p_exp.add_argument("--quant", default="q8_0", choices=["f32", "f16", "q8_0", "q4_0"])
    p_exp.add_argument("--name", default="ELM-ExpertLayerModel")
    p_exp.set_defaults(func=cmd_export)

    # inspect
    p_ins = sub.add_parser("inspect", help="Inspect an ExpertLayerModel .gguf file")
    p_ins.add_argument("--model", required=True, help="Path to .gguf file")
    p_ins.add_argument("--show-tensors", action="store_true", help="List all tensors and shapes")
    p_ins.set_defaults(func=cmd_inspect)

    # generate
    p_gen = sub.add_parser("generate", help="Generate text directly from an ExpertLayerModel .gguf")
    p_gen.add_argument("--model", required=True, help="Path to .gguf file")
    p_gen.add_argument("--prompt", required=True, help="Input prompt text")
    p_gen.add_argument("--max-tokens", type=int, default=64)
    p_gen.add_argument("--temperature", type=float, default=0.8)
    p_gen.add_argument("--top-k", type=int, default=40)
    p_gen.add_argument("--top-p", type=float, default=0.9)
    p_gen.add_argument("--device", default="auto")
    p_gen.add_argument("--trace", action="store_true", help="Print L1(4)->L2(16)->narrowing->winner trace")
    p_gen.add_argument("--trace-layer", type=int, default=0, help="Block index to trace")
    p_gen.add_argument("--trace-tokens", type=int, default=8, help="Max generated tokens to print trace for")
    p_gen.set_defaults(func=cmd_generate)

    # chat
    p_chat = sub.add_parser("chat", help="Interactive prompt loop from an ExpertLayerModel .gguf")
    p_chat.add_argument("--model", required=True, help="Path to .gguf file")
    p_chat.add_argument("--max-tokens", type=int, default=80)
    p_chat.add_argument("--temperature", type=float, default=0.8)
    p_chat.add_argument("--top-k", type=int, default=40)
    p_chat.add_argument("--top-p", type=float, default=0.9)
    p_chat.add_argument("--device", default="auto")
    p_chat.set_defaults(func=cmd_chat)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
