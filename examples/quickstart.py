"""Quickstart example: train an ELM model, export to GGUF, reload, and trace 4->16->1 routing."""

from pathlib import Path
import torch

from elm import ELMConfig, inspect_gguf, load_gguf, save_gguf
from elm.trainer import TrainConfig, load_corpus_texts, train_elm


def main() -> None:
    corpus_path = Path(__file__).parent / "sample_corpus.txt"
    texts = load_corpus_texts(corpus_path)

    # 1. Configure ELM (Layer 1 chooses 4 -> Layer 2 chooses 4x4=16 -> narrows 16->8->4->2->1)
    cfg = ELMConfig.from_preset("nano", context_length=256)
    result = train_elm(
        texts=texts,
        model_config=cfg,
        train_config=TrainConfig(
            steps=120,
            batch_size=8,
            seq_len=96,
            learning_rate=2e-3,
            warmup_steps=15,
            eval_interval=40,
            log_interval=20,
            output_dir="runs/quickstart",
            export_gguf_quant="f16",
            model_name="ELM-Nano-Quickstart",
        ),
    )

    # 2. Also export a compact Q8_0 GGUF file
    q8_path = save_gguf(
        result["model"],
        "runs/quickstart/elm_q8_0.gguf",
        tokenizer=result["tokenizer"],
        quant="q8_0",
        model_name="ELM-Nano-Quickstart-Q8_0",
    )
    print(f"\nGGUF Q8_0 exported: {q8_path} ({q8_path.stat().st_size / (1024*1024):.2f} MB)")

    # 3. Inspect GGUF metadata
    info = inspect_gguf(q8_path)
    print(f"GGUF architecture: {info['architecture']} | tensors: {info['tensor_count']}")

    # 4. Reload directly from GGUF and generate with expert narrowing trace
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, _ = load_gguf(q8_path, device=device)
    assert tok is not None

    prompt = "ELM routes every token through"
    ids = torch.tensor([tok.encode(prompt, add_bos=True)], dtype=torch.long, device=device)
    out_ids, traces = model.generate(ids, max_new_tokens=40, temperature=0.7, return_traces=True)
    print("\nGenerated:", tok.decode(out_ids[0].tolist()))

    # Show the 4 -> 16 -> 8 -> 4 -> 2 -> 1 narrowing trace for the first generated token
    tr0 = traces[0][0]
    print("\nFirst generated token routing trace (Block 0):")
    print("  Layer 1 chosen (4) :", tr0["l1_experts"][0, -1].tolist())
    print("  Layer 2 chosen (16):", tr0["l2_experts"][0, -1].tolist())
    for r in tr0["narrowing_rounds"]:
        print(f"  Narrow {r['from_k']:2d} -> {r['to_k']:2d}    :", r["surviving_l2"][0, -1].tolist())
    print(
        f"  Final Winner       : L1#{int(tr0['winner_l1'][0, -1])} -> "
        f"L2#{int(tr0['winner_l2'][0, -1])} "
        f"(confidence={float(tr0['winner_confidence'][0, -1]):.2%})"
    )


if __name__ == "__main__":
    main()
