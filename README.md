# ELM — ExpertLayerModel

**ELM (ExpertLayerModel)** is a complete, trainable Transformer Language Model architecture with a **3-Stage Hierarchical Narrowing Expert Funnel** and native self-contained **`.gguf`** support under `general.architecture = "ExpertLayerModel"`.

## How ELM Works

In every Transformer block (RMSNorm + RoPE + Grouped-Query Attention with KV cache), the feed-forward layer is replaced by `ELMHierarchicalMoE`:

```text
Input token x
   │
   ▼
[Stage 1: Layer 1 Router] ──► chooses 4 Layer-1 SwiGLU experts
   │
   ├── L1 Expert a ──► sub-router chooses 4 Layer-2 child experts
   ├── L1 Expert b ──► sub-router chooses 4 Layer-2 child experts
   ├── L1 Expert c ──► sub-router chooses 4 Layer-2 child experts
   └── L1 Expert d ──► sub-router chooses 4 Layer-2 child experts
                                     │
                                     ▼
                           16 Layer-2 Candidates
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼                                       │
   [Stage 3: Progressive Narrowing Tournament Judges]    │
        16  ──►  8  ──►  4  ──►  2  ──►  1 Best Expert ──┘
                                     │
                                     ▼
                       Single Winning Expert Output
```

### Why ELM Is Easy to Train
- **End-to-end differentiable**: The final narrowing stage (`2 -> 1`) uses a straight-through finalist softmax gate `1 + p* - detach(p*)`, so forward inference emits the exact winning expert while gradients flow smoothly through every narrowing judge, every Layer-2 sub-router, the Layer-1 router, and the winning Layer-1 & Layer-2 SwiGLU experts.
- **No expert collapse**: Dual Switch-Transformer load-balancing losses (on both Layer 1 and Layer 2) plus router/judge z-loss keep routing balanced and numerically stable.
- **Quantization-ready**: Every projection and expert dimension is aligned to multiples of 32 for native GGUF `Q8_0` and `Q4_0` block quantization.
- **Self-contained GGUF files**: Every `.gguf` file embeds architecture hyperparameters under `ExpertLayerModel.*`, quantized weights, and the complete Byte-Level BPE tokenizer.

---

## Quick Start

### 1. Install (optional editable install)
```powershell
git clone https://github.com/klyce/ELM.git
cd ELM
pip install -e . --no-build-isolation --no-deps
```
Or run directly from the repo root using `python -m elm ...`.

### 2. Train an ELM Model (and automatically export `.gguf`)
```powershell
python -m elm train --data examples/sample_corpus.txt --preset nano --steps 150 --out runs/demo_elm --quant f16
```
Presets available:
- `nano` (~2.6M params — ultra-fast CPU / small GPU experiments)
- `small` (~17M params — fits comfortably on a 2GB–4GB GPU)
- `medium` (~110M params — 8GB+ GPU)
- `large` (~500M+ params — 24GB+ GPU)

You can also **fine-tune directly from an existing `.gguf` file**:
```powershell
python -m elm train --data my_new_data.txt --resume-gguf runs/demo_elm/elm_f16.gguf --steps 100 --out runs/finetuned --quant q8_0
```

### 3. Export to Different GGUF Quantizations (`f32`, `f16`, `q8_0`, `q4_0`)
```powershell
python -m elm export --checkpoint runs/demo_elm/checkpoint.pt --output runs/demo_elm/elm_q8_0.gguf --quant q8_0
python -m elm export --checkpoint runs/demo_elm/checkpoint.pt --output runs/demo_elm/elm_q4_0.gguf --quant q4_0
```

### 4. Inspect Any `ExpertLayerModel` `.gguf` File
```powershell
python -m elm inspect --model runs/demo_elm/elm_q8_0.gguf --show-tensors
```

### 5. Generate Text Directly from `.gguf` (with 4 -> 16 -> 1 Routing Trace)
```powershell
python -m elm generate --model runs/demo_elm/elm_q8_0.gguf --prompt "ELM (ExpertLayerModel) is" --max-tokens 48 --trace
```

### 6. Interactive Chat from `.gguf`
```powershell
python -m elm chat --model runs/demo_elm/elm_q8_0.gguf
```

---

## Python API Example

```python
import torch
from elm import ELMConfig, load_gguf, save_gguf
from elm.trainer import TrainConfig, train_elm

# Train from any list of strings
result = train_elm(
    texts=["Your training documents here..."],
    model_config=ELMConfig.from_preset("small"),
    train_config=TrainConfig(steps=200, output_dir="runs/my_elm", export_gguf_quant="q8_0"),
)

# Load & run directly from the exported GGUF file
model, tokenizer, meta = load_gguf(result["gguf_path"], device="cuda")
ids = torch.tensor([tokenizer.encode("Hello ELM", add_bos=True)], device="cuda")
out_ids, traces = model.generate(ids, max_new_tokens=32, return_traces=True)
print(tokenizer.decode(out_ids[0].tolist()))
```

---

## Project Structure

- `elm/config.py` — `ELMConfig`, topology validation, and `nano`/`small`/`medium`/`large` presets
- `elm/model.py` — `ELMForCausalLM`, `ELMHierarchicalMoE` (4 → 16 → 8 → 4 → 2 → 1 funnel), RoPE, GQA, KV cache
- `elm/tokenizer.py` — Byte-Level BPE tokenizer with full GGUF metadata round-trip
- `elm/gguf_io.py` — `save_gguf`, `load_gguf`, `inspect_gguf` (`general.architecture = "ExpertLayerModel"`)
- `elm/trainer.py` — End-to-end trainer with cosine LR, AMP, utilization telemetry, and GGUF resume
- `elm/cli.py` — CLI (`train`, `export`, `inspect`, `generate`, `chat`)
- `docs/GGUF_SPEC.md` — Full `ExpertLayerModel` GGUF binary & tensor specification
- `tests/test_elm.py` — Automated verification of topology, gradients, KV cache, and GGUF round-trips
- `examples/quickstart.py` — End-to-end Python quickstart script
