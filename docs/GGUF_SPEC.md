# GGUF Architecture Specification: `ExpertLayerModel` (ELM)

This document specifies the binary GGUF schema used by **ELM (ExpertLayerModel)** files so any runtime (Python, C++, or a custom `llama.cpp` backend) can load, inspect, quantize, and execute ELM models.

---

## 1. General Header Keys

| Key | Type | Value / Description |
|---|---|---|
| `general.architecture` | `string` | `"ExpertLayerModel"` |
| `general.name` | `string` | Human-readable model name |
| `general.description` | `string` | Architecture & topology summary |
| `general.file_type` | `uint32` | Standard `LlamaFileType` (`ALL_F32`, `MOSTLY_F16`, `MOSTLY_Q8_0`, `MOSTLY_Q4_0`) |
| `general.quantization_version` | `uint32` | `GGML_QUANT_VERSION` (2) |

---

## 2. Architecture Metadata (`ExpertLayerModel.*`)

| Key | Type | Default | Description |
|---|---|---|---|
| `ExpertLayerModel.vocab_size` | `uint32` | 4096 | Vocabulary size |
| `ExpertLayerModel.context_length` | `uint32` | 512 | Maximum sequence length |
| `ExpertLayerModel.embedding_length` | `uint32` | 256 | Hidden dimension $d_{\text{model}}$ (multiple of 32) |
| `ExpertLayerModel.block_count` | `uint32` | 4 | Number of ELM Transformer blocks |
| `ExpertLayerModel.attention.head_count` | `uint32` | 4 | Number of query attention heads |
| `ExpertLayerModel.attention.head_count_kv` | `uint32` | 2 | Number of key/value attention heads (GQA) |
| `ExpertLayerModel.attention.layer_norm_rms_epsilon` | `float32` | `1e-6` | RMSNorm epsilon |
| `ExpertLayerModel.rope.freq_base` | `float32` | `10000.0` | RoPE theta base frequency |
| `ExpertLayerModel.tie_word_embeddings` | `bool` | `true` | If `true`, `output.weight` shares `token_embd.weight` |
| `ExpertLayerModel.expert_layer1_count` | `uint32` | 8 | Total Layer-1 experts $N_1$ |
| `ExpertLayerModel.expert_layer1_used_count` | `uint32` | 4 | Layer-1 active experts per token $k_1 = 4$ |
| `ExpertLayerModel.expert_layer1_ffn_length` | `uint32` | 128 | SwiGLU hidden size of each Layer-1 expert |
| `ExpertLayerModel.expert_layer2_per_l1_count` | `uint32` | 6 | Child Layer-2 experts owned by each Layer-1 expert $M_2$ |
| `ExpertLayerModel.expert_layer2_used_per_l1_count` | `uint32` | 4 | Child Layer-2 experts chosen per active L1 expert ($k_1 \cdot k_2 = 16$) |
| `ExpertLayerModel.expert_layer2_ffn_length` | `uint32` | 128 | SwiGLU hidden size of each Layer-2 expert |
| `ExpertLayerModel.narrowing_schedule` | `array[uint32]` | `[16, 8, 4, 2, 1]` | Candidate count at each progressive narrowing stage |
| `ExpertLayerModel.narrowing_judge_dim` | `uint32` | 64 | Hidden dimension $d_j$ of each tournament judge |
| `ExpertLayerModel.narrowing_temperature` | `float32` | `1.0` | Finalist competition temperature |

---

## 3. Embedded Tokenizer Metadata

ELM GGUF files embed a complete Byte-Level BPE tokenizer using standard GGUF tokenizer keys:

- `tokenizer.ggml.model = "gpt2"`
- `tokenizer.ggml.pre = "default"`
- `tokenizer.ggml.tokens` (string array of length `vocab_size`)
- `tokenizer.ggml.token_type` (`int32` array: `1 = NORMAL`, `3 = CONTROL`)
- `tokenizer.ggml.merges` (string array of `"a b"` BPE merge pairs)
- `tokenizer.ggml.bos_token_id`, `eos_token_id`, `unknown_token_id`, `padding_token_id`

---

## 4. Tensor Naming & Shapes

Shapes below are written in **PyTorch row-major order** (GGUF headers store dimensions reversed in GGML column-major order `ne[0], ne[1], ...`). Let $D = d_{\text{model}}$, $H_q = \text{head\_count} \cdot d_{\text{head}}$, $H_{kv} = \text{head\_count\_kv} \cdot d_{\text{head}}$, $N_1 = \text{expert\_layer1\_count}$, $M_2 = \text{expert\_layer2\_per\_l1\_count}$, $N_2 = N_1 \cdot M_2$.

### Global Tensors

| GGUF Tensor Name | PyTorch Shape | Quant Policy (`q8_0` / `q4_0`) |
|---|---|---|
| `token_embd.weight` | `[vocab_size, D]` | `Q8_0` (kept `Q8_0` under `q4_0`) |
| `output_norm.weight` | `[D]` | `F32` |
| `output.weight` *(if untied)* | `[vocab_size, D]` | `Q8_0` (kept `Q8_0` under `q4_0`) |

### Per-Block Tensors (`blk.{i}.`, for `i = 0 .. block_count - 1`)

| GGUF Tensor Name | PyTorch Shape | Quant Policy |
|---|---|---|
| `blk.{i}.attn_norm.weight` | `[D]` | `F32` |
| `blk.{i}.attn_q.weight` | `[H_q, D]` | Quantized (`F16`/`Q8_0`/`Q4_0`) |
| `blk.{i}.attn_k.weight` | `[H_kv, D]` | Quantized |
| `blk.{i}.attn_v.weight` | `[H_kv, D]` | Quantized |
| `blk.{i}.attn_output.weight` | `[D, H_q]` | Quantized |
| `blk.{i}.ffn_norm.weight` | `[D]` | `F32` |
| `blk.{i}.elm_l1_router.weight` | `[N_1, D]` | `F32` (routing precision) |
| `blk.{i}.elm_l1_gate_exps.weight` | `[N_1, d_ff1, D]` | Quantized |
| `blk.{i}.elm_l1_up_exps.weight` | `[N_1, d_ff1, D]` | Quantized |
| `blk.{i}.elm_l1_down_exps.weight` | `[N_1, D, d_ff1]` | Quantized |
| `blk.{i}.elm_l2_routers.weight` | `[N_1, M_2, D]` | `F32` (routing precision) |
| `blk.{i}.elm_l2_gate_exps.weight` | `[N_2, d_ff2, D]` | Quantized |
| `blk.{i}.elm_l2_up_exps.weight` | `[N_2, d_ff2, D]` | Quantized |
| `blk.{i}.elm_l2_down_exps.weight` | `[N_2, D, d_ff2]` | Quantized |
| `blk.{i}.elm_narrow.{s}.ctx_proj.weight` | `[d_j, D]` | `F32` (tournament fidelity) |
| `blk.{i}.elm_narrow.{s}.cand_proj.weight` | `[d_j, D]` | `F32` (tournament fidelity) |
| `blk.{i}.elm_narrow.{s}.score.weight` | `[1, d_j]` | `F32` (tournament fidelity) |

where `s = 0 .. len(narrowing_schedule) - 2` (for `[16, 8, 4, 2, 1]`, `s ∈ {0, 1, 2, 3}`).

---

## 5. Exact Inference Forward Pass

For each token hidden state $x \in \mathbb{R}^{D}$ after `ffn_norm`:

1. **Layer 1 (choose 4)**:
   - $s_1 = \log\text{softmax}(W_{\text{l1\_router}} x) \in \mathbb{R}^{N_1}$
   - Select top-$k_1$ ($k_1=4$) indices $I_1 \subset \{0,\dots,N_1-1\}$.
   - For each $a \in \{0,1,2,3\}$ with $e_1 = I_1[a]$:
     - $\delta^{(1)}_a = W^{(1,\text{down})}_{e_1} \big(\text{SiLU}(W^{(1,\text{gate})}_{e_1} x) \odot (W^{(1,\text{up})}_{e_1} x)\big)$
     - $h^{(1)}_a = x + \delta^{(1)}_a$

2. **Layer 2 (each L1 chooses 4 → 16 total)**:
   - For each $a \in \{0,1,2,3\}$ with $e_1 = I_1[a]$:
     - $s_{2,a} = \log\text{softmax}(W_{\text{l2\_routers}}[e_1] h^{(1)}_a) \in \mathbb{R}^{M_2}$
     - Select top-$k_2$ ($k_2=4$) local child indices $I_{2,a} \subset \{0,\dots,M_2-1\}$.
     - Global Layer-2 expert ID: $e_2 = e_1 \cdot M_2 + I_{2,a}[b]$.
     - $\delta^{(2)}_{a,b} = W^{(2,\text{down})}_{e_2} \big(\text{SiLU}(W^{(2,\text{gate})}_{e_2} h^{(1)}_a) \odot (W^{(2,\text{up})}_{e_2} h^{(1)}_a)\big)$
     - Candidate output: $h^{(2)}_{a,b} = \delta^{(1)}_a + \delta^{(2)}_{a,b}$
     - Candidate score: $S^{(0)}_{a,b} = s_1[e_1] + s_{2,a}[I_{2,a}[b]]$
   - Flatten the $4 \times 4 = 16$ candidates into $(H^{(0)}, S^{(0)})$.

3. **Progressive Narrowing Funnel (`[16, 8, 4, 2, 1]`)**:
   - For stage $s = 0, \dots, R-1$ reducing $K_s \to K_{s+1}$:
     - Judge logits: $j_c = w_s^\top \text{SiLU}(U_s x + V_s H^{(s)}_c)$ for $c \in \{0,\dots,K_s-1\}$
     - $S^{\text{next}}_c = S^{(s)}_c + \log\text{softmax}(j)_c$
     - Keep top-$K_{s+1}$ candidates by $S^{\text{next}}$.
   - After the final stage ($K_R = 1$), output the single surviving best expert vector $H^{(R)}_0$ and add it to the Transformer residual stream.

---

## 6. Registering in `llama.cpp` (Integration Guide)

To add native C++ execution of `ExpertLayerModel` `.gguf` files directly inside `llama.cpp`:

1. Add `LLM_ARCH_EXPERT_LAYER_MODEL` to `enum llm_arch` in `src/llama-arch.h` and map `"ExpertLayerModel"` in `LLM_ARCH_NAMES` (`src/llama-arch.cpp`).
2. Add the tensor enum entries (`LLM_TENSOR_ELM_L1_ROUTER`, `LLM_TENSOR_ELM_L1_GATE_EXPS`, ..., `LLM_TENSOR_ELM_NARROW_SCORE`) and map them to the tensor names in Section 4.
3. Parse `ExpertLayerModel.*` hyperparameters in `llama_model::load_hparams()`.
4. Implement `llm_build_elm()` using `ggml_mul_mat_id` for Stages 1 & 2 and `ggml_top_k` + judge projections for Stage 3.
