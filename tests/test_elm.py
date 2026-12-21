"""Comprehensive unit and integration tests for ELM (ExpertLayerModel) & GGUF I/O."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from elm.config import ELMConfig
from elm.gguf_io import GGUF_ARCH_NAME, inspect_gguf, load_gguf, save_gguf
from elm.model import ELMForCausalLM
from elm.tokenizer import ELMTokenizer
from elm.trainer import TrainConfig, train_elm


def _make_tiny_config(**overrides) -> ELMConfig:
    defaults = dict(
        vocab_size=320,
        context_length=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        l1_num_experts=6,
        l1_top_k=4,
        l1_ffn_dim=32,
        l2_experts_per_l1=5,
        l2_top_k_per_l1=4,
        l2_ffn_dim=32,
        narrowing_schedule=[16, 8, 4, 2, 1],
        narrowing_judge_dim=32,
        tie_word_embeddings=True,
    )
    defaults.update(overrides)
    return ELMConfig(**defaults)


def test_config_validation() -> None:
    cfg = _make_tiny_config()
    assert cfg.l1_top_k == 4
    assert cfg.l2_active_candidates == 16
    assert cfg.l2_total_experts == 30
    assert cfg.num_narrowing_stages == 4

    # Invalid schedules should raise ValueError
    for bad in ([12, 4, 1], [16, 8, 2], [16, 8, 8, 1], [16]):
        try:
            _make_tiny_config(narrowing_schedule=bad)
            raise AssertionError(f"Expected ValueError for schedule {bad}")
        except ValueError:
            pass


def test_hierarchical_4_to_16_to_1_funnel_topology() -> None:
    torch.manual_seed(0)
    cfg = _make_tiny_config()
    model = ELMForCausalLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 7))
    out = model(x, return_trace=True)

    assert out.logits.shape == (2, 7, cfg.vocab_size)
    assert out.traces is not None and len(out.traces) == cfg.n_layers

    for tr in out.traces:
        l1 = tr["l1_experts"]
        l2 = tr["l2_experts"]
        l2_parent = tr["l2_parent_l1"]
        assert l1.shape == (2, 7, 4)
        assert l2.shape == (2, 7, 16)

        # Every token must pick 4 distinct L1 experts and 16 distinct L2 experts belonging to those L1s
        for b in range(2):
            for t in range(7):
                l1_set = set(l1[b, t].tolist())
                l2_list = l2[b, t].tolist()
                assert len(l1_set) == 4, f"Expected 4 unique L1 experts, got {l1_set}"
                assert len(set(l2_list)) == 16, f"Expected 16 unique L2 experts, got {l2_list}"
                for idx, e2 in enumerate(l2_list):
                    parent_l1 = l2_parent[b, t, idx].item()
                    assert parent_l1 in l1_set
                    assert e2 // cfg.l2_experts_per_l1 == parent_l1

        # Verify progressive narrowing 16 -> 8 -> 4 -> 2 -> 1 with strict subset containment
        rounds = tr["narrowing_rounds"]
        assert [(r["from_k"], r["to_k"]) for r in rounds] == [(16, 8), (8, 4), (4, 2), (2, 1)]
        for b in range(2):
            for t in range(7):
                prev_set = set(l2[b, t].tolist())
                for r in rounds:
                    cur_set = set(r["surviving_l2"][b, t].tolist())
                    assert len(cur_set) == r["to_k"]
                    assert cur_set.issubset(prev_set)
                    prev_set = cur_set
                assert tr["winner_l2"][b, t].item() in prev_set


def test_custom_narrowing_schedule() -> None:
    cfg = _make_tiny_config(narrowing_schedule=[16, 4, 1], tie_word_embeddings=False)
    model = ELMForCausalLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 5))
    out = model(x, return_trace=True)
    assert out.traces is not None
    rounds = out.traces[0]["narrowing_rounds"]
    assert [(r["from_k"], r["to_k"]) for r in rounds] == [(16, 4), (4, 1)]


def test_end_to_end_gradient_flow_into_all_stages() -> None:
    torch.manual_seed(1)
    cfg = _make_tiny_config()
    model = ELMForCausalLM(cfg).train()
    x = torch.randint(0, cfg.vocab_size, (4, 16))
    y = torch.randint(0, cfg.vocab_size, (4, 16))

    out = model(x, targets=y)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()

    # Check gradients reach backbone, L1, L2, AND every narrowing stage judge
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
        if "narrow_stages" in name or "l1_router" in name or "l2_routers" in name:
            assert p.grad.abs().sum().item() > 0.0, f"Zero gradient on routing/judge param {name}"


def test_kv_cache_matches_full_forward() -> None:
    torch.manual_seed(2)
    cfg = _make_tiny_config()
    model = ELMForCausalLM(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 10))

    with torch.no_grad():
        full_out = model(prompt, use_cache=False).logits

        # Incremental prefill (first 6 tokens) + token-by-token decode (last 4 tokens)
        pre = model(prompt[:, :6], use_cache=True)
        caches = pre.kv_caches
        step_logits = [pre.logits]
        for pos in range(6, 10):
            nxt = model(prompt[:, pos : pos + 1], kv_caches=caches, use_cache=True)
            caches = nxt.kv_caches
            step_logits.append(nxt.logits)
        cached_out = torch.cat(step_logits, dim=1)

    max_diff = (full_out - cached_out).abs().max().item()
    assert max_diff < 1e-4, f"KV-cache mismatch: max_diff={max_diff}"


def test_gguf_roundtrip_all_quant_formats() -> None:
    torch.manual_seed(3)
    corpus = [
        "ELM is an ExpertLayerModel that chooses 4 Layer 1 experts and branches into 16 Layer 2 experts.",
        "Those 16 Layer 2 experts are narrowed progressively down to 8, 4, 2, and finally 1 best expert.",
        "Every ELM model exports cleanly to GGUF files under the ExpertLayerModel architecture.",
    ] * 10
    tok = ELMTokenizer.train_from_texts(corpus, vocab_size=320, min_frequency=1)
    cfg = _make_tiny_config(vocab_size=tok.vocab_size)
    model = ELMForCausalLM(cfg).eval()

    sample_text = "ELM chooses 4 experts then 16 experts."
    sample_ids = tok.encode(sample_text, add_bos=True)
    x = torch.tensor([sample_ids], dtype=torch.long)
    with torch.no_grad():
        ref_logits = model(x).logits

    # (max_weight_err, min_logit_cosine_sim)
    tolerances = {
        "f32": (1e-6, 0.999999),
        "f16": (2e-3, 0.999),
        "q8_0": (1e-2, 0.95),
        "q4_0": (2e-1, 0.75),
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        for quant, (w_tol, cos_min) in tolerances.items():
            gguf_path = Path(tmpdir) / f"elm_{quant}.gguf"
            save_gguf(model, gguf_path, tokenizer=tok, quant=quant, model_name=f"ELM-Test-{quant}")

            info = inspect_gguf(gguf_path)
            assert info["architecture"] == GGUF_ARCH_NAME
            assert info["kv"]["ExpertLayerModel.expert_layer1_used_count"] == 4
            assert info["kv"]["ExpertLayerModel.expert_layer2_used_per_l1_count"] == 4
            assert list(info["kv"]["ExpertLayerModel.narrowing_schedule"]) == [16, 8, 4, 2, 1]

            loaded_model, loaded_tok, meta = load_gguf(gguf_path, device="cpu")
            assert meta["architecture"] == GGUF_ARCH_NAME
            assert loaded_tok is not None
            assert loaded_tok.encode(sample_text, add_bos=True) == sample_ids
            assert loaded_tok.decode(sample_ids) == sample_text

            # Verify tensor-level weight round-trip accuracy
            max_w_err = max(
                (p1 - p2).abs().max().item()
                for p1, p2 in zip(model.parameters(), loaded_model.parameters())
            )
            assert max_w_err < w_tol, f"GGUF {quant} max weight err {max_w_err} >= {w_tol}"

            with torch.no_grad():
                loaded_logits = loaded_model(x).logits
            assert torch.isfinite(loaded_logits).all()
            if quant == "f32":
                assert (ref_logits - loaded_logits).abs().max().item() < 1e-5
            cos = torch.nn.functional.cosine_similarity(
                ref_logits.reshape(-1), loaded_logits.reshape(-1), dim=0
            ).item()
            assert cos >= cos_min, f"GGUF {quant} logit cosine {cos:.5f} < {cos_min}"

            # Verify generation directly from reloaded GGUF
            gen_ids, gen_traces = loaded_model.generate(
                x, max_new_tokens=6, temperature=0.0, return_traces=True
            )
            assert gen_ids.shape[1] >= x.shape[1] + 1
            assert len(gen_traces) >= 1


def test_training_and_gguf_resume_pipeline() -> None:
    corpus = [
        "The ExpertLayerModel routes each token through four Layer 1 experts. "
        "Each Layer 1 expert routes to four Layer 2 child experts, making sixteen experts in total. "
        "Tournament narrowing judges reduce sixteen to eight, eight to four, four to two, and two to one. "
    ] * 40

    with tempfile.TemporaryDirectory() as tmpdir:
        out1 = Path(tmpdir) / "run1"
        cfg = _make_tiny_config(vocab_size=300)
        res1 = train_elm(
            texts=corpus,
            model_config=cfg,
            train_config=TrainConfig(
                steps=12,
                batch_size=4,
                seq_len=32,
                learning_rate=3e-3,
                warmup_steps=2,
                eval_interval=6,
                log_interval=6,
                device="cpu",
                output_dir=str(out1),
                export_gguf_quant="q8_0",
            ),
            verbose=False,
        )
        assert res1["gguf_path"].exists()
        assert res1["history"][-1]["lm_loss"] < res1["history"][0]["lm_loss"]

        # Resume / fine-tune directly from the exported GGUF file!
        out2 = Path(tmpdir) / "run2"
        res2 = train_elm(
            texts=corpus,
            train_config=TrainConfig(
                steps=6,
                batch_size=4,
                seq_len=32,
                learning_rate=1e-3,
                warmup_steps=1,
                eval_interval=6,
                log_interval=6,
                device="cpu",
                output_dir=str(out2),
                export_gguf_quant="f16",
            ),
            resume_gguf=res1["gguf_path"],
            verbose=False,
        )
        assert res2["gguf_path"].exists()


def run_all_tests() -> None:
    tests = [
        test_config_validation,
        test_hierarchical_4_to_16_to_1_funnel_topology,
        test_custom_narrowing_schedule,
        test_end_to_end_gradient_flow_into_all_stages,
        test_kv_cache_matches_full_forward,
        test_gguf_roundtrip_all_quant_formats,
        test_training_and_gguf_resume_pipeline,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} ELM test suites passed!")


if __name__ == "__main__":
    run_all_tests()
