"""Focused verification tests for Brainstine Phase 16 engineering, corpus, training, and eval."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pytest
import torch

from brainstine.config import BrainstineConfig
from brainstine.corpus_engineering import SourceRegister, WikimediaAPIAdapter
from brainstine.generation import generate_tokens
from brainstine.intelligence_bench import (
    BENCHMARK_DOMAINS,
    evaluate_lm_split_detailed,
    run_symbolic_10domain_benchmark,
)
from brainstine.model import BrainstineLM
from brainstine.tokenizer import BrainstineTokenizer


def _make_tiny_model(vocab_size: int = 64) -> BrainstineLM:
    torch.manual_seed(7)
    cfg = BrainstineConfig(
        vocab_size=vocab_size,
        context_length=32,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
    )
    return BrainstineLM(cfg)


def test_generate_tokens_no_repeat_ngram_and_suppress() -> None:
    model = _make_tiny_model(vocab_size=64)
    prompt = torch.tensor([2, 10, 11, 12], dtype=torch.long)
    suppressed = (10, 11, 12, 13, 14)

    out = generate_tokens(
        model,
        prompt,
        max_new_tokens=24,
        do_sample=False,
        no_repeat_ngram_size=3,
        suppress_token_ids=suppressed,
        stop_on_eos=False,
    )
    seq = out.tolist()
    generated = seq[len(prompt) :]
    assert len(generated) == 24
    # None of the suppressed token IDs may appear in newly generated tokens.
    assert not any(tok in suppressed for tok in generated)
    # No repeated 3-gram may occur across the full sequence.
    trigrams = [tuple(seq[i : i + 3]) for i in range(len(seq) - 2)]
    counts = Counter(trigrams)
    assert all(c == 1 for c in counts.values()), f"Repeated 3-gram detected: {counts.most_common(3)}"


def test_generate_tokens_rejects_invalid_no_repeat_ngram() -> None:
    model = _make_tiny_model(vocab_size=64)
    with pytest.raises(ValueError, match="no_repeat_ngram_size"):
        generate_tokens(model, torch.tensor([2, 5]), max_new_tokens=4, no_repeat_ngram_size=1)


def test_wikimedia_adapter_marks_omitted_titles_failed(tmp_path: Path) -> None:
    reg = SourceRegister.load("data/registry/brainstine_source_register.json")
    adapter = WikimediaAPIAdapter(
        entry=reg.get("simple_wikipedia_en"),
        api_endpoint="https://simple.wikipedia.org/w/api.php",
        request_delay_sec=0.0,
    )

    def fake_fetch_batch(
        titles: Sequence[str],
        intro_only: bool = False,
        timeout: Any = None,
        max_retries: Any = None,
        backoff_base_sec: Any = None,
    ) -> Tuple[List[Dict[str, Any]], int]:
        # Simulate MediaWiki returning only the first title and dropping the second via truncation.
        return (
            [
                {
                    "pageid": 1,
                    "title": titles[0],
                    "fullurl": "https://en.wikipedia.org/wiki/Alpha",
                    "extract": "Alpha is a scientific topic with sufficient text length. " * 8,
                    "revisions": [{"revid": 123, "timestamp": "2026-12-01T00:00:00Z"}],
                }
            ],
            512,
        )

    adapter._fetch_batch = fake_fetch_batch  # type: ignore[method-assign]
    out_jsonl = tmp_path / "out.jsonl"
    ckpt_path = tmp_path / "ckpt.json"
    # intro_only=True allows chunk size > 1 so omission happens inside a batch.
    report, _ = adapter.fetch_catalog(
        [("Alpha", "science"), ("Beta_Omitted", "science")],
        output_jsonl=out_jsonl,
        batch_size=2,
        intro_only=True,
        checkpoint_path=ckpt_path,
        resume_existing_jsonl=False,
    )
    assert report.records_accepted == 1
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert "alpha" in ckpt["completed_titles"]
    assert "beta_omitted" in ckpt["failed_titles"]
    assert "beta_omitted" not in ckpt["completed_titles"]


def test_symbolic_10domain_benchmark_covers_all_domains() -> None:
    report = run_symbolic_10domain_benchmark()
    assert set(report["by_domain"].keys()) == set(BENCHMARK_DOMAINS)
    assert report["total_probes"] >= 10
    assert report["passed_probes"] == report["total_probes"]
    assert report["overall_accuracy"] == 1.0


def test_evaluate_lm_split_detailed_separates_non_whitespace_accuracy() -> None:
    tok_path = Path("data/corpus_phase10/tokenizer_v3.json")
    ds_dir = Path("data/corpus_phase16_v1/shards")
    if not tok_path.is_file() or not (ds_dir / "manifest.json").is_file():
        pytest.skip("Phase 16 snapshot or tokenizer missing.")

    tok = BrainstineTokenizer.load(tok_path)
    space_id = tok.encode(" ", add_bos=False, add_eos=False)[0]
    cfg = BrainstineConfig(
        vocab_size=tok.vocab_size,
        context_length=64,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
    )
    model = BrainstineLM(cfg)
    # Force tied lm_head (no bias) to predict standalone space token everywhere.
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.final_norm.bias.fill_(1.0)
        model.lm_head.weight[space_id].fill_(1.0)

    metrics = evaluate_lm_split_detailed(
        model, ds_dir, "val", tok, seq_len=64, batch_size=2, max_batches=2
    )
    assert metrics["predicted_whitespace_fraction"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["accuracy_non_whitespace"] == 0.0
    assert metrics["accuracy_all_tokens"] == pytest.approx(metrics["whitespace_token_fraction"], abs=1e-6)


def test_corpus_phase16_v1_snapshot_and_phase14_immutability() -> None:
    p14_manifest = Path("data/corpus_phase14/shards/manifest.json")
    p16_manifest = Path("data/corpus_phase16_v1/shards/manifest.json")
    if not p16_manifest.is_file():
        pytest.skip("Phase 16 snapshot not present.")

    p14_sha = hashlib.sha256(p14_manifest.read_bytes()).hexdigest()
    assert p14_sha == "a7c70480c04eefff821928fe76302d2df1db02ec2ce17b218ea626fa23137efd"

    m = json.loads(p16_manifest.read_text(encoding="utf-8"))
    assert m["total_train_tokens"] >= 1_000_000
    assert m["total_val_tokens"] > 0
    assert m["total_test_tokens"] > 0
    assert len(m["splits"]["train"]) >= 1
    assert len(m["splits"]["val"]) >= 1
    assert len(m["splits"]["test"]) >= 1

    # Confirm zero document overlap across all 3 split manifests via phase16_acquisition_summary.json.
    docs_report = Path("data/corpus_phase16_v1/phase16_acquisition_summary.json")
    assert docs_report.is_file()
    rep = json.loads(docs_report.read_text(encoding="utf-8"))
    leak = rep.get("three_way_leakage_check") or rep.get("leakage") or {}
    if "train_val_doc_overlap" in leak:
        assert leak["train_val_doc_overlap"] == 0
        assert leak["train_test_doc_overlap"] == 0
        assert leak["val_test_doc_overlap"] == 0


def test_track02_colab_notebook_and_cpu_run_manifest() -> None:
    nb_path = Path("notebooks/brainstine_track02_colab.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "START_TRACK02_GPU = False" in src
    assert "--require-cuda" in src
    assert "corpus_phase16_v1" in src
    assert "PERSIST_ROOT.mkdir(parents=True, exist_ok=True)" in src

    rm_path = Path("artifacts/runs/track02_p16_v1/run_manifest.json")
    if rm_path.is_file():
        rm = json.loads(rm_path.read_text(encoding="utf-8"))
        assert rm["track"] == "track_02_phase16_continued"
        assert rm["start_step"] == 32
        assert rm["final_step"] == 64
        assert rm["total_non_pad_tokens_seen"] == 65_536
        assert rm["test_tokens"] == 87_738
        assert rm["resumed_from"] == "latest"
        assert all(c["integrity"]["valid"] for c in rm["checkpoint_history"])
