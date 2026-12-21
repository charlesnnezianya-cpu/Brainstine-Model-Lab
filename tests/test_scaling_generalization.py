"""Tests for subject-stratified sampling and 49-subject neural competence benchmark."""

from __future__ import annotations

import torch

from brainstine.benchmark_49subjects import (
    BENCHMARK_49_PROBES,
    evaluate_49_subject_benchmark,
    verify_49_subject_coverage,
)
from brainstine.domain_registry import ALL_CANONICAL_SUBJECTS
from brainstine.frontier_lm import FrontierDenseConfig, FrontierDenseLM
from brainstine.stratified_sampling import (
    build_windows_from_docs,
    load_verified_corpus_splits,
    select_stratified_subset,
)
from brainstine.tokenizer import BrainstineTokenizer


from pathlib import Path


HAS_P19_TRAIN_JSONL = Path("data/corpus_phase19_v1/shards/splits/train_docs.jsonl").is_file()


def test_verified_corpus_splits_disjoint_and_49_subjects() -> None:
    pools, audit = load_verified_corpus_splits(include_c1b=True)
    assert audit["verified_cross_split_overlap"] == 0
    assert audit["total_canonical_subjects"] == 49
    if HAS_P19_TRAIN_JSONL:
        assert audit["train_subjects_covered"] == 49
        assert len(pools["train"]) >= 5888
    else:
        assert audit["train_subjects_covered"] == 12
        assert len(pools["train"]) >= 703
    assert audit["val_subjects_covered"] >= 47
    assert audit["test_subjects_covered"] >= 47
    assert len(pools["val"]) >= 315
    assert len(pools["test"]) >= 210


def test_stratified_sampling_reproducible_unique_and_order_invariant() -> None:
    pools, _ = load_verified_corpus_splits(include_c1b=True)
    train = pools["train"]

    s1, m1 = select_stratified_subset(train, 490, seed=42, split_label="train")
    # Reversed input order must yield identical manifest SHA-256 & doc set!
    s2, m2 = select_stratified_subset(list(reversed(train)), 490, seed=42, split_label="train")
    # Different seed must yield a different sample!
    s3, m3 = select_stratified_subset(train, 490, seed=137, split_label="train")

    assert len(s1) == 490
    if HAS_P19_TRAIN_JSONL:
        assert m1["subjects_covered"] == 49
        assert m1["missing_canonical_subjects"] == []
        assert max(m1["per_subject_docs"].values()) <= 15
    else:
        assert m1["subjects_covered"] == m1["subjects_available"] == 12
    assert m1["duplicate_doc_ids"] == 0
    assert m1["duplicate_sha256"] == 0
    assert m1["manifest_sha256"] == m2["manifest_sha256"]
    assert m1["manifest_sha256"] != m3["manifest_sha256"]
    assert min(m1["per_subject_docs"].values()) >= 1


def test_build_windows_from_docs_bounds_and_records_tokens() -> None:
    pools, _ = load_verified_corpus_splits(include_c1b=True)
    docs, _ = select_stratified_subset(pools["train"], 49, seed=7, split_label="train")
    tok = BrainstineTokenizer.load("data/corpus_phase10/tokenizer_v3.json")
    windows, subjects, stats = build_windows_from_docs(docs, tok, seq_len=64, max_windows_per_doc=2)
    assert len(windows) == len(subjects)
    assert len(windows) > 0
    assert stats["non_pad_tokens"] > 0
    assert stats["subjects_with_windows"] >= (45 if HAS_P19_TRAIN_JSONL else 12)
    assert all(w.shape == (64,) for w in windows)


def test_49subject_benchmark_coverage_and_evaluation() -> None:
    cov = verify_49_subject_coverage()
    assert cov["canonical_subjects_total"] == 49
    assert cov["canonical_subjects_covered"] == 49
    assert cov["missing_subjects"] == []
    assert cov["total_probes"] == len(BENCHMARK_49_PROBES) == 55
    assert {p.subject for p in BENCHMARK_49_PROBES} == set(ALL_CANONICAL_SUBJECTS)

    tok = BrainstineTokenizer.load("data/corpus_phase10/tokenizer_v3.json")
    model = FrontierDenseLM(FrontierDenseConfig.tiny_debug(vocab_size=tok.vocab_size)).eval()
    res = evaluate_49_subject_benchmark(model, tok, model_label="unit_tiny", max_new_tokens=6)
    assert res["benchmark_version"] == "brainstine_49subject_neural_only_v1"
    assert res["tokenizer_standalone_space_id"] == 264
    assert "fluency_and_likelihood" in res
    assert "factual_and_task_competence" in res
    assert len(res["by_pillar"]) == 6
    assert len(res["by_subject"]) == 49
