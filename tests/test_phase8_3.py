"""Automated behavioral verification tests for Brainstine Phase 8.2/8.3 runtime, recovery, KB, Track 8 & APIs."""

from __future__ import annotations

import json
from pathlib import Path
import urllib.error
import urllib.request

import pytest
import torch

from brainstine.knowledge import KnowledgeEngine
from brainstine.phase8_2_model import (
    BrainstineLMv2,
    get_v1_authoritative_config,
    get_v2_100m_config,
    get_v2_comparable_cpu_config,
)
from brainstine.phase8_2_runtime_service import (
    build_live_runtime_status,
    generate_with_slot,
    rag_generate_with_slot,
)
from brainstine.phase8_2_tokenizer import TOKENIZER_V3_PATH
from brainstine.phase8_3_corpus import build_separate_token_accounting
from brainstine.phase8_3_recovery import run_recovery_audit
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.tokenizer_v4 import BrainstineTokenizerV4

REPO_ROOT = Path(__file__).resolve().parent.parent


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None, timeout: int = 35):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_v1_and_v2_parameter_integrity():
    v1_cfg = get_v1_authoritative_config()
    assert v1_cfg.vocab_size == 4096
    assert v1_cfg.context_length == 256
    assert v1_cfg.d_model == 256

    v2_cfg = get_v2_100m_config(gradient_checkpointing=False)
    v2_model = BrainstineLMv2(v2_cfg)
    assert sum(p.numel() for p in v2_model.parameters()) == 99_306_240
    assert v2_cfg.vocab_size == 16_384
    assert v2_cfg.context_length == 2_048

    v2c = get_v2_comparable_cpu_config()
    assert sum(p.numel() for p in BrainstineLMv2(v2c).parameters()) == 5_770_496


def test_tokenizer_v2_roundtrip_and_byte_fallback():
    tok_v2 = BrainstineTokenizerV4.load(REPO_ROOT / "data/phase8_2/tokenizer_v2_16k/tokenizer_v2_16k.json")
    assert tok_v2.vocab_size == 16_384
    samples = [
        "Einstein's E = mc^2 explains mass-energy equivalence.",
        "def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)",
        "Unicode fallback test: ∑ ∫ π ≈ 3.14159 → 🚀",
    ]
    for s in samples:
        ids = tok_v2.encode(s, add_bos=False, add_eos=False)
        assert tok_v2.decode(ids) == s


def test_recovery_audit_never_fabricates_phase7():
    audit = run_recovery_audit(REPO_ROOT)
    assert audit["historical_phase7_step2650_recovered"] is False
    assert audit["any_historical_checkpoint_recovered"] is False


def test_separate_6bucket_token_accounting():
    v3_train = json.loads((REPO_ROOT / "data/phase8_2/shards_v3_4k/train/manifest.json").read_text())
    v3_val = json.loads((REPO_ROOT / "data/phase8_2/shards_v3_4k/val/manifest.json").read_text())
    v3_test = json.loads((REPO_ROOT / "data/phase8_2/shards_v3_4k/test/manifest.json").read_text())
    v2_train = json.loads((REPO_ROOT / "data/phase8_2/shards_v2_16k/train/manifest.json").read_text())
    v2_val = json.loads((REPO_ROOT / "data/phase8_2/shards_v2_16k/val/manifest.json").read_text())
    v2_test = json.loads((REPO_ROOT / "data/phase8_2/shards_v2_16k/test/manifest.json").read_text())
    acct = build_separate_token_accounting(
        v3_manifest={"splits": {"train": v3_train, "val": v3_val, "test": v3_test}},
        v2_manifest={"splits": {"train": v2_train, "val": v2_val, "test": v2_test}},
        repeated_epoch_tokens_processed=40960,
        kb_document_count=200,
        media_counts={"images": 11, "audio_clips": 6, "video_clips": 1},
        specialist_v3_overlapping={"stem": 16_540_000, "science": 11_700_000, "mathematics": 4_140_000},
    )
    assert "1_unique_approved_training_tokens" in acct
    assert acct["1_unique_approved_training_tokens"]["v3_4k"] >= 28_000_000
    assert acct["1_unique_approved_training_tokens"]["v2_16k"] >= 15_000_000


def test_kb_persistent_ingestion_fts_sync_and_search(tmp_path: Path):
    from brainstine.knowledge import KnowledgeDatabase

    db_file = tmp_path / "test_kb.db"
    db = KnowledgeDatabase(db_file)
    try:
        db.add_document(
            title="Brainstine Test Quantum Note",
            text="Quantum superposition allows a qubit to represent linear combinations of basis states.",
            subject="science",
            license="CC0-1.0",
            attribution="Brainstine Test Suite",
            source_name="pytest_source",
            source_url="file://pytest",
        )
        stats = db.get_stats()
        assert stats["document_count"] == 1
        assert stats["fts_in_sync"] is True
        ke = KnowledgeEngine(db)
        hits = ke.retrieve("quantum superposition qubit", top_k=3)
        assert len(hits) >= 1
    finally:
        db.close()


def test_production_kb_has_verified_docs():
    from brainstine.knowledge import KnowledgeDatabase

    db_file = REPO_ROOT / "data/brainstine_knowledge.db"
    assert db_file.is_file()
    db = KnowledgeDatabase(db_file)
    try:
        stats = db.get_stats()
        assert stats["document_count"] >= 200
        assert stats["fts_in_sync"] is True
    finally:
        db.close()


def test_real_checkpoint_neural_and_rag_generation():
    ckpt_v2 = REPO_ROOT / "checkpoints/phase8_2_v2_comparable/brainstine_v2_comp_p8_2_latest.pt"
    assert ckpt_v2.is_file(), "V2-comparable checkpoint missing"

    gen = generate_with_slot(slot_id="v2_comp_step80", prompt="Photosynthesis converts", max_new_tokens=12, seed=42)
    assert gen["ok"] is True
    assert gen["num_parameters"] == 5_770_496
    assert gen["external_ai_apis_used"] is False
    assert isinstance(gen["completion"], str)

    rag = rag_generate_with_slot(slot_id="v2_comp_step80", prompt="What is gravity?", max_new_tokens=12, seed=42)
    assert rag["ok"] is True
    assert rag["mode"] == "retrieval_assisted_neural"
    assert rag["neural_attempted"] is True
    assert isinstance(rag["neural_quality_passed"], bool)
    if rag["neural_quality_passed"]:
        assert rag["retrieved_passage_count"] >= 1
    else:
        assert rag["model_used"] is False
        assert rag["response_source"] in ("kb_extractive_fallback", "insufficient_evidence_quality_gate")


def test_live_runtime_status_truthfulness():
    st = build_live_runtime_status()
    assert st["external_ai_apis_used"] is False
    assert st["historical_phase7_step2650_present"] is False
    assert len(st["multimodal_8_tracks"]) == 8
    assert st["tracks_summary"]["production_completed_count"] == 0
    assert st["tracks_summary"]["dev_partially_trained_count"] >= 7


def test_live_http_api_truthfulness():
    code_r, ready = _http_json("http://127.0.0.1:3000/api/readiness")
    assert code_r == 200
    assert ready["knowledge_document_count"] >= 200
    assert ready["runtime_mode"] == "Neural + KB"
    assert ready["frontier_models_registered"] == 8
    assert ready["frontier_models_trained"] == 0

    code_p7, p7 = _http_json("http://127.0.0.1:3000/api/phase7/generate", method="POST", payload={"prompt": "test"})
    assert code_p7 == 503
    assert p7["error_code"] == "HISTORICAL_CHECKPOINT_MISSING"
    assert "Step 2,650" not in json.dumps(p7)

    code_rag, rag = _http_json(
        "http://127.0.0.1:3000/api/generate",
        method="POST",
        payload={"prompt": "What is energy?", "inference_mode": "hybrid_rag", "model_slot": "v2_comp_step80", "max_new_tokens": 10},
    )
    assert code_rag == 200
    assert rag["external_ai_apis_used"] is False
    assert rag["neural_attempted"] is True
    assert rag["response_source"] in ("retrieval_assisted_neural", "kb_extractive_fallback", "insufficient_evidence_quality_gate")
