"""Phase 19 Verification & Regression Tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from brainstine.data_pipeline import _normalize_for_exact_hash
from brainstine.deployment import BrainstineInferenceEngine, InferenceEngineError
from brainstine.domain_registry import build_domain_coverage_report
from brainstine.engine import check_split_leakage
from brainstine.intelligence_bench_v2 import (
    evaluate_retrieval_layer_15domains,
    evaluate_symbolic_layer_15domains,
)
from brainstine.neural_eval_v2 import (
    NEURAL_COMPETENCE_SUITE_V2,
    compute_checkpoint_selection_score,
    verify_eval_suite_not_in_train,
)
from brainstine.tokenizer import BrainstineTokenizer
from scripts.build_phase19_corpus import _parse_pmc_license
from scripts.run_track01_pretraining import assert_safe_output_dir


ROOT = Path(__file__).resolve().parent.parent


def test_pmc_license_parser_rejects_nc_nd_and_accepts_ccby() -> None:
    nc_xml = ET.fromstring(
        '<article><front><article-meta><permissions><license license-type="open-access">'
        '<license-p>This is a CC BY-NC 4.0 non-commercial license.</license-p>'
        "</license></permissions></article-meta></front></article>"
    )
    nd_xml = ET.fromstring(
        '<article><front><article-meta><permissions><license>'
        '<ext-link xmlns:xlink="http://www.w3.org/1999/xlink" xlink:href="https://creativecommons.org/licenses/by-nd/4.0/"/>'
        "</license></permissions></article-meta></front></article>"
    )
    ccby_xml = ET.fromstring(
        '<article><front><article-meta><permissions><license>'
        '<ext-link xmlns:xlink="http://www.w3.org/1999/xlink" xlink:href="https://creativecommons.org/licenses/by/4.0/"/>'
        "<license-p>Creative Commons Attribution 4.0 International</license-p>"
        "</license></permissions></article-meta></front></article>"
    )
    assert _parse_pmc_license(nc_xml) == (None, None)
    assert _parse_pmc_license(nd_xml) == (None, None)
    lic_id, lic_url = _parse_pmc_license(ccby_xml)
    assert lic_id == "CC-BY-4.0"
    assert "licenses/by/4.0" in lic_url


def test_phase19_corpus_milestone_splits_and_anti_leakage() -> None:
    p19_dir = ROOT / "data" / "corpus_phase19_v1"
    p19_shards = p19_dir / "shards"
    p18_splits = ROOT / "data" / "corpus_phase18_v1" / "shards" / "splits"

    manifest = json.loads((p19_shards / "manifest.json").read_text(encoding="utf-8"))
    assert int(manifest["total_train_tokens"]) >= 20_000_000
    assert int(manifest["total_val_tokens"]) > 0
    assert int(manifest["total_test_tokens"]) > 0

    leak = check_split_leakage(p19_shards, fail_on_doc_overlap=True)
    assert leak["leakage_detected"] is False
    assert leak["doc_overlap_count"] == 0

    # Ensure Phase 18 held-out val and test docs never leaked into Phase 19 train split
    p18_held_hashes = set()
    for sp in ("val", "test"):
        for line in (p18_splits / f"{sp}_docs.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                p18_held_hashes.add(_normalize_for_exact_hash(json.loads(line)["text"]))

    p19_train_hashes = set()
    with (p19_shards / "splits" / "train_docs.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                p19_train_hashes.add(_normalize_for_exact_hash(json.loads(line)["text"]))

    assert len(p18_held_hashes & p19_train_hashes) == 0


def test_phase19_domain_coverage_49_of_49() -> None:
    report = build_domain_coverage_report(
        training_snapshot_dir=ROOT / "data" / "corpus_phase19_v1",
        retrieval_db_path=ROOT / "data" / "brainstine_knowledge.db",
    )
    assert report["neural_covered_subject_count"] == 49
    assert report["taxonomy_subject_count"] == 49
    assert report["missing_subjects"] == []
    assert report["unlicensed_neural_records"] == []
    assert report["per_subject"]["everyday_mathematics"]["neural_train_docs"] >= 12


def test_retrieval_and_symbolic_layers_both_15_of_15() -> None:
    ret = evaluate_retrieval_layer_15domains(ROOT / "data" / "brainstine_knowledge.db")
    sym = evaluate_symbolic_layer_15domains()
    assert ret["passed"] == 15 and ret["total"] == 15
    assert sym["passed"] == 15 and sym["total"] == 15


def test_neural_eval_v2_clean_and_selection_scoring() -> None:
    assert len(NEURAL_COMPETENCE_SUITE_V2) == 32
    leak = verify_eval_suite_not_in_train(ROOT / "data" / "corpus_phase19_v1" / "shards")
    assert leak["clean"] is True
    assert leak["leaked_cases"] == []

    collapsed = compute_checkpoint_selection_score(
        {
            "val_metrics": {
                "bits_per_byte": 2.4,
                "loss_nats": 4.4,
                "accuracy_non_whitespace": 0.02,
                "pred_pure_space_fraction": 0.85,
                "unique_tokens_predicted": 3,
            },
            "test_metrics": {"bits_per_byte": 2.3},
            "overall_generation": {
                "mean_distinct_1": 0.2,
                "mean_repeated_word_trigram_rate": 0.8,
                "mean_keyword_hit_rate": 0.0,
            },
        }
    )
    healthy = compute_checkpoint_selection_score(
        {
            "val_metrics": {
                "bits_per_byte": 2.3,
                "loss_nats": 4.2,
                "accuracy_non_whitespace": 0.05,
                "pred_pure_space_fraction": 0.55,
                "unique_tokens_predicted": 24,
            },
            "test_metrics": {"bits_per_byte": 2.2},
            "overall_generation": {
                "mean_distinct_1": 0.9,
                "mean_repeated_word_trigram_rate": 0.0,
                "mean_keyword_hit_rate": 0.1,
            },
        }
    )
    assert collapsed["stable_and_non_collapsed"] is False
    assert healthy["stable_and_non_collapsed"] is True
    assert healthy["composite_score"] > collapsed["composite_score"]


def test_inference_engine_sha_verification_and_raw_mode(tmp_path: Path) -> None:
    ckpt = ROOT / "artifacts" / "runs" / "track03_p19_v1_continued" / "brainstine_step_000400.pt"
    tok_path = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
    engine = BrainstineInferenceEngine(checkpoint_path=ckpt, tokenizer_path=tok_path, device="cpu")
    ready = engine.get_readiness_report()
    assert ready["model_loaded"] is True
    assert ready["tokenizer_vocab_sha256"] == ready["checkpoint_tokenizer_sha256"]

    raw = engine.generate(
        "The Earth revolves around the",
        mode="raw",
        max_new_tokens=12,
        temperature=0.0,
        no_repeat_ngram_size=3,
    )
    assert len(raw["generated_token_ids"]) > 0

    wrong_tok = BrainstineTokenizer.train(["wrong small vocabulary text sample"], vocab_size=300, min_pair_freq=1)
    wrong_path = tmp_path / "wrong_tok.json"
    wrong_tok.save(wrong_path)
    with pytest.raises(InferenceEngineError):
        BrainstineInferenceEngine(checkpoint_path=ckpt, tokenizer_path=wrong_path, device="cpu")


def test_immutable_snapshots_and_protected_dirs_preserved() -> None:
    for snap in ("corpus_phase14", "corpus_phase16_v1", "corpus_phase18_v1", "corpus_phase19_v1"):
        with pytest.raises(ValueError):
            assert_safe_output_dir(ROOT / "data" / snap / "test_out")

    p18_manifest = ROOT / "data" / "corpus_phase18_v1" / "shards" / "manifest.json"
    p18_sha = hashlib.sha256(p18_manifest.read_bytes()).hexdigest()
    assert p18_sha == "3874b08c2473bb17abeb7892d126c9e1a588895d40188215ec1fedc72f24bbfe"
