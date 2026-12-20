"""Phase 18 permanent regression tests:
- Plant question definition fix & false-positive rejection
- Multi-intent classification & dual-subject comparison retrieval
- Domain-aware corpus management (retrieval DB strictly separate from neural train tokens)
- 15-domain layered benchmark separation
- Immutable Phase 14/16/17/18 snapshot & checkpoint integrity
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brainstine.checkpoint import verify_checkpoint_integrity
from brainstine.dataset import compute_file_sha256
from brainstine.domain_registry import (
    ALL_CANONICAL_SUBJECTS,
    KNOWLEDGE_TAXONOMY_P18,
    build_domain_coverage_report,
)
from brainstine.intelligence_bench_v2 import (
    DOMAINS_15,
    NEURAL_15DOMAIN_PROMPTS,
    RETRIEVAL_15DOMAIN_CASES,
    evaluate_retrieval_layer_15domains,
    evaluate_symbolic_layer_15domains,
)
from brainstine.knowledge import (
    KnowledgeDatabase,
    KnowledgeEngine,
    _sentence_is_definitional,
    classify_query_intent,
)
from brainstine.task_router import route_request

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_KB = REPO_ROOT / "data" / "brainstine_knowledge.db"


def test_definition_detector_rejects_somatic_cell_plant_false_positives() -> None:
    bad_sentences = [
        "The diploid cells that make up the body of an animal or plant are known as somatic cells, which excludes the haploid gametes.",
        "Multicellular eukaryotes include animals, plants, some species of fungi, and some species of algae.",
        "Eukaryotic cells contain other membrane-bound organelles such as mitochondria, which provide energy for cell functions, and chloroplasts, in plants that create sugars by photosynthesis.",
        "Viruses are often transmitted from plant to plant by insects that feed on plant sap.",
    ]
    for s in bad_sentences:
        ok, score = _sentence_is_definitional(s, "plant")
        assert not ok, f"False positive definition match (score={score}) on: {s}"

    good_sentences = [
        "Plants are the eukaryotic organisms that constitute the kingdom Plantae.",
        "A plant is a multicellular photosynthetic eukaryote in the kingdom Plantae.",
        "Botany is the branch of biology that studies plants.",
    ]
    assert _sentence_is_definitional(good_sentences[0], "plant")[0] is True
    assert _sentence_is_definitional(good_sentences[1], "plant")[0] is True
    assert _sentence_is_definitional(good_sentences[2], "botany")[0] is True


def test_plant_question_abstains_honestly_without_plant_doc(tmp_path: Path) -> None:
    db_path = tmp_path / "cell_only.db"
    with KnowledgeDatabase(db_path) as db:
        db.add_document(
            title="Cell",
            text=(
                "The diploid cells that make up the body of an animal or plant are known as somatic cells, "
                "which excludes the haploid gametes. Multicellular eukaryotes include animals, plants, some "
                "species of fungi, and some species of algae. Eukaryotic cells contain mitochondria and "
                "chloroplasts, in plants that create sugars by photosynthesis."
            ),
            subject="biology",
            source_name="test_fixture",
            license="CC0-1.0",
            attribution="Regression fixture (CC0-1.0)",
        )
        ans = KnowledgeEngine(db).answer("What is a plant?")
        assert ans.evidence_status == "insufficient"
        assert ans.answer_mode == "insufficient_evidence"
        assert ans.retrieved_evidence == []
        assert "somatic cells" not in ans.answer.lower()


@pytest.mark.skipif(not PROD_KB.is_file(), reason="Production KB not present")
def test_plant_and_multidomain_qa_regression_prod_kb() -> None:
    assert classify_query_intent("What is a plant?") == "definition"
    assert classify_query_intent("Compare photosynthesis and cellular respiration") == "comparison"
    assert classify_query_intent("What is the difference between mitosis and meiosis?") == "comparison"
    assert classify_query_intent("Explain how gravity works") == "explanation"
    assert classify_query_intent("Why do plants need sunlight?") == "causal"
    assert classify_query_intent("How to budget personal finance?") == "procedural"
    assert classify_query_intent("Summarize the water cycle") == "summary"

    with KnowledgeDatabase(PROD_KB) as db:
        eng = KnowledgeEngine(db)

        # Primary product failure fix: "What is a plant?"
        ans_plant = eng.answer("What is a plant?")
        assert ans_plant.evidence_status == "sufficient"
        assert ans_plant.retrieved_evidence[0].title == "Plant"
        assert "eukaryotic" in ans_plant.answer.lower()
        assert "somatic cells" not in ans_plant.answer.lower()
        assert ans_plant.sources[0]["source_name"] == "wikipedia_en"
        assert ans_plant.sources[0]["license"] == "CC-BY-SA-4.0"

        # Multi-domain definitions
        for q, expected_title in (
            ("What is an animal?", "Animal"),
            ("What is a fungus?", "Fungus"),
            ("What is accounting?", "Accounting"),
            ("What is software architecture?", "Software architecture"),
            ("What is psychology?", "Psychology"),
            ("What is digital literacy?", "Digital literacy"),
        ):
            r = route_request(q)
            ans = eng.answer(q, top_k=max(4, r.retrieval_top_k), preferred_categories=r.target_categories or None)
            assert ans.evidence_status == "sufficient", f"Failed {q}: {ans.answer}"
            assert ans.retrieved_evidence[0].title == expected_title

        # Dual-subject comparison retrieval
        comp = eng.answer("What is the difference between mitosis and meiosis?")
        assert comp.evidence_status == "sufficient"
        assert comp.retrieval_config["query_intent"] == "comparison"
        assert "[Mitosis]" in comp.answer and "[Meiosis]" in comp.answer

        # Honest abstention
        unsup = eng.answer("Who won the 2099 Martian Olympics?")
        assert unsup.evidence_status == "insufficient"
        assert unsup.retrieved_evidence == []


def test_domain_registry_separates_retrieval_from_neural_training() -> None:
    assert len(KNOWLEDGE_TAXONOMY_P18) == 6
    assert len(ALL_CANONICAL_SUBJECTS) == 49
    rep = build_domain_coverage_report(
        training_snapshot_dir=REPO_ROOT / "data" / "corpus_phase18_v1",
        retrieval_db_path=PROD_KB,
    )
    assert rep["neural_training_snapshot"]["verified_unique_train_tokens"] == 3520661
    assert rep["neural_covered_subject_count"] >= 48
    assert rep["unlicensed_neural_records"] == []
    assert rep["retrieval_knowledge_db"]["document_count"] >= 530
    assert "NOT counted toward neural training tokens" in rep["retrieval_knowledge_db"]["note"]


def test_15domain_benchmark_separation_and_saved_artifacts() -> None:
    assert len(DOMAINS_15) == 15
    assert {p.domain for p in NEURAL_15DOMAIN_PROMPTS} == set(DOMAINS_15)
    assert {c.domain for c in RETRIEVAL_15DOMAIN_CASES} == set(DOMAINS_15)

    sym = evaluate_symbolic_layer_15domains()
    assert sym["passed"] == 15 and sym["total"] == 15

    ret = evaluate_retrieval_layer_15domains(PROD_KB)
    assert ret["total"] == 15 and ret["passed"] >= 14

    bench_path = REPO_ROOT / "artifacts" / "evals" / "phase18_15domain_benchmark.json"
    assert bench_path.is_file()
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    assert "neural_only" in data and "retrieval_assisted" in data and "deterministic_symbolic" in data
    assert data["neural_only"]["layer"].startswith("neural_only")
    assert data["retrieval_assisted"]["layer"].startswith("retrieval_assisted")
    assert data["deterministic_symbolic"]["layer"].startswith("deterministic_symbolic")


def test_immutable_snapshots_and_checkpoints_preserved() -> None:
    expected = {
        "data/corpus_phase14/shards/manifest.json": "a7c70480c04eefff821928fe76302d2df1db02ec2ce17b218ea626fa23137efd",
        "data/corpus_phase16_v1/shards/manifest.json": "0563b727fe51130ee7c393bedcd7fbd90da5ef812225e63284b9f7ad8d4c227d",
        "artifacts/runs/track02_p16_v1/brainstine_step_000064.pt": "25f8efc66f7ec36db91e93eeed4a229f649a82c309fb04d09bf61c3154bdac06",
        "artifacts/runs/track02_p17_v3_continued/brainstine_step_000224.pt": "33269efba6d867779c105c876d458703aee0721c4651cb42cb52852bc8a14e26",
        "data/corpus_phase18_v1/shards/manifest.json": "3874b08c2473bb17abeb7892d126c9e1a588895d40188215ec1fedc72f24bbfe",
        "artifacts/runs/track02_p18_v3_continued/brainstine_step_000448.pt": "92b442210623d28361c908eb123630e1fd389a745acb4e2d1d130033fd5744b2",
    }
    for rel, sha in expected.items():
        assert compute_file_sha256(REPO_ROOT / rel) == sha, f"SHA mismatch for {rel}"

    info448 = verify_checkpoint_integrity(REPO_ROOT / "artifacts" / "runs" / "track02_p18_v3_continued" / "brainstine_step_000448.pt")
    assert info448["valid"] is True
    assert info448["step"] == 448
    assert info448["total_tokens_seen"] == 458752
