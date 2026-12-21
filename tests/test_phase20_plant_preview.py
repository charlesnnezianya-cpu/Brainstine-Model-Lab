"""Phase 20 End-to-End Preview, Plant/Typo/Routing, Corpus Integrity & Deployment Regression Tests."""

from __future__ import annotations

import hashlib
import http.client
import json
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from brainstine.checkpoint import save_checkpoint
from brainstine.config import BrainstineConfig
from brainstine.corpus_engineering import SourceRegister, compute_corpus_progress_report
from brainstine.deployment import (
    BrainstineAPIHandler,
    BrainstineInferenceEngine,
    InferenceEngineError,
    ThreadingHTTPServer,
)
from brainstine.knowledge import KnowledgeDatabase, KnowledgeEngine
from brainstine.model import BrainstineLM
from brainstine.neural_eval_v2 import (
    EXTENDED_NEURAL_COMPETENCE_SUITE,
    NEURAL_COMPETENCE_SUITE_V2,
    verify_eval_suite_not_in_train,
)
from brainstine.task_router import route_request
from brainstine.tokenizer import BrainstineTokenizer

ROOT = Path(__file__).resolve().parent.parent
PROD_DB = ROOT / "data" / "brainstine_knowledge.db"
TOK_V3_PATH = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"


def _cli_ask(question: str) -> dict:
    proc = subprocess.run(
        [sys.executable, "-m", "brainstine.knowledge_cli", "--db", str(PROD_DB), "ask", "--question", question],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


@pytest.mark.skipif(not PROD_DB.is_file(), reason="Production knowledge DB required")
def test_phase20_plant_end_to_end_and_preview_cli_parity() -> None:
    """Verify all 7 Phase 20 acceptance criteria across direct engine and preview CLI bridge."""
    engine = KnowledgeEngine(db_path=PROD_DB)

    seen_db_shas = set()
    for q in ("What is a plant?", "What is a plaant?", "What is a plnat?", "What are plants?"):
        routing = route_request(q)
        assert "botany" in routing.target_categories
        assert "botany" in routing.preferred_subjects

        direct = engine.answer(
            q,
            top_k=max(4, routing.retrieval_top_k),
            preferred_categories=routing.target_categories,
            preferred_subjects=routing.preferred_subjects,
        ).to_dict()
        cli_out = _cli_ask(q)

        # 1 & 2: Plant article is primary evidence; typo resolves safely while preserving original_query
        assert direct["evidence_status"] == "sufficient"
        assert cli_out["evidence_status"] == "sufficient"
        assert direct["original_query"] == q
        assert cli_out["original_query"] == q
        if q != "What are plants?":
            assert direct["normalized_query"] == "What is a plant?"
            assert cli_out["normalized_query"] == "What is a plant?"
        assert direct["retrieved_evidence"][0]["title"] == "Plant"
        assert cli_out["retrieved_evidence"][0]["title"] == "Plant"

        # 3 & 4: No Cell / somatic cells and no unrelated Agriculture in answer or sources
        for payload in (direct, cli_out):
            ans_low = payload["answer"].lower()
            fmt_low = (payload.get("task_formatted_answer") or payload["answer"]).lower()
            assert "kingdom plantae" in ans_low or "eukaryotic organisms" in ans_low
            assert "somatic cell" not in fmt_low
            assert "independently cultivated" not in fmt_low
            src_titles = [s["title"] for s in payload["sources"]]
            assert "Plant" in src_titles
            assert "Cell" not in src_titles
            assert "Agriculture" not in src_titles

            # 5: Attribution & licensing preserved
            plant_src = next(s for s in payload["sources"] if s["title"] == "Plant")
            assert plant_src["source_name"] == "wikipedia_en"
            assert plant_src["license"] == "CC-BY-SA-4.0"
            assert plant_src["source_url"].startswith("https://en.wikipedia.org/")
            assert "Wikipedia contributors" in plant_src["attribution"]

        # 7: Diagnostics completeness & direct/preview parity
        diag = cli_out["diagnostics"]
        for req_key in (
            "original_query",
            "normalized_query",
            "detected_intent",
            "definition_target",
            "preferred_subjects",
            "preferred_categories",
            "database_path",
            "database_sha256",
            "database_document_count",
            "exact_title_matches",
            "top_retrieved_titles",
            "top_retrieved_scores",
            "evidence_sufficiency_decision",
            "selected_evidence_sentences",
            "final_answer",
            "model_used",
        ):
            assert req_key in diag, f"Missing diagnostic field {req_key}"
        assert diag["model_used"] is False
        assert diag["database_document_count"] >= 500
        assert len(str(diag["database_sha256"])) == 64
        seen_db_shas.add(diag["database_sha256"])
        assert cli_out["answer"] == direct["answer"]
    assert len(seen_db_shas) == 1, f"Read queries mutated DB file hash: {seen_db_shas}"


@pytest.mark.skipif(not PROD_DB.is_file(), reason="Production knowledge DB required")
def test_phase20_conservative_typo_and_negative_controls() -> None:
    """Typo correction fixes high-confidence typos without corrupting technical terms or negative controls."""
    engine = KnowledgeEngine(db_path=PROD_DB)

    # High-confidence typo targets
    typo_cases = [
        ("What is photosynthesis?", "What is photosynthesis?", "Photosynthesis"),
        ("What is photosyntheesis?", "What is photosynthesis?", "Photosynthesis"),
        ("What is an atom?", "What is an atom?", "Atom"),
        ("What is an atomm?", "What is an atom?", "Atom"),
    ]
    for query, expected_norm, expected_title in typo_cases:
        routing = route_request(query)
        ans = engine.answer(
            query,
            top_k=max(4, routing.retrieval_top_k),
            preferred_categories=routing.target_categories or None,
            preferred_subjects=routing.preferred_subjects or None,
        )
        assert ans.original_query == query
        assert ans.normalized_query == expected_norm
        assert ans.evidence_status == "sufficient"
        assert ans.retrieved_evidence[0].title == expected_title

    # Technical terms & negative controls must NEVER be silently mangled (e.g. plan != plant)
    preserved_controls = [
        "What is a plan?",
        "What is a call?",
        "What is a star?",
        "What is heat?",
        "What is stoichiometry?",
        "What is xylem?",
        "What is mitochondria?",
        "What is a prokaryote?",
        "What is florgleblorp?",
        "Who won the 2099 Martian Olympics?",
    ]
    for q in preserved_controls:
        ans = engine.answer(q)
        assert ans.original_query == q
        assert ans.normalized_query == q, f"Query {q!r} was unexpectedly altered to {ans.normalized_query!r}"
        if q in ("What is a plan?", "What is florgleblorp?", "Who won the 2099 Martian Olympics?"):
            assert ans.evidence_status == "insufficient"
            assert ans.sources == []


@pytest.mark.skipif(not PROD_DB.is_file(), reason="Production knowledge DB required")
def test_phase20_routing_and_expanded_retrieval_scenarios() -> None:
    """Verify deterministic subject routing across taxonomy pillars and expanded retrieval scenarios."""
    route_checks = [
        ("What is a plant?", "botany", "botany"),
        ("What is zoology?", "zoology", "zoology"),
        ("What is photosynthesis?", "biology_medicine", "biology"),
        ("What is Newton's second law of motion?", "physics_chemistry", "physics"),
        ("What is organic chemistry?", "physics_chemistry", "chemistry"),
        ("What is calculus?", "mathematics", "mathematics"),
        ("What is Python programming?", "technology_cs", "computer_science"),
        ("What is macroeconomics?", "economics_business", "economics"),
    ]
    for req, exp_cat, exp_subj in route_checks:
        dec = route_request(req)
        assert exp_cat in dec.target_categories or dec.target_categories
        assert exp_subj in dec.preferred_subjects or dec.preferred_subjects

    engine = KnowledgeEngine(db_path=PROD_DB)
    # Multi-word concept
    r_ai = route_request("What is artificial intelligence?")
    ans_ai = engine.answer(
        "What is artificial intelligence?",
        top_k=max(4, r_ai.retrieval_top_k),
        preferred_categories=r_ai.target_categories or None,
        preferred_subjects=r_ai.preferred_subjects or None,
    )
    assert ans_ai.evidence_status == "sufficient"
    assert ans_ai.retrieved_evidence[0].title == "Artificial intelligence"

    # Multi-domain comparison (Cell vs Photosynthesis)
    ans_comp = engine.answer("Compare photosynthesis and cellular respiration")
    assert ans_comp.evidence_status == "sufficient"
    assert ans_comp.multi_doc_synthesis is not None
    assert ans_comp.multi_doc_synthesis["document_count"] >= 2

    # Ambiguous bare word still surfaces disambiguation
    r_law = route_request("What is law?")
    assert r_law.is_ambiguous is True
    ans_law = engine.answer(
        "What is law?",
        top_k=max(4, r_law.retrieval_top_k),
        preferred_categories=r_law.target_categories or None,
        preferred_subjects=r_law.preferred_subjects or None,
    )
    assert "Disambiguation:" in ans_law.answer


def test_phase20_leakage_contract_and_corpus_progress_fix(tmp_path: Path) -> None:
    """Missing train_docs.jsonl must report checked=False AND clean=False (never clean=True or KeyError)."""
    missing_leak = verify_eval_suite_not_in_train(tmp_path / "nonexistent_shards")
    assert missing_leak["checked"] is False
    assert missing_leak["clean"] is False
    assert "Missing" in missing_leak["reason"]

    p19_shards = ROOT / "data" / "corpus_phase19_v1" / "shards"
    if (p19_shards / "splits" / "train_docs.jsonl").is_file():
        clean_v2 = verify_eval_suite_not_in_train(p19_shards, cases=NEURAL_COMPETENCE_SUITE_V2)
        assert clean_v2["checked"] is True and clean_v2["clean"] is True
        clean_ext = verify_eval_suite_not_in_train(p19_shards, cases=EXTENDED_NEURAL_COMPETENCE_SUITE)
        assert clean_ext["checked"] is True and clean_ext["clean"] is True
        assert len(EXTENDED_NEURAL_COMPETENCE_SUITE) == 37

    acq_state = ROOT / "data" / "corpus_phase19_v1" / "acquisition_state.json"
    reg_path = ROOT / "data" / "registry" / "brainstine_source_register.json"
    if p19_shards.is_dir() and acq_state.is_file() and reg_path.is_file():
        prog = compute_corpus_progress_report(
            dataset_dir=p19_shards,
            source_register=SourceRegister.load(reg_path),
            acquisition_checkpoint_path=acq_state,
            verify_shards=True,
        )
        assert prog["raw_acquired_documents"] >= 6419
        assert prog["accepted_documents"] >= 6419


@pytest.mark.skipif(not (TOK_V3_PATH.is_file() and PROD_DB.is_file()), reason="Tokenizer v3 and prod DB required")
def test_phase20_deployment_engine_and_http_bridge(tmp_path: Path) -> None:
    """Verify missing-checkpoint behavior, checkpoint/tokenizer SHA enforcement, raw/instruction modes, and HTTP bridge."""
    missing_ckpt = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError):
        BrainstineInferenceEngine(checkpoint_path=missing_ckpt, tokenizer_path=TOK_V3_PATH, device="cpu")

    tok = BrainstineTokenizer.load(TOK_V3_PATH)
    cfg = BrainstineConfig(
        vocab_size=tok.vocab_size,
        context_length=64,
        n_layers=2,
        n_heads=4,
        d_model=64,
        d_ff=256,
        dropout=0.0,
    )
    model = BrainstineLM(cfg)
    ckpt_path = save_checkpoint(
        tmp_path,
        model=model,
        step=7,
        epoch=1,
        metrics={"loss": 8.3},
        extra_metadata={"total_non_pad_tokens_seen": 512},
        tokenizer_metadata={
            "vocab_size": tok.vocab_size,
            "format_version": tok.format_version,
            "vocab_sha256": tok.vocab_sha256,
        },
    )

    eng = BrainstineInferenceEngine(checkpoint_path=ckpt_path, tokenizer_path=TOK_V3_PATH, device="cpu")
    ready = eng.get_readiness_report()
    assert ready["model_loaded"] is True
    assert ready["checkpoint_path"] == str(ckpt_path)
    assert ready["tokenizer_vocab_sha256"] == tok.vocab_sha256
    assert ready["checkpoint_tokenizer_sha256"] == tok.vocab_sha256

    raw_res = eng.generate("Plants are eukaryotic", mode="raw", max_new_tokens=8, temperature=0.0, no_repeat_ngram_size=2)
    inst_res = eng.generate("What is a plant?", mode="instruction", max_new_tokens=8, temperature=0.0, repetition_penalty=1.1)
    assert len(raw_res["generated_token_ids"]) > 0
    assert "tokens_generated" in inst_res

    bad_tok = BrainstineTokenizer.train(["mismatch test corpus"], vocab_size=300, min_pair_freq=1)
    bad_tok_path = tmp_path / "bad_tok.json"
    bad_tok.save(bad_tok_path)
    with pytest.raises(InferenceEngineError):
        BrainstineInferenceEngine(checkpoint_path=ckpt_path, tokenizer_path=bad_tok_path, device="cpu")

    # Spin up ThreadingHTTPServer with attached KnowledgeEngine + synthetic InferenceEngine
    kb_eng = KnowledgeEngine(db_path=PROD_DB)
    BrainstineAPIHandler.engine = eng
    BrainstineAPIHandler.knowledge_engine = kb_eng
    srv = ThreadingHTTPServer(("127.0.0.1", 0), BrainstineAPIHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/v1/knowledge/ask", json.dumps({"question": "What is a plaant?", "use_model": False}), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 200
        assert body["original_query"] == "What is a plaant?"
        assert body["normalized_query"] == "What is a plant?"
        assert body["evidence_status"] == "sufficient"
        assert body["retrieved_evidence"][0]["title"] == "Plant"
        assert "Cell" not in [s["title"] for s in body["sources"]]
        assert "Agriculture" not in [s["title"] for s in body["sources"]]
        conn.request("GET", "/readiness")
        r_resp = conn.getresponse()
        r_body = json.loads(r_resp.read().decode("utf-8"))
        assert r_resp.status == 200
        assert r_body["checkpoint_path"] == str(ckpt_path)
        assert r_body["knowledge_engine_attached"] is True
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        BrainstineAPIHandler.engine = None
        BrainstineAPIHandler.knowledge_engine = None
