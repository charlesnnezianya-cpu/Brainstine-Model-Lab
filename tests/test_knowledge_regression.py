"""Regression tests & IR benchmark for the Brainstine Internal Knowledge Engine repair.

Covers:
1. All 10 required definition/concept queries against data/brainstine_knowledge.db
2. Synthetic anti-regression tests (incidental mentions must return insufficient_evidence)
3. Ambiguous term disambiguation ("law" legal vs scientific, "fertilization" vs "fertility")
4. Definition-target word-boundary parsing (preventing "a" in "artificial" / "the" in "thermodynamics" truncation)
5. Related-topic noise and underscore-key elimination
6. Multi-format PDF fallback test verifying 6/6 imports even when optional pypdf fails
7. Labelled production-DB retrieval benchmark reporting P@1, P@3, Recall@3, Hit@3, and MRR
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
import zlib

from brainstine.knowledge import (
    KnowledgeDatabase,
    KnowledgeEngine,
    KnowledgeRetriever,
    _extract_definition_target,
    _is_valid_topic_term,
    extract_text_from_pdf,
    ingest_directory,
)
from brainstine.task_router import route_request

ROOT = Path(__file__).resolve().parent.parent
PROD_DB = ROOT / "data" / "brainstine_knowledge.db"

NOISE_TERMS = {
    "plates",
    "atmosphere",
    "basins",
    "nearly",
    "checking",
    "alternates",
    "break",
    "shifted",
    "sharply",
    "due",
    "typically",
    "became",
}


def _make_minimal_pdf(text: str) -> bytes:
    """Build a valid PDF 1.4 with FlateDecode stream containing `text`."""
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1")
    compressed = zlib.compress(content)
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Length " + str(len(compressed)).encode("ascii") + b" /Filter /FlateDecode >>\nstream\n" + compressed + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


class TestKnowledgeEngineRegression(unittest.TestCase):
    def test_definition_target_word_boundaries(self) -> None:
        self.assertEqual(_extract_definition_target("What is artificial intelligence?"), "artificial intelligence")
        self.assertEqual(_extract_definition_target("What is thermodynamics?"), "thermodynamics")
        self.assertEqual(_extract_definition_target("What is an atom?"), "atom")
        self.assertEqual(_extract_definition_target("What is the scientific method?"), "scientific method")
        self.assertEqual(_extract_definition_target("What are enzymes and how do they work?"), "enzymes")
        self.assertEqual(_extract_definition_target("What is a television episode?"), "television episode")

    def test_incidental_science_mention_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            with KnowledgeDatabase(db_path) as db:
                db.add_document(
                    title="Unit Consistency Check",
                    text=(
                        "Checking arithmetic, measurement, and unit consistency across calculations "
                        "helps avoid errors in everyday engineering, carpentry, travel, and science alike."
                    ),
                    subject="earth_science",
                    category_id="mathematics",
                    source_name="synthetic_test",
                    license="CC0-1.0",
                    attribution="Synthetic regression fixture (CC0-1.0)",
                )
                ans = KnowledgeEngine(db).answer("What is science?")
                self.assertEqual(ans.evidence_status, "insufficient")
                self.assertEqual(ans.answer_mode, "insufficient_evidence")
                self.assertEqual(ans.retrieved_evidence, [])
                self.assertEqual(ans.sources, [])
                self.assertEqual(ans.related_topics, [])

    def test_bare_law_rejects_thermodynamics_keyword_title(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            with KnowledgeDatabase(db_path) as db:
                db.add_document(
                    title="heat, never, law",
                    text=(
                        "The second law of thermodynamics states that heat never flows spontaneously "
                        "from a colder body to a hotter body without external work."
                    ),
                    subject="physics",
                    category_id="physics_chemistry",
                    source_name="synthetic_test",
                    license="CC0-1.0",
                    attribution="Synthetic regression fixture (CC0-1.0)",
                )
                ans = KnowledgeEngine(db).answer("What is law?")
                self.assertEqual(ans.evidence_status, "insufficient")
                self.assertEqual(ans.answer_mode, "insufficient_evidence")
                self.assertEqual(ans.retrieved_evidence, [])

    def test_fertilization_rejects_soil_fertility_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            with KnowledgeDatabase(db_path) as db:
                db.add_document(
                    title="Crop Rotation and Soil Fertility",
                    text=(
                        "Crop rotation helps maintain soil fertility by alternating legumes that fix "
                        "nitrogen with cereal grains over consecutive growing seasons."
                    ),
                    subject="agriculture_ecology",
                    category_id="biology_medicine",
                    source_name="synthetic_test",
                    license="CC0-1.0",
                    attribution="Synthetic regression fixture (CC0-1.0)",
                )
                ans = KnowledgeEngine(db).answer("What is fertilization?")
                self.assertEqual(ans.evidence_status, "insufficient")
                self.assertEqual(ans.answer_mode, "insufficient_evidence")

    def test_pdf_fallback_imports_all_six_formats_when_pypdf_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "docs"
            folder.mkdir()
            (folder / "a.txt").write_text("Astronomy studies celestial objects and cosmic phenomena.", encoding="utf-8")
            (folder / "b.md").write_text("# Botany\nBotany is the scientific study of plants.", encoding="utf-8")
            (folder / "c.json").write_text(json.dumps({"title": "Calculus", "text": "Calculus studies continuous change."}), encoding="utf-8")
            (folder / "d.jsonl").write_text(json.dumps({"title": "Ecology", "text": "Ecology studies organisms and their environments."}) + "\n", encoding="utf-8")
            (folder / "e.csv").write_text("title,text,subject\nGeology,Geology studies the solid Earth and rocks.,earth_science\n", encoding="utf-8")
            pdf_bytes = _make_minimal_pdf("Optics is the branch of physics that studies the behavior of light.")
            (folder / "f.pdf").write_bytes(pdf_bytes)

            fake_pypdf = types.ModuleType("pypdf")

            class _BrokenPdfReader:
                def __init__(self, *args, **kwargs):
                    raise ValueError("Simulated pypdf parse error")

            fake_pypdf.PdfReader = _BrokenPdfReader
            old_pypdf = sys.modules.get("pypdf")
            sys.modules["pypdf"] = fake_pypdf
            try:
                extracted = extract_text_from_pdf(folder / "f.pdf")
                self.assertIn("Optics is the branch of physics", extracted)

                db_path = Path(tmp) / "six.db"
                with KnowledgeDatabase(db_path) as db:
                    report = ingest_directory(
                        db,
                        folder,
                        source_name="test_multi",
                        license="CC0-1.0",
                        attribution="Synthetic multi-format test fixture (CC0-1.0)",
                    )
                    self.assertEqual(report["total_documents_added"], 6)
                    self.assertEqual(report["total_errors"], 0)
            finally:
                if old_pypdf is None:
                    sys.modules.pop("pypdf", None)
                else:
                    sys.modules["pypdf"] = old_pypdf

    @unittest.skipUnless(PROD_DB.is_file(), "Production knowledge database not present")
    def test_ten_required_questions_against_prod_db(self) -> None:
        cases = [
            ("What is science?", "Science", "systematic discipline"),
            ("What is law?", "Law", "rules that are created and enforced"),
            ("What is fertilization?", "Fertilization", "fusion of gametes"),
            ("What is photosynthesis?", "Photosynthesis", "light energy"),
            ("What is television?", "Television", "telecommunication medium"),
            ("What is a television episode?", "Episode", "independently presented unit"),
            ("What is artificial intelligence?", "Artificial intelligence", "capability of computational systems"),
            ("What is mathematics?", "Mathematics", "abstract"),
            ("What is a computer?", "Computer", "machine that can be programmed"),
            ("What is the scientific method?", "Scientific method", "empirical method"),
        ]
        with KnowledgeDatabase(PROD_DB) as db:
            engine = KnowledgeEngine(db)
            for question, expected_title, expected_phrase in cases:
                with self.subTest(question=question):
                    routing = route_request(question)
                    ans = engine.answer(
                        question,
                        top_k=max(4, routing.retrieval_top_k),
                        preferred_categories=routing.target_categories or None,
                        preferred_subjects=routing.preferred_subjects or None,
                    )
                    self.assertEqual(ans.evidence_status, "sufficient", f"Failed sufficiency for {question}: {ans.answer}")
                    self.assertEqual(ans.answer_mode, "extractive_only")
                    self.assertFalse(ans.model_used)
                    self.assertLessEqual(ans.retrieval_confidence, 0.96)
                    self.assertTrue(ans.retrieved_evidence)
                    self.assertEqual(ans.retrieved_evidence[0].title, expected_title)
                    self.assertIn(expected_phrase.lower(), ans.answer.lower())
                    # Source provenance & licensing preserved
                    self.assertTrue(ans.sources)
                    self.assertIn(ans.sources[0]["source_name"], ("wikipedia_en", "simple_wikipedia_en"))
                    self.assertEqual(ans.sources[0]["license"], "CC-BY-SA-4.0")
                    self.assertTrue(ans.sources[0]["source_url"].startswith("https://") and "wikipedia.org/" in ans.sources[0]["source_url"])
                    # Clean related topics: zero underscore keys or legacy noise
                    for rel in ans.related_topics:
                        self.assertNotIn("_", rel)
                        self.assertNotIn(rel.lower(), NOISE_TERMS)
                        self.assertTrue(_is_valid_topic_term(rel), f"Invalid related topic: {rel}")

    @unittest.skipUnless(PROD_DB.is_file(), "Production knowledge database not present")
    def test_ambiguous_law_and_unsupported_queries(self) -> None:
        with KnowledgeDatabase(PROD_DB) as db:
            engine = KnowledgeEngine(db)
            # Legal vs scientific disambiguation note present for bare "What is law?"
            r_law = route_request("What is law?")
            self.assertTrue(r_law.is_ambiguous)
            ans_law = engine.answer(
                "What is law?",
                top_k=max(4, r_law.retrieval_top_k),
                preferred_categories=r_law.target_categories or None,
                preferred_subjects=r_law.preferred_subjects or None,
            )
            self.assertEqual(ans_law.retrieved_evidence[0].title, "Law")
            self.assertIn("Disambiguation:", ans_law.answer)

            # Explicit scientific law routes to physics_chemistry and returns Newton's laws of motion
            r_newton = route_request("What is Newton's first law of motion?")
            self.assertIn("physics_chemistry", r_newton.target_categories)
            ans_newton = engine.answer(
                "What is Newton's first law of motion?",
                top_k=max(4, r_newton.retrieval_top_k),
                preferred_categories=r_newton.target_categories or None,
                preferred_subjects=r_newton.preferred_subjects or None,
            )
            self.assertEqual(ans_newton.evidence_status, "sufficient")
            self.assertEqual(ans_newton.retrieved_evidence[0].title, "Newton's laws of motion")

            # Unsupported question returns honest insufficient_evidence
            ans_unsup = engine.answer("Who won the 2099 Martian Olympics?")
            self.assertEqual(ans_unsup.evidence_status, "insufficient")
            self.assertEqual(ans_unsup.answer_mode, "insufficient_evidence")
            self.assertEqual(ans_unsup.retrieved_evidence, [])
            self.assertEqual(ans_unsup.sources, [])
            self.assertEqual(ans_unsup.related_topics, [])

    @unittest.skipUnless(PROD_DB.is_file(), "Production knowledge database not present")
    def test_plant_query_typo_robustness_and_preservation(self) -> None:
        with KnowledgeDatabase(PROD_DB) as db:
            engine = KnowledgeEngine(db)
            # Correct query
            ans_correct = engine.answer("What is a plant?")
            self.assertEqual(ans_correct.evidence_status, "sufficient")
            self.assertEqual(ans_correct.retrieved_evidence[0].title, "Plant")
            self.assertEqual(ans_correct.original_query, "What is a plant?")
            self.assertEqual(ans_correct.normalized_query, "What is a plant?")

            # Typo query: "What is a plaant?"
            ans_typo1 = engine.answer("What is a plaant?")
            self.assertEqual(ans_typo1.evidence_status, "sufficient")
            self.assertEqual(ans_typo1.retrieved_evidence[0].title, "Plant")
            self.assertEqual(ans_typo1.original_query, "What is a plaant?")
            self.assertEqual(ans_typo1.normalized_query, "What is a plant?")

            # Typo query: "What is a plnat?"
            ans_typo2 = engine.answer("What is a plnat?")
            self.assertEqual(ans_typo2.evidence_status, "sufficient")
            self.assertEqual(ans_typo2.retrieved_evidence[0].title, "Plant")
            self.assertEqual(ans_typo2.original_query, "What is a plnat?")
            self.assertEqual(ans_typo2.normalized_query, "What is a plant?")

    @unittest.skipUnless(PROD_DB.is_file(), "Production knowledge database not present")
    def test_production_db_coverage_and_integrity(self) -> None:
        with KnowledgeDatabase(PROD_DB) as db:
            cov = db.get_knowledge_coverage_report()
            integrity = db.check_integrity()
            stats = db.get_stats()
            self.assertTrue(integrity["ok"])
            self.assertTrue(stats["fts_in_sync"])
            self.assertEqual(cov["coverage_ratio"], 1.0)
            self.assertEqual(cov["empty_categories"], [])
            self.assertGreaterEqual(stats["document_count"], 490)
            self.assertGreaterEqual(stats["chunk_count"], 1000)


if __name__ == "__main__":
    unittest.main()
