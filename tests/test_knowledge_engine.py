"""Comprehensive test suite for Brainstine's self-contained Internal Knowledge Engine.

Uses Python's standard `unittest` module so it executes cleanly with both:
- `python3 -m unittest tests/test_knowledge_engine.py -v`
- `pytest -v tests/test_knowledge_engine.py`

Covers database persistence, multi-format ingestion (TXT, MD, JSON, JSONL, CSV, PDF),
license enforcement, FTS5 BM25 + TF-IDF ranking, Precision@K/Recall@K/MRR evaluation
on the real repository CC0 corpus, document isolation, duplicate detection, updates,
deletes, conflict detection, model output gating & extractive fallback, integrity checks,
backup/restore recovery, and CLI commands.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zlib

from brainstine.knowledge import (
    DuplicateDocumentError,
    KnowledgeDatabase,
    KnowledgeEngine,
    KnowledgeIngestionError,
    KnowledgeLicenseError,
    KnowledgeRetriever,
    assess_generated_answer,
    chunk_text,
    classify_subject,
    detect_evidence_conflicts,
    evaluate_retrieval,
    ingest_directory,
    ingest_file,
    resolve_knowledge_db_path,
)


def _build_minimal_pdf(text_lines: list[str], compress: bool = True) -> bytes:
    """Create a valid PDF 1.4 text-based file with xref/trailer using pure Python stdlib."""
    ops = ["BT", "/F1 12 Tf", "72 720 Td"]
    for i, line in enumerate(text_lines):
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if i > 0:
            ops.append("0 -16 Td")
        ops.append(f"({escaped}) Tj")
    ops.append("ET")
    stream_raw = "\n".join(ops).encode("latin-1")
    if compress:
        stream_data = zlib.compress(stream_raw)
        stream_dict = f"<< /Length {len(stream_data)} /Filter /FlateDecode >>"
    else:
        stream_data = stream_raw
        stream_dict = f"<< /Length {len(stream_data)} >>"

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>\nendobj\n",
        f"4 0 obj\n{stream_dict}\nstream\n".encode("ascii") + stream_data + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(buf)


class TestInternalKnowledgeEngine(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "knowledge.sqlite3"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_persistence_across_restart_and_integrity(self) -> None:
        with KnowledgeDatabase(self.db_path) as db:
            doc, status = db.add_document(
                "Photosynthesis allows green plants to convert sunlight, water, and carbon dioxide "
                "into glucose and oxygen inside chloroplasts using chlorophyll pigments.",
                title="Photosynthesis Basics",
                source_name="edu_bio",
                license="CC0-1.0",
                attribution="Brainstine Open Science Notes",
                source_url="https://example.org/bio/photosynthesis",
                subject="biology",
            )
            self.assertEqual(status, "added")
            assert doc is not None
            saved_id = doc.doc_id

        # Reopen fresh database handle simulating application restart
        with KnowledgeDatabase(self.db_path) as db2:
            fetched = db2.get_document(saved_id)
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertEqual(fetched.title, "Photosynthesis Basics")
            self.assertEqual(fetched.subject, "biology")
            self.assertEqual(fetched.license, "CC0-1.0")
            self.assertEqual(fetched.attribution, "Brainstine Open Science Notes")

            integrity = db2.check_integrity()
            self.assertTrue(integrity["ok"])
            self.assertEqual(integrity["sqlite_integrity"], ["ok"])
            self.assertEqual(integrity["orphan_fts_rows"], 0)
            self.assertEqual(integrity["missing_fts_rows"], 0)

            hits = KnowledgeRetriever(db2).search("how do chloroplasts convert sunlight into glucose?")
            self.assertGreaterEqual(len(hits), 1)
            self.assertEqual(hits[0].doc_id, saved_id)
            self.assertEqual(hits[0].source_name, "edu_bio")

    def test_license_and_provenance_enforcement(self) -> None:
        with KnowledgeDatabase(self.db_path) as db:
            with self.assertRaises(KnowledgeLicenseError):
                db.add_document(
                    "Some copyrighted text that should never enter the knowledge base.",
                    source_name="bad_src",
                    license="All Rights Reserved",
                    attribution="Unknown",
                )
            with self.assertRaises(KnowledgeLicenseError):
                db.add_document(
                    "Missing license text that should be rejected immediately.",
                    source_name="bad_src",
                    license="",
                    attribution="Author",
                )
            with self.assertRaises(KnowledgeLicenseError):
                db.add_document(
                    "Missing attribution text that should be rejected immediately.",
                    source_name="bad_src",
                    license="CC0-1.0",
                    attribution="   ",
                )

    def test_duplicate_detection_exact_and_near(self) -> None:
        base_text = (
            "Newton's first law of motion states that an object at rest stays at rest "
            "and an object in motion continues moving at constant velocity unless acted "
            "upon by an unbalanced external force. This fundamental property is known as inertia."
        )
        near_text = (
            "Newton's first law of motion states that an object at rest stays at rest "
            "and an object in motion continues moving at constant velocity unless acted "
            "upon by an unbalanced external force. This fundamental property is called inertia."
        )
        with KnowledgeDatabase(self.db_path) as db:
            _, s1 = db.add_document(
                base_text,
                title="Inertia",
                source_name="physics_src",
                license="CC0-1.0",
                attribution="Open Physics",
            )
            self.assertEqual(s1, "added")

            # Exact duplicate (case/whitespace variation)
            with self.assertRaises(DuplicateDocumentError):
                db.add_document(
                    "  " + base_text.upper() + "  ",
                    source_name="physics_src",
                    license="CC0-1.0",
                    attribution="Open Physics",
                )

            doc_skip, s_skip = db.add_document(
                base_text,
                source_name="physics_src",
                license="CC0-1.0",
                attribution="Open Physics",
                skip_duplicates=True,
            )
            self.assertIsNone(doc_skip)
            self.assertEqual(s_skip, "skipped_exact_duplicate")

            # Near-duplicate detection
            doc_near, s_near = db.add_document(
                near_text,
                source_name="physics_src",
                license="CC0-1.0",
                attribution="Open Physics",
                skip_duplicates=True,
                near_duplicate_threshold=0.80,
            )
            self.assertIsNone(doc_near)
            self.assertEqual(s_near, "skipped_near_duplicate")

    def test_update_and_delete_document_syncs_fts(self) -> None:
        with KnowledgeDatabase(self.db_path) as db:
            doc, _ = db.add_document(
                "Mitochondria are organelles that synthesize adenosine triphosphate for cells.",
                title="Mitochondria",
                source_name="bio",
                license="CC0-1.0",
                attribution="Open Bio",
            )
            assert doc is not None

            updated = db.update_document(
                doc.doc_id,
                text="Ribosomes assemble amino acids into polypeptide chains during protein translation.",
                title="Ribosomes",
                topic="protein synthesis",
            )
            self.assertEqual(updated.title, "Ribosomes")

            ret = KnowledgeRetriever(db)
            self.assertEqual(len(ret.search("mitochondria adenosine")), 0)
            new_hits = ret.search("ribosomes protein translation")
            self.assertEqual(len(new_hits), 1)
            self.assertEqual(new_hits[0].doc_id, doc.doc_id)

            deleted = db.delete_document(doc.doc_id)
            self.assertTrue(deleted)
            self.assertEqual(len(ret.search("ribosomes")), 0)
            self.assertTrue(db.check_integrity()["ok"])
            self.assertEqual(db.get_stats()["document_count"], 0)
            self.assertEqual(db.get_stats()["fts_row_count"], 0)

    def test_multi_format_ingestion_txt_md_json_jsonl_csv_pdf(self) -> None:
        docs_dir = self.tmp_dir / "imports"
        docs_dir.mkdir()

        # TXT
        (docs_dir / "law_basics.txt").write_text(
            "Law is a system of rules created and enforced through social or governmental institutions "
            "to regulate behavior, protect rights, and resolve disputes peacefully in court.",
            encoding="utf-8",
        )
        # Markdown with section headings
        (docs_dir / "computing.md").write_text(
            "# Introduction to Computers\n\n"
            "## Hardware\n"
            "A computer processes binary data using a central processing unit, memory, and storage devices.\n\n"
            "## Software\n"
            "Operating systems coordinate hardware resources and run application programs reliably.\n",
            encoding="utf-8",
        )
        # JSON array
        (docs_dir / "grammar.json").write_text(
            json.dumps([
                {
                    "title": "Nouns and Verbs",
                    "subject": "language",
                    "text": "A noun names a person, place, thing, or idea, whereas a verb expresses an action or state of being.",
                }
            ]),
            encoding="utf-8",
        )
        # JSONL
        (docs_dir / "fertilization.jsonl").write_text(
            json.dumps({
                "title": "Biological Fertilization",
                "domain": "biology",
                "text": "Fertilization is the fusion of a sperm gamete and an egg cell to form a diploid zygote.",
            }) + "\n",
            encoding="utf-8",
        )
        # CSV
        with (docs_dir / "economics.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["title", "subject", "text"])
            writer.writeheader()
            writer.writerow({
                "title": "Supply and Demand",
                "subject": "economics",
                "text": "Market equilibrium occurs when the quantity demanded equals the quantity supplied at a given price.",
            })
        # PDF (FlateDecode compressed text stream)
        pdf_path = docs_dir / "gravity_note.pdf"
        pdf_path.write_bytes(
            _build_minimal_pdf([
                "Universal gravitation describes the attractive force between any two objects with mass.",
                "Gravitational force grows stronger with larger mass and weaker as distance increases.",
            ], compress=True)
        )

        # Corrupt / fake PDF should fail clearly
        bad_pdf = self.tmp_dir / "not_a_pdf.pdf"
        bad_pdf.write_bytes(b"plain text disguised as pdf")

        with KnowledgeDatabase(self.db_path) as db:
            rep = ingest_directory(
                db,
                docs_dir,
                source_name="multi_format_suite",
                license="CC0-1.0",
                attribution="Test Fixtures (CC0)",
            )
            self.assertEqual(rep["files_discovered"], 6)
            self.assertEqual(rep["total_documents_added"], 6)
            self.assertEqual(rep["total_errors"], 0)

            with self.assertRaises(KnowledgeIngestionError):
                ingest_file(
                    db,
                    bad_pdf,
                    source_name="bad",
                    license="CC0-1.0",
                    attribution="Test",
                )

            ret = KnowledgeRetriever(db)
            self.assertIn("zygote", ret.search("What is fertilization?")[0].text.lower())
            self.assertIn("institutions", ret.search("What is law?")[0].text.lower())
            self.assertIn("central processing unit", ret.search("What is a computer?")[0].text.lower())
            self.assertIn("verb expresses", ret.search("difference between a noun and a verb")[0].text.lower())
            self.assertIn("equilibrium", ret.search("market supply demand price")[0].text.lower())
            self.assertIn("attractive force", ret.search("universal gravitation mass")[0].text.lower())

            # Check heading preservation on Markdown chunk
            comp_hits = ret.search("operating systems coordinate hardware", subject="computer_science")
            self.assertGreaterEqual(len(comp_hits), 1)
            self.assertEqual(comp_hits[0].title, "Introduction to Computers")

            # Verify safe FTS5 escaping on punctuation/operators
            special_hits = ret.search('What is "Newton\'s" C++ (law) AND NOT OR?')
            self.assertIsInstance(special_hits, list)

    def test_empty_database_and_unsupported_questions(self) -> None:
        with KnowledgeDatabase(self.db_path) as db:
            engine = KnowledgeEngine(db=db)
            empty_ans = engine.answer("What is photosynthesis?")
            self.assertEqual(empty_ans.evidence_status, "insufficient")
            self.assertEqual(empty_ans.answer_mode, "insufficient_evidence")
            self.assertIn("empty", empty_ans.answer.lower())

            db.add_document(
                "Triangles have three sides and their interior angles sum to 180 degrees in Euclidean geometry.",
                title="Triangles",
                source_name="math_cc0",
                license="CC0-1.0",
                attribution="Open Math",
                subject="mathematics",
            )
            unsupported = engine.answer("Who won the 2099 intergalactic tennis championship?")
            self.assertEqual(unsupported.evidence_status, "insufficient")
            self.assertEqual(unsupported.answer_mode, "insufficient_evidence")
            self.assertIn("insufficient evidence", unsupported.answer.lower())

    def test_document_isolation_and_multi_subject_filtering(self) -> None:
        with KnowledgeDatabase(self.db_path) as db:
            d_bio, _ = db.add_document(
                "Chloroplasts absorb sunlight to drive photosynthesis and produce chemical energy in plant cells.",
                title="Plant Chloroplasts",
                source_name="open_sci",
                license="CC0-1.0",
                attribution="Open Science",
                subject="biology",
            )
            d_cs, _ = db.add_document(
                "Hash tables map keys to values in average constant time using a deterministic hash function.",
                title="Hash Tables",
                source_name="open_cs",
                license="MIT",
                attribution="Open CS",
                subject="computer_science",
            )
            assert d_bio is not None and d_cs is not None

            engine = KnowledgeEngine(db=db)

            # Strict isolation to CS document must NOT leak biology document!
            isolated_ans = engine.answer("How do chloroplasts produce energy?", doc_ids=[d_cs.doc_id])
            self.assertEqual(isolated_ans.evidence_status, "insufficient")
            self.assertEqual(isolated_ans.isolated_doc_ids, [d_cs.doc_id])

            # Empty doc_ids permits zero documents
            empty_iso = engine.retrieve("hash tables", doc_ids=[])
            self.assertEqual(empty_iso, [])

            # Subject filter separates subjects cleanly
            bio_hits = engine.retrieve("energy hash", subject="biology")
            self.assertTrue(all(h.subject == "biology" for h in bio_hits))
            cs_hits = engine.retrieve("energy hash", subject="computer_science")
            self.assertTrue(all(h.subject == "computer_science" for h in cs_hits))

    def test_conflict_detection_numeric_and_polarity(self) -> None:
        with KnowledgeDatabase(self.db_path) as db:
            db.add_document(
                "Water boils at 100 degrees Celsius under standard atmospheric pressure at sea level.",
                title="Standard Boiling Point",
                source_name="source_a",
                license="CC0-1.0",
                attribution="Physics Ref A",
                subject="physics",
            )
            db.add_document(
                "Water boils at 70 degrees Celsius under high altitude atmospheric pressure conditions.",
                title="Altitude Boiling Point",
                source_name="source_b",
                license="CC0-1.0",
                attribution="Physics Ref B",
                subject="physics",
            )
            db.add_document(
                "Electric current requires a closed conducting circuit to flow continuously.",
                title="Circuit Rule A",
                source_name="source_c",
                license="CC0-1.0",
                attribution="Ref C",
                subject="physics",
            )
            db.add_document(
                "Electric current does not require a closed conducting circuit to flow continuously.",
                title="Circuit Rule B",
                source_name="source_d",
                license="CC0-1.0",
                attribution="Ref D",
                subject="physics",
            )

            ret = KnowledgeRetriever(db)
            num_hits = ret.search("water boils degrees atmospheric pressure")
            num_conflicts = detect_evidence_conflicts(num_hits)
            self.assertTrue(any(c.conflict_type == "numeric_divergence" for c in num_conflicts))

            pol_hits = ret.search("electric current closed conducting circuit")
            pol_conflicts = detect_evidence_conflicts(pol_hits)
            self.assertTrue(any(c.conflict_type == "polarity_conflict" for c in pol_conflicts))

    def test_model_output_quality_gate_and_extractive_fallback(self) -> None:
        with KnowledgeDatabase(self.db_path) as db:
            db.add_document(
                "Enzymes are biological catalysts that speed up chemical reactions in living cells "
                "by lowering the activation energy required for the reaction to proceed.",
                title="Enzymes",
                source_name="bio_notes",
                license="CC0-1.0",
                attribution="Open Biology",
                subject="biology",
            )

            # 1. Corrupt / repetitive model output -> honest extractive fallback
            corrupt_engine = KnowledgeEngine(
                db=db,
                generator_fn=lambda _s, _u: "the the the the the the the the the the",
            )
            ans_fallback = corrupt_engine.answer("What are enzymes and how do they work?")
            self.assertEqual(ans_fallback.answer_mode, "extractive_fallback")
            self.assertFalse(ans_fallback.model_used)
            self.assertIn("repetitive", str(ans_fallback.model_fallback_reason))
            self.assertIn("biological catalysts", ans_fallback.answer.lower())
            self.assertIn("[Source: Enzymes", ans_fallback.answer)

            # 2. Ungrounded hallucinated output -> rejected & extractive fallback
            halluc_engine = KnowledgeEngine(
                db=db,
                generator_fn=lambda _s, _u: "Enzymes are tiny metallic submarines invented on Mars in 1998 for radio broadcasts.",
            )
            ans_halluc = halluc_engine.answer("What are enzymes?")
            self.assertEqual(ans_halluc.answer_mode, "extractive_fallback")
            self.assertFalse(ans_halluc.model_used)
            self.assertEqual(ans_halluc.model_fallback_reason, "model_output_insufficiently_grounded")

            # 3. Coherent, grounded model output -> accepted as model_grounded
            good_engine = KnowledgeEngine(
                db=db,
                generator_fn=lambda _s, _u: (
                    "Enzymes are biological catalysts that accelerate chemical reactions in living cells "
                    "by lowering the required activation energy."
                ),
            )
            ans_good = good_engine.answer("What are enzymes?")
            self.assertEqual(ans_good.answer_mode, "model_grounded")
            self.assertTrue(ans_good.model_used)
            self.assertGreaterEqual(ans_good.grounding_score, 0.5)

            # 4. Ordinary question does NOT auto-summarize
            self.assertFalse(ans_good.retrieval_config["summary_requested"])

            # 5. Special token leak check
            ok, _, reason = assess_generated_answer(
                "Enzymes are biological catalysts [END_TURN] <PAD>",
                ans_good.retrieved_evidence,
            )
            self.assertFalse(ok)
            self.assertIn("leaked_special_token", str(reason))

    def test_backup_tamper_detection_and_restore(self) -> None:
        backup_path = self.tmp_dir / "backups" / "kb_backup.sqlite3"
        restore_path = self.tmp_dir / "restored" / "kb.sqlite3"
        with KnowledgeDatabase(self.db_path) as db:
            db.add_document(
                "Algorithms are finite step-by-step procedures for solving computational problems deterministically.",
                title="Algorithms",
                source_name="cs_open",
                license="CC0-1.0",
                attribution="Open CS",
            )
            manifest = db.backup(backup_path)
            self.assertTrue(backup_path.is_file())
            self.assertTrue(Path(manifest["manifest_path"]).is_file())

        restored_rep = KnowledgeDatabase.restore(backup_path, restore_path, verify_manifest=True)
        self.assertTrue(restored_rep["integrity"]["ok"])
        self.assertEqual(restored_rep["stats"]["document_count"], 1)

        # Verify tampered backup is rejected via manifest SHA-256 check
        backup_path.write_bytes(backup_path.read_bytes() + b"tamper")
        with self.assertRaises(Exception):
            KnowledgeDatabase.restore(backup_path, self.tmp_dir / "bad_restore.sqlite3", verify_manifest=True)

    def test_real_corpus_ingestion_and_precision_recall_benchmark(self) -> None:
        corpus_path = Path("data/pretraining/brainstine_general_cc0.jsonl")
        if not corpus_path.is_file():
            self.skipTest("data/pretraining/brainstine_general_cc0.jsonl not present")

        with KnowledgeDatabase(self.db_path) as db:
            rep = ingest_file(
                db,
                corpus_path,
                source_name="brainstine_general_cc0",
                license="CC0-1.0",
                attribution="Brainstine Model Lab CC0 General Educational Corpus",
                txt_mode="document",
                skip_duplicates=True,
            )
            self.assertGreater(rep["documents_added"], 150)
            self.assertEqual(rep["errors"], [])

            labelled_queries = [
                {"query": "What is photosynthesis and why do plants need sunlight?", "subject": "biology", "relevant_substrings": ["photosynthesis"]},
                {"query": "What is fertilization and zygote formation?", "subject": "biology", "relevant_substrings": ["fertilization", "zygote"]},
                {"query": "Explain Newton's first law of motion and inertia.", "subject": "physics", "relevant_substrings": ["newton", "inertia"]},
                {"query": "How do linear equations relate slope and intercept?", "subject": "mathematics", "relevant_substrings": ["linear equations", "slope-intercept"]},
                {"query": "What are fractions and common denominators?", "subject": "mathematics", "relevant_substrings": ["fractions", "denominator"]},
                {"query": "How does supply and demand affect market equilibrium?", "subject": "economics", "relevant_substrings": ["supply", "demand", "equilibrium"]},
                {"query": "What is the difference between a noun and a verb?", "subject": "language", "relevant_substrings": ["noun", "verb"]},
                {"query": "How do computers use CPU and memory?", "subject": "computer_science", "relevant_substrings": ["cpu", "memory", "computer"]},
                {"query": "What is law and how do courts enforce statutes?", "subject": "law", "relevant_substrings": ["law", "court", "statute"]},
                {"query": "What causes evaporation and precipitation in the water cycle?", "subject": "earth_science", "relevant_substrings": ["evaporation", "precipitation", "water cycle"]},
            ]

            ret = KnowledgeRetriever(db)
            bm25_eval = evaluate_retrieval(ret, labelled_queries, k=3, use_tfidf=False)
            hybrid_eval = evaluate_retrieval(ret, labelled_queries, k=3, use_tfidf=True)

            # Assert real measurable retrieval accuracy on the repository corpus
            self.assertGreaterEqual(bm25_eval["hit_rate_at_k"], 0.6)
            self.assertGreaterEqual(hybrid_eval["hit_rate_at_k"], 0.6)
            self.assertGreaterEqual(hybrid_eval["mrr"], 0.5)

    def test_cli_end_to_end_commands(self) -> None:
        sample = self.tmp_dir / "cli_doc.md"
        sample.write_text(
            "# Doppler Effect\n\n"
            "The Doppler effect describes the change in observed wave frequency when a wave source "
            "and an observer move relative to each other.\n",
            encoding="utf-8",
        )
        cli_db = self.tmp_dir / "cli_kb.sqlite3"
        bak_file = self.tmp_dir / "cli_kb_bak.sqlite3"

        def _run(*args: str) -> dict:
            proc = subprocess.run(
                [sys.executable, "-m", "brainstine.knowledge_cli", "--db", str(cli_db), *args],
                check=True,
                capture_output=True,
                text=True,
            )
            return json.loads(proc.stdout)

        init_out = _run("init")
        self.assertEqual(init_out["status"], "initialized")

        ing_out = _run(
            "ingest",
            "--input", str(sample),
            "--source-name", "cli_test",
            "--license", "CC0-1.0",
            "--attribution", "Brainstine CLI Test",
        )
        self.assertEqual(ing_out["documents_added"], 1)
        doc_id = ing_out["added_doc_ids"][0]

        search_out = _run("search", "--query", "wave frequency observer", "--top-k", "3")
        self.assertEqual(search_out["result_count"], 1)

        ask_out = _run("ask", "--question", "What is the Doppler effect?")
        self.assertEqual(ask_out["evidence_status"], "sufficient")
        self.assertEqual(ask_out["answer_mode"], "extractive_only")
        self.assertIn("Doppler effect", ask_out["answer"])

        check_out = _run("check")
        self.assertTrue(check_out["ok"])

        bak_out = _run("backup", "--output", str(bak_file))
        self.assertTrue(Path(bak_out["backup_path"]).is_file())

        del_out = _run("delete", doc_id)
        self.assertTrue(del_out["deleted"])

        stats_out = _run("stats")
        self.assertEqual(stats_out["document_count"], 0)

    def test_chunk_text_overlap_and_subject_classifier(self) -> None:
        long_text = " ".join(
            f"Sentence number {i} explains how chloroplasts convert light into chemical energy in leaves."
            for i in range(1, 25)
        )
        chunks = chunk_text(long_text, target_chars=320, overlap_chars=80)
        self.assertGreater(len(chunks), 2)
        self.assertEqual(classify_subject("A plaintiff filed a lawsuit in court under the statute."), "law")
        self.assertEqual(classify_subject("Newton calculated acceleration, velocity, and kinetic energy."), "physics")
        self.assertIsNotNone(resolve_knowledge_db_path(self.db_path))


if __name__ == "__main__":
    unittest.main()
