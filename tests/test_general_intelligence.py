"""Comprehensive unit & integration tests for Brainstine General-Purpose Intelligence (v2.0).

Uses pure Python stdlib + unittest. Zero external APIs, zero network calls, zero fabricated Q&A.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest

from brainstine.knowledge import (
    DEFAULT_KNOWLEDGE_CATEGORIES,
    KnowledgeDatabase,
    KnowledgeEngine,
    KnowledgeRetriever,
    evaluate_retrieval,
    extract_entities,
    incremental_ingest_file,
    ingest_file,
    resolve_category_id,
)
from brainstine.task_router import (
    construct_grounded_response,
    route_request,
    solve_math_expression,
)
from brainstine.visual_capabilities import (
    LOCAL_OPEN_SOURCE_VISUAL_MODELS,
    VisualCapabilityRegistry,
    VisualCapabilityResult,
    VisualGenerationRequest,
    prepare_visual_instruction,
)


def _seed_multidomain_docs(db: KnowledgeDatabase) -> None:
    """Seed temporary DB with clearly attributed open-license multi-domain test documents."""
    samples = [
        (
            "general_knowledge",
            "Public Libraries as Reference Hubs",
            "Public libraries provide free community access to reference books, encyclopedias, digital archives, and quiet study spaces for lifelong learning.",
            "Open Reference Guide",
            "2024-03-01",
        ),
        (
            "science_discoveries",
            "James Webb Space Telescope Overview",
            "The James Webb Space Telescope was launched in 2021 to observe infrared light from early galaxies, nebulae, and exoplanet atmospheres using a segmented 6.5-meter mirror.",
            "Space Education Primer",
            "2024-06-15",
        ),
        (
            "mathematics",
            "Pythagorean Theorem and Right Triangles",
            "The Pythagorean Theorem states that in any right triangle, the square of the hypotenuse equals the sum of the squares of the two legs: a^2 + b^2 = c^2.",
            "Open Math Notes",
            "2023-09-10",
        ),
        (
            "biology_medicine",
            "Cellular Respiration and ATP",
            "Cellular respiration breaks down glucose in the presence of oxygen inside mitochondria to produce ATP energy, carbon dioxide, and water.",
            "Open Biology Notes",
            "2024-02-20",
        ),
        (
            "physics_chemistry",
            "Newton's Second Law of Motion",
            "Newton's Second Law states that force equals mass times acceleration (F = m * a). Increasing force increases acceleration for a fixed mass.",
            "Open Physics Notes",
            "2024-01-11",
        ),
        (
            "history_geography",
            "Treaty of Westphalia (1648)",
            "The Treaty of Westphalia was signed in 1648 to end the Thirty Years' War in Europe and established foundational principles of territorial state sovereignty.",
            "World History Digest",
            "2022-05-01",
        ),
        (
            "programming_engineering",
            "Binary Search Algorithm in Python",
            "Binary search divides a sorted array in half on each step using binary_search(items, target), achieving O(log n) worst-case lookup time complexity.",
            "Open CS Handbook",
            "2025-01-05",
        ),
        (
            "technology_cs",
            "HTTP and HTTPS Transport Security",
            "HTTP defines request-response messaging on the web. HTTPS wraps HTTP inside TLS encryption to protect confidentiality, integrity, and server authentication.",
            "Open Network Primer",
            "2024-11-12",
        ),
        (
            "films_television",
            "Sample Sci-Fi Anthology Episode Guide",
            'In the fictional open test series "Orbit Line", Season 1 Episode 2 (S01E02) titled "Silent Relay" depicts an orbital engineer restoring a broken telemetry dish in 2024.',
            "Open Media Test Fixtures",
            "2024-08-01",
        ),
        (
            "entertainment_pop_culture",
            "Cooperative Board Game Mechanics",
            "Cooperative board games require all players to collaborate toward a shared victory condition against scripted game rules rather than competing individually.",
            "Open Games Glossary",
            "2023-07-19",
        ),
        (
            "books_literature",
            "Narrative Structure in Novels",
            "Classic three-act novel structure organizes fiction into setup, rising confrontation, and resolution driven by a protagonist pursuing a central goal.",
            "Open Literary Guide",
            "2022-10-01",
        ),
        (
            "art_music_culture",
            "Major and Minor Musical Scales",
            "A major scale follows a bright whole-whole-half-whole-whole-whole-half interval pattern, whereas a natural minor scale lowers the third, sixth, and seventh degrees.",
            "Open Music Theory",
            "2023-04-12",
        ),
        (
            "visual_image_knowledge",
            "Camera Exposure Triangle",
            "Photography exposure balances three settings: aperture controls depth of field, shutter speed controls motion blur, and ISO amplifies sensor sensitivity.",
            "Open Visual Handbook",
            "2024-09-01",
        ),
        (
            "video_motion_knowledge",
            "Frame Rates in Digital Video",
            "Cinema commonly shoots at 24 fps for natural motion blur, broadcast video uses 30 fps, and 60 fps captures smoother fast-moving sports or screen recordings.",
            "Open Video Primer",
            "2025-02-01",
        ),
    ]
    for cat_id, title, text, author, pub_date in samples:
        db.add_document(
            text,
            title=title,
            category_id=cat_id,
            subject=cat_id,
            source_name="open_test_suite",
            license="CC0-1.0",
            attribution="Brainstine Test Suite CC0-1.0 reference fixture",
            source_url="https://example.org/open-cc0-reference",
            author_publisher=author,
            publication_date=pub_date,
            near_duplicate_threshold=None,
        )


class TestGeneralPurposeIntelligence(unittest.TestCase):
    def test_18_extensible_categories_and_dynamic_registration(self) -> None:
        self.assertEqual(len(DEFAULT_KNOWLEDGE_CATEGORIES), 18)
        with KnowledgeDatabase(":memory:") as db:
            cats = db.list_categories(include_counts=False)
            self.assertEqual(len(cats), 18)
            cat_ids = {c["category_id"] for c in cats}
            for required in (
                "general_knowledge",
                "science_discoveries",
                "mathematics",
                "biology_medicine",
                "physics_chemistry",
                "history_geography",
                "languages_linguistics",
                "literature_philosophy",
                "technology_cs",
                "programming_engineering",
                "business_economics",
                "entertainment_pop_culture",
                "films_television",
                "books_literature",
                "art_music_culture",
                "everyday_practical",
                "visual_image_knowledge",
                "video_motion_knowledge",
            ):
                self.assertIn(required, cat_ids)

            # Register a brand-new category without schema redesign
            created = db.register_category(
                "robotics_control",
                "Robotics & Control Systems",
                description="Kinematics, PID controllers, sensors, and actuation.",
                parent_category="technology_cs",
                keywords=("robotics", "pid", "actuator"),
            )
            self.assertEqual(created["category_id"], "robotics_control")
            db.add_document(
                "A PID controller computes proportional, integral, and derivative error terms to stabilize robotic actuators.",
                title="PID Control Basics",
                category_id="robotics_control",
                source_name="robotics_notes",
                license="CC0-1.0",
                attribution="CC0 robotics fixture",
                source_url="https://example.org/pid",
            )
            hits = KnowledgeRetriever(db).search("PID controller", category_id="robotics_control")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].category_id, "robotics_control")
            self.assertEqual(len(db.list_categories()), 19)

    def test_v1_to_v2_schema_migration_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "legacy_v1.db"
            conn = sqlite3.connect(str(db_file))
            conn.executescript(
                """
                CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                INSERT INTO schema_meta VALUES ('schema_version', '1.0');
                CREATE TABLE documents (
                    doc_id TEXT PRIMARY KEY, title TEXT NOT NULL, subject TEXT NOT NULL,
                    topic TEXT NOT NULL, source_name TEXT NOT NULL, source_url TEXT NOT NULL,
                    license TEXT NOT NULL, attribution TEXT NOT NULL, language TEXT NOT NULL DEFAULT 'en',
                    version TEXT NOT NULL DEFAULT '1.0', content_sha256 TEXT NOT NULL UNIQUE,
                    minhash_json TEXT NOT NULL DEFAULT '[]', raw_text TEXT NOT NULL,
                    word_count INTEGER NOT NULL, char_count INTEGER NOT NULL, chunk_count INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}', file_path TEXT,
                    created_at_utc TEXT NOT NULL, updated_at_utc TEXT NOT NULL
                );
                INSERT INTO documents VALUES (
                    'legacy_1', 'Legacy Doc', 'biology', 'Cells', 'legacy_src', 'file://legacy',
                    'CC0-1.0', 'Legacy CC0', 'en', '1.0', 'abc123', '[]',
                    'Cells are the basic unit of life.', 7, 33, 1, '{}', NULL,
                    '2024-01-01T00:00:00+00:00', '2024-01-01T00:00:00+00:00'
                );
                """
            )
            conn.commit()
            conn.close()

            with KnowledgeDatabase(db_file) as db:
                stats = db.get_stats()
                self.assertEqual(stats["schema_version"], "2.0")
                doc = db.get_document("legacy_1")
                self.assertIsNotNone(doc)
                assert doc is not None
                self.assertEqual(doc.category_id, "biology_medicine")
                self.assertEqual(doc.import_date_utc, "2024-01-01T00:00:00+00:00")
                self.assertEqual(len(db.list_categories()), 18)

    def test_multidomain_retrieval_entities_and_tv_episode_queries(self) -> None:
        with KnowledgeDatabase(":memory:") as db:
            _seed_multidomain_docs(db)
            retriever = KnowledgeRetriever(db)
            engine = KnowledgeEngine(db=db)

            # TV series / episode query
            tv_hits = retriever.search("Orbit Line S01E02 Silent Relay", category_id="films_television")
            self.assertGreaterEqual(len(tv_hits), 1)
            self.assertIn("Silent Relay", tv_hits[0].text)
            self.assertGreater(tv_hits[0].retrieval_confidence, 0.5)

            # Programming query
            prog_hits = retriever.search("binary_search O(log n) Python", category_id="programming_engineering")
            self.assertEqual(len(prog_hits), 1)
            self.assertIn("Binary Search", prog_hits[0].title)

            # Entity extraction & graph
            ents = extract_entities(
                'In "Orbit Line", Season 1 Episode 2 (S01E02), Newton\'s Second Law uses HTTP and binary_search in 2024.'
            )
            types = {e["entity_type"] for e in ents}
            self.assertIn("episode_ref", types)
            self.assertIn("quoted_title", types)
            self.assertIn("acronym", types)
            self.assertIn("code_identifier", types)
            self.assertIn("year_date", types)

            graph = db.get_entity_graph("S01E02")
            self.assertEqual(len(graph["documents"]), 1)
            self.assertIn("Orbit", graph["documents"][0]["title"] + " " + tv_hits[0].text)

            # Related topics discovery
            related = db.get_related_topics("aperture exposure")
            self.assertTrue(len(related) >= 1)

            # Coverage & missing topic detection
            cov = db.get_knowledge_coverage_report(
                expected_topics=["Pythagorean Theorem", "Newton's Second Law", "quantum teleportation recipes"]
            )
            self.assertEqual(cov["registered_categories"], 18)
            self.assertIn("Pythagorean Theorem", cov["covered_expected_topics"])
            self.assertIn("quantum teleportation recipes", cov["missing_expected_topics"])

            # Missing knowledge refusal
            missing_ans = engine.answer("What is the population of Atlantis in 2025?")
            self.assertEqual(missing_ans.evidence_status, "insufficient")
            self.assertEqual(missing_ans.answer_mode, "insufficient_evidence")

            # Source attribution & metadata persisted
            doc_ans = engine.answer("What is the Treaty of Westphalia?")
            self.assertEqual(doc_ans.evidence_status, "sufficient")
            self.assertEqual(doc_ans.sources[0]["license"], "CC0-1.0")
            self.assertIn("Treaty of Westphalia", doc_ans.answer)

    def test_task_router_all_pathways_and_no_auto_summarize(self) -> None:
        cases = [
            ("What is fertilization?", "definition", False),
            ("Explain how photosynthesis converts sunlight into ATP.", "explanation", False),
            ("When did the Treaty of Westphalia happen?", "historical", False),
            ("What causes cellular respiration in mitochondria?", "scientific", False),
            ("Which episode in Orbit Line is S01E02?", "entertainment", False),
            ("Calculate 25% of 480", "mathematical", False),
            ("Write a Python function for binary search", "programming", False),
            ("Compare HTTP and HTTPS", "comparison", False),
            ("Conduct a research deep dive with citations on solar cells", "research", False),
            ("Write a short story about a lighthouse", "creative", False),
            ("Generate an image of a solar eclipse", "image_generation", False),
            ("Analyze this image for diagram labels", "image_understanding", False),
            ("Create a 5 second video clip of waves crashing", "video_generation", False),
            ("Describe what happens in this video clip", "video_understanding", False),
            ("Summarize the key points of this chapter", "summarization", True),
        ]
        for prompt, expected_type, expected_sum in cases:
            dec = route_request(prompt)
            self.assertEqual(dec.task_type, expected_type, f"Mismatch for {prompt!r}: got {dec.task_type}")
            self.assertEqual(dec.auto_summarize, expected_sum, f"auto_summarize mismatch for {prompt!r}")

        # Document question when isolated context is supplied
        doc_dec = route_request("Who signed the treaty?", has_context=True)
        self.assertEqual(doc_dec.task_type, "document_question")
        self.assertFalse(doc_dec.auto_summarize)

    def test_safe_ast_math_solver_and_comparison_formatting(self) -> None:
        r1 = solve_math_expression("Calculate (12 + 8) * 3 / 4")
        self.assertIsNotNone(r1)
        assert r1 is not None
        self.assertEqual(r1["formatted"], "15")

        r2 = solve_math_expression("What is 25% of 480?")
        self.assertIsNotNone(r2)
        assert r2 is not None
        self.assertEqual(r2["formatted"], "120")

        r3 = solve_math_expression("Evaluate sqrt(144) + 2^3")
        self.assertIsNotNone(r3)
        assert r3 is not None
        self.assertEqual(r3["formatted"], "20")

        # Must reject code injection attempts safely
        self.assertIsNone(solve_math_expression("__import__('os').system('echo hi')"))
        self.assertIsNone(solve_math_expression("2 ** 999999"))

        with KnowledgeDatabase(":memory:") as db:
            _seed_multidomain_docs(db)
            dec = route_request("Compare aperture and shutter speed")
            hits = KnowledgeRetriever(db).search("aperture shutter speed exposure", top_k=4)
            formatted = construct_grounded_response(dec, hits, [], "sufficient")
            self.assertIn("Structured comparison", formatted)
            self.assertIn("Source:", formatted)

    def test_visual_capability_interfaces_and_honest_refusal(self) -> None:
        with KnowledgeDatabase(":memory:") as db:
            _seed_multidomain_docs(db)
            engine = KnowledgeEngine(db=db)
            img_plan = prepare_visual_instruction(
                "Generate a photorealistic image of the James Webb Space Telescope 16:9",
                modality="image",
                operation="generation",
                knowledge_engine=engine,
            )
            self.assertFalse(img_plan.generation_executed)
            self.assertEqual(img_plan.status, "backend_unavailable")
            self.assertEqual(img_plan.aspect_ratio, "16:9")
            self.assertEqual(img_plan.extracted_style, "photorealistic")
            self.assertTrue(len(img_plan.knowledge_context_used) >= 1)
            self.assertTrue(any(m["name"] == "FLUX.1-schnell" for m in img_plan.recommended_local_models))

            vid_plan = prepare_visual_instruction(
                "Create a 6 seconds cinematic video clip at 24 fps with a slow motion tracking shot of ocean waves 16:9",
                modality="video",
                operation="generation",
                knowledge_engine=engine,
            )
            self.assertFalse(vid_plan.generation_executed)
            self.assertEqual(vid_plan.duration_seconds, 6.0)
            self.assertEqual(vid_plan.fps, 24)
            self.assertEqual(vid_plan.motion_cue, "tracking shot")
            self.assertTrue(any("Wan2.1" in m["name"] for m in vid_plan.recommended_local_models))

        # Verify protocol attachment works with a dummy local backend
        class _LocalStubGen:
            backend_name = "stub_local_diffusion"

            def generate(self, request: VisualGenerationRequest) -> VisualCapabilityResult:
                return VisualCapabilityResult(
                    status="ok",
                    modality="image",
                    operation="generation",
                    executed=True,
                    artifact_path="/tmp/stub.png",
                    description=f"Stub generated {request.prompt}",
                )

        reg = VisualCapabilityRegistry()
        self.assertFalse(reg.status()["paid_external_apis_enabled"])
        reg.register_image_generation(_LocalStubGen())
        self.assertTrue(reg.status()["image_generation_attached"])
        self.assertTrue(len(LOCAL_OPEN_SOURCE_VISUAL_MODELS) >= 8)

    def test_conflicting_sources_and_persistence_and_incremental_ingest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "persist.db"
            data_file = Path(tmp) / "batch.jsonl"
            records = [
                {
                    "title": "Source A Planetary Speed",
                    "text": "Orbital test probe Alpha traveled at 120 km/h during the calibration run around the track.",
                    "subject": "physics",
                    "license": "CC0-1.0",
                    "attribution": "Source A CC0",
                    "author": "Lab A",
                    "publication_date": "2024-05-01",
                },
                {
                    "title": "Source B Planetary Speed",
                    "text": "Orbital test probe Alpha traveled at 240 km/h during the calibration run around the track.",
                    "subject": "physics",
                    "license": "CC0-1.0",
                    "attribution": "Source B CC0",
                    "author": "Lab B",
                    "publication_date": "2025-01-10",
                },
            ]
            data_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            with KnowledgeDatabase(db_path) as db:
                rep1 = incremental_ingest_file(
                    db, data_file, source_name="conflict_test", license="CC0-1.0", attribution="Test CC0",
                    near_duplicate_threshold=None,
                )
                self.assertEqual(rep1["status"], "imported")
                self.assertEqual(rep1["documents_added"], 2)

                rep2 = incremental_ingest_file(
                    db, data_file, source_name="conflict_test", license="CC0-1.0", attribution="Test CC0",
                    near_duplicate_threshold=None,
                )
                self.assertEqual(rep2["status"], "skipped_unchanged")
                self.assertEqual(rep2["documents_added"], 0)

            # Reopen fresh connection to verify SQLite durability + conflict detection
            with KnowledgeDatabase(db_path) as db2:
                self.assertEqual(db2.get_stats()["document_count"], 2)
                ans = KnowledgeEngine(db=db2).answer("How fast did orbital test probe Alpha travel?")
                self.assertGreaterEqual(len(ans.conflicts), 1)
                self.assertEqual(ans.conflicts[0].conflict_type, "numeric_divergence")
                self.assertIsNotNone(ans.multi_doc_synthesis)

    def test_large_dataset_ingestion_and_retrieval_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "scale_bench.db"
            batch_file = Path(tmp) / "scale_600.jsonl"
            categories = [c["category_id"] for c in DEFAULT_KNOWLEDGE_CATEGORIES]
            lines = []
            for i in range(600):
                cat = categories[i % len(categories)]
                lines.append(
                    json.dumps(
                        {
                            "title": f"Reference Entry {i} {cat}",
                            "text": (
                                f"Entry {i} belongs to domain {cat}. "
                                f"Its catalog identifier is REF{i:04d} and topic marker is marker_{i % 50}. "
                                f"This licensed stress-test record validates scalable FTS5 indexing and BM25 ranking."
                            ),
                            "category_id": cat,
                            "license": "CC0-1.0",
                            "attribution": "Synthetic scale benchmark CC0 fixture",
                            "publication_date": "2024-07-01",
                        }
                    )
                )
            batch_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

            with KnowledgeDatabase(db_path) as db:
                t0 = time.perf_counter()
                rep = ingest_file(
                    db,
                    batch_file,
                    source_name="scale_bench",
                    license="CC0-1.0",
                    attribution="Synthetic scale benchmark CC0 fixture",
                    near_duplicate_threshold=None,
                )
                ingest_s = time.perf_counter() - t0
                self.assertEqual(rep["documents_added"], 600)
                self.assertEqual(rep["errors"], [])
                self.assertTrue(db.check_integrity()["ok"])

                retriever = KnowledgeRetriever(db)
                queries = [
                    {"query": f"REF{idx:04d}", "relevant_substrings": [f"REF{idx:04d}"]}
                    for idx in range(0, 600, 30)
                ]
                t1 = time.perf_counter()
                eval_res = evaluate_retrieval(retriever, queries, k=3, use_tfidf=True)
                query_s = time.perf_counter() - t1
                avg_ms = (query_s / len(queries)) * 1000.0

                self.assertEqual(eval_res["mean_precision_at_1"], 1.0)
                self.assertEqual(eval_res["mrr"], 1.0)
                self.assertLess(avg_ms, 50.0, f"Average query latency too high: {avg_ms:.2f}ms")
                print(
                    f"\n[SCALE BENCHMARK] 600 docs ingested in {ingest_s:.2f}s "
                    f"({600/ingest_s:.1f} docs/s), 20 queries avg {avg_ms:.2f}ms/query, "
                    f"P@1={eval_res['mean_precision_at_1']}, MRR={eval_res['mrr']}"
                )

    def test_real_knowledge_db_queries(self) -> None:
        real_db = Path("data/brainstine_knowledge.db")
        self.assertTrue(real_db.is_file(), "data/brainstine_knowledge.db must exist and be seeded.")
        with KnowledgeDatabase(real_db) as db:
            stats = db.get_stats()
            self.assertEqual(stats["schema_version"], "2.0")
            self.assertGreaterEqual(stats["document_count"], 224)
            self.assertGreaterEqual(stats["registered_category_count"], 18)
            self.assertTrue(db.check_integrity()["ok"])
            self.assertEqual(resolve_category_id("computing_concepts"), "technology_cs")


if __name__ == "__main__":
    unittest.main()
