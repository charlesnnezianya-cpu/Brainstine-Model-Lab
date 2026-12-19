"""Phase 10 corpus engineering, source approval, adapter, cleaning, and readiness tests."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from brainstine.config import BrainstineConfig
from brainstine.corpus_engineering import (
    LocalJSONLAdapter,
    ProjectGutenbergAdapter,
    SourceApprovalError,
    SourceRegister,
    SourceRegisterEntry,
    WikimediaAPIAdapter,
    build_download_plan,
    clean_educational_text,
    load_seen_hashes,
    save_seen_hashes,
    strip_project_gutenberg_wrapper,
)
from brainstine.data_pipeline import build_shards_from_doc_jsonl, iter_jsonl_records
from brainstine.dataset import DatasetError, validate_dataset_dir
from brainstine.engine import check_split_leakage
from brainstine.instruction import PHASE6_TASK_CATEGORIES, load_conversation_dataset
from brainstine.pretraining import verify_pretraining_dataset
from brainstine.tokenizer import BrainstineTokenizer

ROOT = Path(__file__).resolve().parent.parent
REGISTER_PATH = ROOT / "data" / "registry" / "brainstine_source_register.json"
PHASE10_DIR = ROOT / "data" / "corpus_phase10"


def _make_approved_entry(
    source_id: str = "test_src",
    license_id: str = "CC-BY-4.0",
    applies_to: str = "dataset_and_records",
) -> SourceRegisterEntry:
    return SourceRegisterEntry(
        source_id=source_id,
        source_name="Test Approved Source",
        official_url="https://example.org/dataset",
        dataset_version="1.0",
        license_id=license_id,
        official_license_evidence_url="https://creativecommons.org/licenses/by/4.0/",
        verification_date="2026-12-19",
        attribution_requirements="Credit Test Contributors (CC-BY-4.0).",
        share_alike_requirements="ShareAlike if CC-BY-SA." if "SA" in license_id else "None.",
        commercial_use_status="permitted_with_conditions",
        redistribution_conditions="Attribution required.",
        provenance_status="verified_external",
        approval_decision="APPROVED",
        decision_reason="Unit-test verified source.",
        applies_to=applies_to,
    )


class TestSourceRegisterAndLicensing(unittest.TestCase):
    def test_repository_register_loads_and_matches_audit_decisions(self) -> None:
        reg = SourceRegister.load(REGISTER_PATH)
        self.assertEqual(len(reg.entries), 11)
        self.assertEqual(len(reg.list_entries("APPROVED")), 5)
        self.assertEqual(len(reg.list_entries("REJECTED")), 2)
        self.assertEqual(len(reg.list_entries("NEEDS_MANUAL_REVIEW")), 4)

        self.assertEqual(reg.get("openstax_modern_catalog").approval_decision, "REJECTED")
        self.assertTrue(reg.get("openstax_modern_catalog").non_commercial_restriction)
        self.assertEqual(reg.get("common_crawl_raw").approval_decision, "REJECTED")
        self.assertEqual(reg.get("fineweb_edu").approval_decision, "NEEDS_MANUAL_REVIEW")
        self.assertEqual(reg.get("openwebmath").approval_decision, "NEEDS_MANUAL_REVIEW")
        self.assertEqual(reg.get("project_gutenberg_us_pd").approval_decision, "NEEDS_MANUAL_REVIEW")
        self.assertEqual(reg.get("arxiv_fulltext_bulk").approval_decision, "NEEDS_MANUAL_REVIEW")

        # Never relabel Wikimedia CC-BY-SA-4.0 to CC0-1.0.
        for sid in ("wikipedia_en", "simple_wikipedia_en", "wikibooks_en"):
            entry = reg.get(sid)
            self.assertEqual(entry.license_id, "CC-BY-SA-4.0")
            self.assertTrue(entry.share_alike_required)

        ds_reg = reg.to_dataset_registry()
        self.assertNotIn("openstax_modern_catalog", ds_reg.sources)
        self.assertNotIn("common_crawl_raw", ds_reg.sources)
        self.assertIn("simple_wikipedia_en", ds_reg.sources)

    def test_rejects_non_commercial_approved_entry_and_missing_external_evidence(self) -> None:
        with self.assertRaises(SourceApprovalError):
            SourceRegisterEntry(
                source_id="bad_nc",
                source_name="Bad NC",
                official_url="https://example.org/nc",
                dataset_version="1.0",
                license_id="CC-BY-4.0",
                official_license_evidence_url="https://example.org/license",
                verification_date="2026-12-19",
                attribution_requirements="Credit author.",
                share_alike_requirements="None.",
                commercial_use_status="restricted_non_commercial",
                redistribution_conditions="NC only.",
                provenance_status="verified_external",
                approval_decision="APPROVED",
                decision_reason="Should fail.",
                non_commercial_restriction=True,
            )

        with self.assertRaises(SourceApprovalError):
            SourceRegisterEntry(
                source_id="bad_url",
                source_name="Bad URL",
                official_url="https://localhost/local",
                dataset_version="1.0",
                license_id="CC0-1.0",
                official_license_evidence_url="https://creativecommons.org/publicdomain/zero/1.0/",
                verification_date="2026-12-19",
                attribution_requirements="None.",
                share_alike_requirements="None.",
                commercial_use_status="permitted",
                redistribution_conditions="Open.",
                provenance_status="verified_external",
                approval_decision="APPROVED",
                decision_reason="Should fail local URL.",
            )

    def test_record_license_conflicts_rejected_even_under_approved_source(self) -> None:
        reg = SourceRegister.load(REGISTER_PATH)
        pmc = reg.get("pmc_oa_commercial_cc_by")
        self.assertEqual(pmc.approval_decision, "APPROVED")
        self.assertEqual(pmc.applies_to, "per_record_variable")

        # Valid CC-BY-4.0 and CC0-1.0 records pass.
        self.assertEqual(
            pmc.validate_record_license(
                {"license": "CC-BY-4.0", "attribution": "Author 2025", "source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"}
            ),
            "CC-BY-4.0",
        )
        self.assertEqual(
            pmc.validate_record_license(
                {"license": "CC0-1.0", "source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC2/"}
            ),
            "CC0-1.0",
        )

        # NC and ND records MUST be rejected even under approved PMC source.
        for bad_lic in ("CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "CC-BY-ND-4.0", "CC-BY-NC-ND-4.0"):
            with self.assertRaises(SourceApprovalError):
                pmc.validate_record_license(
                    {"license": bad_lic, "attribution": "Author 2025", "source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC3/"}
                )

        # Fixed-license source rejects mismatched record license.
        fixed = _make_approved_entry(license_id="CC-BY-SA-4.0", applies_to="dataset_and_records")
        with self.assertRaises(SourceApprovalError):
            fixed.validate_record_license(
                {"license": "CC0-1.0", "attribution": "Someone", "source_url": "https://example.org/item"}
            )


class TestAdaptersAndPlanning(unittest.TestCase):
    def _tmp_dir(self) -> Path:
        base = ROOT / ".tmp_test_phase10"
        if base.exists():
            shutil.rmtree(base)
        base.mkdir(parents=True)
        self.addCleanup(lambda: shutil.rmtree(base, ignore_errors=True))
        return base

    def test_download_plan_blocks_unapproved_and_oversized(self) -> None:
        tmp = self._tmp_dir()
        reg = SourceRegister.load(REGISTER_PATH)
        ok_plan = build_download_plan(
            reg.get("simple_wikipedia_en"),
            tmp,
            expected_download_bytes=100_000,
            expected_extracted_bytes=100_000,
            estimated_usable_text_bytes=80_000,
            max_download_bytes=1_000_000,
        )
        self.assertTrue(ok_plan.within_limits)
        self.assertEqual(ok_plan.blockers, [])

        bad_src_plan = build_download_plan(
            reg.get("openstax_modern_catalog"),
            tmp,
            expected_download_bytes=100_000,
            expected_extracted_bytes=100_000,
            estimated_usable_text_bytes=80_000,
        )
        self.assertFalse(bad_src_plan.within_limits)

        oversized = build_download_plan(
            reg.get("simple_wikipedia_en"),
            tmp,
            expected_download_bytes=50_000_000,
            expected_extracted_bytes=50_000_000,
            estimated_usable_text_bytes=40_000_000,
            max_download_bytes=5_000_000,
        )
        self.assertFalse(oversized.within_limits)

    def test_local_adapter_provenance_missing_meta_and_dedup_ledger(self) -> None:
        tmp = self._tmp_dir()
        entry = _make_approved_entry(license_id="CC-BY-SA-4.0")
        adapter = LocalJSONLAdapter(entry)

        in_jsonl = tmp / "input.jsonl"
        out_jsonl = tmp / "out.jsonl"
        rows = [
            {
                "title": "Gravity",
                "domain": "physics",
                "pageid": 123,
                "revid": 456,
                "revision_timestamp": "2026-01-01T00:00:00Z",
                "source_url": "https://example.org/wiki/Gravity",
                "attribution": "Test Wiki contributors (CC-BY-SA-4.0).",
                "license": "CC-BY-SA-4.0",
                "text": "Gravity is a fundamental interaction attracting objects with mass or energy.",
            },
            # Missing source_url placeholder
            {
                "source_url": "unknown",
                "attribution": "Test Wiki contributors",
                "license": "CC-BY-SA-4.0",
                "text": "This record should be rejected for missing provenance URL.",
            },
            # Non-commercial conflict
            {
                "source_url": "https://example.org/wiki/NC",
                "attribution": "Test Wiki contributors",
                "license": "CC-BY-NC-4.0",
                "text": "This record should be rejected for NC license.",
            },
            # Exact duplicate
            {
                "title": "Gravity copy",
                "source_url": "https://example.org/wiki/Gravity",
                "attribution": "Test Wiki contributors (CC-BY-SA-4.0).",
                "license": "CC-BY-SA-4.0",
                "text": "Gravity is a fundamental interaction attracting objects with mass or energy.",
            },
        ]
        in_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        seen = set()
        rep = adapter.ingest_file(in_jsonl, out_jsonl, seen_hashes=seen, strict_license=False)
        self.assertEqual(rep.records_read, 4)
        self.assertEqual(rep.records_accepted, 1)
        self.assertEqual(rep.records_rejected_provenance, 1)
        self.assertEqual(rep.records_rejected_license, 1)
        self.assertEqual(rep.records_skipped_duplicate, 1)

        accepted = list(iter_jsonl_records(out_jsonl))
        self.assertEqual(accepted[0]["pageid"], 123)
        self.assertEqual(accepted[0]["revid"], 456)
        self.assertTrue(accepted[0]["share_alike_required"])

        # Ledger prevents duplicate re-ingestion across runs.
        ledger = tmp / "seen.txt"
        save_seen_hashes(ledger, seen)
        reloaded = load_seen_hashes(ledger)
        rep2 = adapter.ingest_file(in_jsonl, tmp / "out2.jsonl", seen_hashes=reloaded, strict_license=False)
        self.assertEqual(rep2.records_accepted, 0)
        self.assertEqual(rep2.records_skipped_duplicate, 2)

    def test_project_gutenberg_wrapper_stripping_and_approval_gate(self) -> None:
        tmp = self._tmp_dir()
        sample = (
            "Project Gutenberg header boilerplate\n"
            "*** START OF THE PROJECT GUTENBERG EBOOK SAMPLE BOOK ***\n"
            "Chapter 1. The laws of motion describe how bodies accelerate under force.\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK SAMPLE BOOK ***\n"
            "Project Gutenberg trademark footer\n"
        )
        stripped = strip_project_gutenberg_wrapper(sample)
        self.assertIn("Chapter 1.", stripped)
        self.assertNotIn("header boilerplate", stripped)
        self.assertNotIn("trademark footer", stripped)

        reg = SourceRegister.load(REGISTER_PATH)
        with self.assertRaises(SourceApprovalError):
            ProjectGutenbergAdapter(reg.get("project_gutenberg_us_pd"))

        approved_pg = _make_approved_entry(source_id="pg_approved_test", license_id="Public-Domain")
        book = tmp / "book.txt"
        book.write_text(sample, encoding="utf-8")
        rep = ProjectGutenbergAdapter(approved_pg).ingest_text_file(
            book,
            tmp / "pg.jsonl",
            title="Sample Mechanics",
            author="Historic Author",
            source_url="https://www.gutenberg.org/ebooks/1",
        )
        self.assertEqual(rep.records_accepted, 1)
        rec = next(iter_jsonl_records(tmp / "pg.jsonl"))
        self.assertEqual(rec["license"], "Public-Domain")
        self.assertIn("non-U.S. jurisdiction", rec["international_copyright_note"])
        self.assertNotIn("trademark footer", rec["text"])

    def test_wikimedia_adapter_uses_exlimit_max_and_clamps_batch(self) -> None:
        tmp = self._tmp_dir()
        reg = SourceRegister.load(REGISTER_PATH)
        entry = reg.get("simple_wikipedia_en")
        adapter = WikimediaAPIAdapter(
            entry,
            api_endpoint="https://simple.wikipedia.org/w/api.php",
            request_delay_sec=0.0,
        )
        captured_urls = []

        class _FakeResp:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def read(self) -> bytes:
                return self._payload

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: object) -> None:
                return None

        def _fake_urlopen(req, timeout=20):  # type: ignore[no-untyped-def]
            captured_urls.append(req.full_url)
            body = json.dumps(
                {
                    "query": {
                        "pages": [
                            {
                                "pageid": i + 1,
                                "title": f"Topic {i + 1}",
                                "fullurl": f"https://simple.wikipedia.org/wiki/Topic_{i + 1}",
                                "revisions": [{"revid": 100 + i, "timestamp": "2026-12-19T00:00:00Z"}],
                                "extract": f"Topic {i + 1} explains distinct physical concept #{i + 1}, conservation laws, and units clearly. " * 4,
                            }
                            for i in range(3)
                        ]
                    }
                }
            ).encode("utf-8")
            return _FakeResp(body)

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            rep, _ = adapter.fetch_catalog(
                [("Topic 1", "physics"), ("Topic 2", "physics"), ("Topic 3", "physics")],
                tmp / "wiki.jsonl",
                batch_size=20,
                intro_only=True,
                min_chars=50,
            )
        self.assertEqual(rep.records_accepted, 3)
        self.assertIn("exlimit=max", captured_urls[0])
        self.assertIn("exintro=1", captured_urls[0])

        # Full-text mode clamps effective batch size to 1 so MediaWiki returns every title.
        captured_urls.clear()
        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            adapter.fetch_catalog(
                [("T1", "physics"), ("T2", "physics")],
                tmp / "wiki_full.jsonl",
                batch_size=10,
                intro_only=False,
                min_chars=50,
            )
        self.assertEqual(len(captured_urls), 2)


class TestCleaningAndShardCompatibility(unittest.TestCase):
    def test_clean_educational_text_preserves_structure_and_strips_boilerplate(self) -> None:
        raw = (
            "Main article: Classical mechanics\n"
            "== Kinematics ==\n"
            "Position satisfies x(t) = x_0 + v_0 * t + 0.5 * a * t^2.\n\n"
            "- Velocity: v = dx/dt\n"
            "- Acceleration: a = dv/dt\n\n"
            "def kinetic_energy(m, v):\n"
            "    return 0.5 * m * v * v\n\n"
            "Multilingual note: café, naïve, α + β = γ, 東京.\n\n"
            "== See also ==\n"
            "* Unrelated footer link\n"
            "== References ==\n"
            "* Ref 1\n"
        )
        cleaned, notes = clean_educational_text(raw, min_words=5)
        self.assertIsNotNone(cleaned)
        assert cleaned is not None
        self.assertTrue(notes["boilerplate_stripped"])
        self.assertEqual(notes["nav_lines_removed"], 1)
        self.assertEqual(notes["wiki_headings_normalized"], 1)
        self.assertIn("## Kinematics", cleaned)
        self.assertIn("x(t) = x_0 + v_0 * t + 0.5 * a * t^2", cleaned)
        self.assertIn("def kinetic_energy(m, v):", cleaned)
        self.assertIn("    return 0.5 * m * v * v", cleaned)
        self.assertIn("café, naïve, α + β = γ, 東京", cleaned)
        self.assertNotIn("Unrelated footer link", cleaned)
        self.assertNotIn("Ref 1", cleaned)

    def test_mini_corpus_v3_shards_and_stale_manifest_rejection(self) -> None:
        tmp = ROOT / ".tmp_test_phase10_shards"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))

        docs = [
            {
                "doc_id": f"doc-{i}",
                "source": "brainstine_general_cc0",
                "source_url": "file:///app/applet/data/pretraining/brainstine_general_cc0.jsonl",
                "license": "CC0-1.0",
                "attribution": "Original test prose.",
                "provenance_status": "project_self_asserted",
                "text": f"Document {i}: Physics explains energy, momentum, waves, and thermodynamics in nature.",
            }
            for i in range(12)
        ]
        in_jsonl = tmp / "docs.jsonl"
        in_jsonl.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")

        tok = BrainstineTokenizer.train([d["text"] for d in docs], vocab_size=512, byte_fallback=True)
        reg = SourceRegister.load(REGISTER_PATH).to_dataset_registry()
        out_dir = tmp / "shards"
        build_shards_from_doc_jsonl(in_jsonl, tok, out_dir, tokens_per_shard=256, val_fraction=0.25, seed=7, registry=reg)

        self.assertTrue(validate_dataset_dir(out_dir, expected_vocab_size=tok.vocab_size)["valid"])
        leak = check_split_leakage(out_dir, fail_on_doc_overlap=True)
        self.assertFalse(leak["leakage_detected"])
        self.assertEqual(leak["doc_overlap_count"], 0)

        cfg = BrainstineConfig.colab_starter(vocab_size=tok.vocab_size)
        ver = verify_pretraining_dataset(
            out_dir,
            tokenizer=tok,
            model_config=cfg,
            registry=reg,
            require_documented_permissions=True,
            check_leakage=True,
            require_eos_boundaries=True,
            verify_checksums=True,
        )
        self.assertTrue(ver["verified"])

        # Tamper manifest format_version -> 2 (stale tokenizer) and ensure rejection.
        manifest_path = out_dir / "manifest.json"
        original = json.loads(manifest_path.read_text(encoding="utf-8"))
        stale = json.loads(json.dumps(original))
        stale["tokenizer"]["format_version"] = 2
        manifest_path.write_text(json.dumps(stale, indent=2) + "\n", encoding="utf-8")
        with self.assertRaises(DatasetError):
            verify_pretraining_dataset(out_dir, tokenizer=tok, require_documented_permissions=False, check_leakage=False)

        # Tamper vocab_sha256 and ensure rejection.
        bad_sha = json.loads(json.dumps(original))
        bad_sha["tokenizer"]["vocab_sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(bad_sha, indent=2) + "\n", encoding="utf-8")
        with self.assertRaises(DatasetError):
            verify_pretraining_dataset(out_dir, tokenizer=tok, require_documented_permissions=False, check_leakage=False)


class TestBuiltPhase10Artifacts(unittest.TestCase):
    def test_phase10_shards_milestone_and_license_preservation(self) -> None:
        shards_dir = PHASE10_DIR / "shards"
        tok_path = PHASE10_DIR / "tokenizer_v3.json"
        comp_path = PHASE10_DIR / "corpus_composition_report.json"
        self.assertTrue(shards_dir.is_dir())
        self.assertTrue(tok_path.is_file())
        self.assertTrue(comp_path.is_file())

        tok = BrainstineTokenizer.load(tok_path)
        self.assertEqual(tok.format_version, 3)
        self.assertEqual(tok.vocab_size, 4096)

        reg = SourceRegister.load(REGISTER_PATH).to_dataset_registry()
        cfg = BrainstineConfig.colab_starter(vocab_size=tok.vocab_size)
        ver = verify_pretraining_dataset(
            shards_dir,
            tokenizer=tok,
            model_config=cfg,
            registry=reg,
            require_documented_permissions=True,
            check_leakage=True,
            require_eos_boundaries=True,
            verify_checksums=True,
        )
        self.assertTrue(ver["verified"])

        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        self.assertTrue(comp["manifest_counts_match_exact"])
        self.assertGreaterEqual(comp["train_tokens_exact"], 100_000)
        self.assertTrue(comp["milestones"]["milestone_100,000_tokens"]["reached"])
        self.assertIn("CC-BY-SA-4.0", comp["by_license_tokens"])
        self.assertIn("CC0-1.0", comp["by_license_tokens"])

    def test_instruction_v2_20_of_20_zero_leakage_and_keywords(self) -> None:
        inst_dir = ROOT / "data" / "instruction"
        # Originals remain untouched (Phase 6 tests rely on 72 / 30).
        orig_train, _ = load_conversation_dataset(inst_dir / "brainstine_sft_train_cc0.jsonl", strict=True)
        orig_val, _ = load_conversation_dataset(inst_dir / "brainstine_sft_val_cc0.jsonl", strict=True)
        self.assertEqual(len(orig_train), 72)
        self.assertEqual(len(orig_val), 30)

        train_v2, _ = load_conversation_dataset(inst_dir / "brainstine_sft_train_v2_cc0.jsonl", strict=True)
        val_v2, _ = load_conversation_dataset(inst_dir / "brainstine_sft_val_v2_cc0.jsonl", strict=True)
        eval_p10, _ = load_conversation_dataset(inst_dir / "brainstine_sft_eval_phase10_cc0.jsonl", strict=True)
        self.assertEqual(len(train_v2), 87)
        self.assertEqual(len(val_v2), 36)
        self.assertEqual(len(eval_p10), 6)

        self.assertEqual({e.task_category for e in train_v2}, set(PHASE6_TASK_CATEGORIES))
        self.assertEqual({e.task_category for e in val_v2}, set(PHASE6_TASK_CATEGORIES))

        report = json.loads((PHASE10_DIR / "instruction_coverage_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["all_zero_leakage"])
        self.assertTrue(report["all_phase10_keywords_aligned"])


if __name__ == "__main__":
    unittest.main()
