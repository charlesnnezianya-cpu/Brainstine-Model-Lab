"""Phase 15 comprehensive tests for 10B-token corpus engineering, SQLite dedup,
resilient acquisition, 3-way split isolation, storage math, quality reports,
and strictly verified progress tracking.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine import (
    AUTHORITATIVE_CORPUS_TARGET_TOKENS,
    OFFICIAL_CORPUS_MILESTONES,
    SQLiteHashLedger,
    ShardConflictError,
    SourceRegister,
    SplitLeakageError,
    StreamingShardWriter,
    build_shards_from_doc_jsonl,
    compute_corpus_progress_report,
    compute_corpus_quality_report,
    estimate_all_milestones_storage,
    estimate_corpus_storage_detailed,
    normalize_doc_sha256_bytes,
    render_progress_report_markdown,
    split_documents_jsonl,
    validate_dataset_dir,
)
from brainstine.corpus_engineering import WikimediaAPIAdapter
from brainstine.tokenizer import BrainstineTokenizer


def _load_tokenizer() -> BrainstineTokenizer:
    return BrainstineTokenizer.load(ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json")


def _sample_doc(idx: int, text: str | None = None, **extra: object) -> dict:
    body = text or (
        f"Article {idx}: Thermodynamics, linear algebra, and software testing verify reproducibility. "
        f"Unique identifier token {idx * 1009}."
    )
    rec = {
        "doc_id": f"test:{idx}",
        "source": "brainstine_general_cc0",
        "source_url": "https://example.org/cc0",
        "license": "CC0-1.0",
        "attribution": "Brainstine Model Lab CC0 Test Fixture",
        "language": "en",
        "domain": "mathematics" if idx % 2 == 0 else "physics",
        "text": body,
    }
    rec.update(extra)
    return rec


class TestSQLiteHashLedger(unittest.TestCase):
    def test_exact_dedup_persistence_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "dedup.sqlite"
            d1 = normalize_doc_sha256_bytes("Hello   world\nfrom Brainstine.")
            d2 = normalize_doc_sha256_bytes("Hello world from Brainstine.")
            self.assertEqual(d1, d2)

            with SQLiteHashLedger(db) as ledger:
                ins, skip = ledger.add_batch(
                    [
                        (d1, "train", {"doc_id": "doc-1", "source": "s1", "license": "CC0-1.0", "token_count": 12}),
                        (d2, "train", {"doc_id": "doc-1-dup"}),
                    ]
                )
                self.assertEqual((ins, skip), (1, 1))
                self.assertTrue(ledger.contains(d1, split="train"))
                self.assertFalse(ledger.contains(d1, split="val"))

            # Reopen and verify persistence + integrity check.
            with SQLiteHashLedger(db) as ledger:
                info = ledger.verify_integrity()
                self.assertTrue(info["integrity_ok"])
                self.assertEqual(info["total_hashes"], 1)
                self.assertEqual(info["split_counts"], {"train": 1, "val": 0, "test": 0})
                self.assertGreater(info["disk_size_bytes"], 0)

    def test_rollback_on_cross_split_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "dedup.sqlite"
            h_train = hashlib.sha256(b"train-doc").digest()
            h_new = hashlib.sha256(b"new-val-doc").digest()

            with SQLiteHashLedger(db) as ledger:
                ledger.add_hashes([h_train], split="train")
                with self.assertRaises(SplitLeakageError):
                    # First entry succeeds inside tx, second triggers cross-split conflict -> full rollback.
                    ledger.add_hashes([h_new, h_train], split="val", reject_cross_split=True)
                self.assertFalse(ledger.contains(h_new))
                self.assertEqual(ledger.count(), 1)

    def test_idempotent_legacy_hex_migration_preserves_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hex_path = Path(tmp) / ".committed_hashes_train.hex"
            h1 = hashlib.sha256(b"legacy-1").digest()
            h2 = hashlib.sha256(b"legacy-2").digest()
            original = f"{h1.hex()}\n{h2.hex()}\nnot-a-valid-hash\n"
            hex_path.write_text(original, encoding="utf-8")

            db = Path(tmp) / ".dedup_ledger.sqlite"
            with SQLiteHashLedger(db) as ledger:
                imported_first = ledger.migrate_hex_ledger(hex_path, split="train")
                imported_second = ledger.migrate_hex_ledger(hex_path, split="train")
                self.assertEqual(imported_first, 2)
                self.assertEqual(imported_second, 0)
                self.assertTrue(ledger.contains(h1, split="train"))
                self.assertTrue(ledger.contains(h2, split="train"))

            # Original hex file must remain untouched.
            self.assertEqual(hex_path.read_text(encoding="utf-8"), original)

    def test_streaming_writer_auto_migrates_legacy_hex_and_blocks_cross_split(self) -> None:
        tok = _load_tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "shards"
            out_dir.mkdir(parents=True)
            doc_existing = _sample_doc(1)
            legacy_digest = normalize_doc_sha256_bytes(doc_existing["text"])
            (out_dir / ".committed_hashes_train.hex").write_text(legacy_digest.hex() + "\n", encoding="utf-8")

            w = StreamingShardWriter(
                output_dir=out_dir,
                tokenizer=tok,
                tokens_per_shard=4096,
                max_buffer_tokens=2048,
                resume=True,
                deduplicate=True,
            )
            # Duplicate inside same split is skipped (returns 0 tokens written).
            self.assertEqual(w.add_document(doc_existing, split="train"), 0)
            # Same document attempted in val split raises ShardConflictError.
            with self.assertRaises(ShardConflictError):
                w.add_document(doc_existing, split="val")
            # Distinct document succeeds and records provenance in SQLite.
            self.assertGreater(w.add_document(_sample_doc(2), split="train"), 0)
            w.finalize()

            with SQLiteHashLedger(out_dir / ".dedup_ledger.sqlite") as ledger:
                info = ledger.verify_integrity()
                self.assertTrue(info["integrity_ok"])
                self.assertEqual(info["total_hashes"], 2)


class TestThreeWaySplitAndRecovery(unittest.TestCase):
    def test_deterministic_three_way_split_and_incremental_stability(self) -> None:
        tok = _load_tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            in_jsonl = tpath / "docs.jsonl"
            docs1 = [_sample_doc(i) for i in range(60)]
            in_jsonl.write_text("\n".join(json.dumps(d) for d in docs1) + "\n", encoding="utf-8")

            shards_dir = tpath / "shards"
            res1 = build_shards_from_doc_jsonl(
                input_jsonl=in_jsonl,
                tokenizer=tok,
                output_dir=shards_dir,
                tokens_per_shard=4096,
                val_fraction=0.15,
                test_fraction=0.15,
                seed=42,
                resume=True,
                deduplicate=True,
            )
            manifest1 = json.loads(Path(res1["manifest_path"]).read_text(encoding="utf-8"))
            self.assertIn("train", manifest1["splits"])
            self.assertIn("val", manifest1["splits"])
            self.assertIn("test", manifest1["splits"])
            self.assertGreater(manifest1["total_train_tokens"], 0)
            self.assertGreater(manifest1["total_val_tokens"], 0)
            self.assertGreater(manifest1["total_test_tokens"], 0)

            val_res = validate_dataset_dir(shards_dir, verify_checksums=True)
            self.assertIn("train", val_res["splits"])
            self.assertIn("val", val_res["splits"])
            self.assertIn("test", val_res["splits"])

            # Verify zero overlap across train/val/test split files.
            split_hashes = {}
            for sp in ("train", "val", "test"):
                recs = [json.loads(line) for line in (shards_dir / "splits" / f"{sp}_docs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
                split_hashes[sp] = {normalize_doc_sha256_bytes(r["text"]) for r in recs}
            self.assertFalse(split_hashes["train"] & split_hashes["val"])
            self.assertFalse(split_hashes["train"] & split_hashes["test"])
            self.assertFalse(split_hashes["val"] & split_hashes["test"])

            # Append 10 new documents and re-run resume: prior split assignments must never drift.
            docs2 = docs1 + [_sample_doc(i) for i in range(60, 70)]
            in_jsonl.write_text("\n".join(json.dumps(d) for d in docs2) + "\n", encoding="utf-8")
            res2 = build_shards_from_doc_jsonl(
                input_jsonl=in_jsonl,
                tokenizer=tok,
                output_dir=shards_dir,
                tokens_per_shard=4096,
                val_fraction=0.15,
                test_fraction=0.15,
                seed=999,  # Different seed must NOT move previously locked docs!
                resume=True,
                deduplicate=True,
            )
            manifest2 = json.loads(Path(res2["manifest_path"]).read_text(encoding="utf-8"))
            self.assertGreater(manifest2["total_train_tokens"], manifest1["total_train_tokens"])
            for sp in ("train", "val", "test"):
                recs2 = [json.loads(line) for line in (shards_dir / "splits" / f"{sp}_docs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
                hashes2 = {normalize_doc_sha256_bytes(r["text"]) for r in recs2}
                self.assertTrue(split_hashes[sp].issubset(hashes2))

    def test_interrupted_split_does_not_skip_unsharded_docs(self) -> None:
        tok = _load_tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            in_jsonl = tpath / "docs.jsonl"
            docs = [_sample_doc(i) for i in range(10)]
            in_jsonl.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")
            splits_dir = tpath / "shards" / "splits"

            # Simulate crash AFTER splitting into splits/ but BEFORE shard writing.
            split_documents_jsonl(
                in_jsonl,
                splits_dir,
                val_fraction=0.2,
                test_fraction=0.2,
                seed=42,
                preserve_existing=True,
            )
            self.assertTrue((splits_dir / ".split_ledger.sqlite").is_file())
            self.assertFalse((tpath / "shards" / ".dedup_ledger.sqlite").exists())

            # Now complete sharding; all 10 docs must still be committed into shards.
            build_shards_from_doc_jsonl(
                input_jsonl=in_jsonl,
                tokenizer=tok,
                output_dir=tpath / "shards",
                tokens_per_shard=4096,
                val_fraction=0.2,
                test_fraction=0.2,
                seed=42,
                resume=True,
                deduplicate=True,
            )
            with SQLiteHashLedger(tpath / "shards" / ".dedup_ledger.sqlite") as ledger:
                self.assertEqual(ledger.count(), 10)


class TestResilientWikimediaAdapter(unittest.TestCase):
    def _make_adapter(self) -> WikimediaAPIAdapter:
        reg = SourceRegister.load(ROOT / "data" / "registry" / "brainstine_source_register.json")
        return WikimediaAPIAdapter(
            reg.get("simple_wikipedia_en"),
            api_endpoint="https://simple.wikipedia.org/w/api.php",
            request_delay_sec=0.0,
            timeout_sec=5,
            max_retries=2,
            backoff_base_sec=0.0,
        )

    def test_retries_transient_http_503_and_succeeds(self) -> None:
        adapter = self._make_adapter()
        payload = {
            "query": {
                "pages": [
                    {
                        "pageid": 101,
                        "title": "Linear algebra",
                        "fullurl": "https://simple.wikipedia.org/wiki/Linear_algebra",
                        "revisions": [{"revid": 555, "timestamp": "2026-01-01T00:00:00Z"}],
                        "extract": "Linear algebra studies vectors, matrices, linear maps, and vector spaces. " * 6,
                    }
                ]
            }
        }
        good_resp = MagicMock()
        good_resp.read.return_value = json.dumps(payload).encode("utf-8")
        good_resp.__enter__.return_value = good_resp
        good_resp.__exit__.return_value = False

        err_503 = urllib.error.HTTPError(
            url="https://simple.wikipedia.org/w/api.php",
            code=503,
            msg="Service Unavailable",
            hdrs=None,
            fp=io.BytesIO(b""),
        )
        with patch("urllib.request.urlopen", side_effect=[err_503, good_resp]) as mock_open:
            pages, nbytes = adapter._fetch_batch(["Linear algebra"], intro_only=True)
            self.assertEqual(mock_open.call_count, 2)
            self.assertEqual(len(pages), 1)
            self.assertGreater(nbytes, 0)

    def test_non_retryable_404_fails_immediately(self) -> None:
        adapter = self._make_adapter()
        err_404 = urllib.error.HTTPError(
            url="https://simple.wikipedia.org/w/api.php",
            code=404,
            msg="Not Found",
            hdrs=None,
            fp=io.BytesIO(b""),
        )
        with patch("urllib.request.urlopen", side_effect=err_404) as mock_open:
            with self.assertRaises(urllib.error.HTTPError):
                adapter._fetch_batch(["Missing"], intro_only=True)
            self.assertEqual(mock_open.call_count, 1)

    def test_checkpointed_incremental_append_and_sqlite_dedup(self) -> None:
        adapter = self._make_adapter()
        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = Path(tmp) / "wiki.jsonl"
            ckpt = Path(tmp) / "wiki.ckpt.json"
            fetch_db = Path(tmp) / "fetch_dedup.sqlite"

            def fake_fetch(titles, intro_only=False, **_kwargs):
                if titles == ["Fail topic"]:
                    raise urllib.error.URLError("simulated timeout")
                t = titles[0]
                return (
                    [
                        {
                            "pageid": 1 if t == "Topic A" else 2,
                            "title": t,
                            "fullurl": f"https://simple.wikipedia.org/wiki/{t.replace(' ', '_')}",
                            "revisions": [{"revid": 10, "timestamp": "2026-01-01T00:00:00Z"}],
                            "extract": f"{t} detailed educational content for testing resumable streaming append. " * 6,
                        }
                    ],
                    300,
                )

            with SQLiteHashLedger(fetch_db) as ledger:
                with patch.object(adapter, "_fetch_batch", side_effect=fake_fetch):
                    rep1, dl1 = adapter.fetch_catalog(
                        [("Topic A", "mathematics"), ("Fail topic", "physics")],
                        output_jsonl=out_jsonl,
                        batch_size=1,
                        intro_only=True,
                        checkpoint_path=ckpt,
                        dedup_ledger=ledger,
                        min_chars=40,
                    )
                    self.assertEqual(rep1.records_accepted, 1)
                    self.assertEqual(dl1, 300)
                    self.assertTrue(len(rep1.errors) >= 1)
                    self.assertTrue(ckpt.is_file())
                    saved_ckpt = json.loads(ckpt.read_text(encoding="utf-8"))
                    self.assertIn("fail topic", saved_ckpt["failed_titles"])

                    # Second run must skip Topic A and append Topic B without rewriting/losing Topic A.
                    rep2, dl2 = adapter.fetch_catalog(
                        [("Topic A", "mathematics"), ("Topic B", "physics")],
                        output_jsonl=out_jsonl,
                        batch_size=1,
                        intro_only=True,
                        checkpoint_path=ckpt,
                        dedup_ledger=ledger,
                        min_chars=40,
                    )
                    self.assertEqual(rep2.records_accepted, 1)
                    self.assertEqual(dl2, 300)

            lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual([r["title"] for r in lines], ["Topic A", "Topic B"])


class TestStorageQualityAndProgressReports(unittest.TestCase):
    def test_detailed_storage_calculator_and_all_milestones(self) -> None:
        est = estimate_corpus_storage_detailed(
            target_tokens=AUTHORITATIVE_CORPUS_TARGET_TOKENS,
            available_disk_bytes=10_000_000_000,
        )
        self.assertEqual(est["target_train_tokens"], 10_000_000_000)
        self.assertEqual(len(est["components"]), 12)
        # Verify exact binary train shard math: 10B * 2 bytes + 10,000 * 28 bytes.
        expected_train_bytes = 10_000_000_000 * 2 + 10_000 * 28
        self.assertEqual(est["components"]["binary_train_shards"]["bytes"], expected_train_bytes)
        self.assertAlmostEqual(est["components"]["binary_train_shards"]["gb"], 20.0003, places=3)
        self.assertAlmostEqual(est["components"]["binary_train_shards"]["gib"], 18.6267, places=3)
        self.assertFalse(est["preflight"]["google_drive_free_15gb_fits_shards_only"])
        self.assertFalse(est["preflight"]["google_drive_free_15gb_fits_streaming"])
        self.assertFalse(est["preflight"]["streaming_fits_available_disk"])

        all_m = estimate_all_milestones_storage()
        self.assertEqual(len(all_m["milestones"]), len(OFFICIAL_CORPUS_MILESTONES))

    def test_progress_report_excludes_corrupted_shard_and_val_test(self) -> None:
        tok = _load_tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            in_jsonl = tpath / "docs.jsonl"
            docs = [_sample_doc(i) for i in range(25)]
            in_jsonl.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")
            shards_dir = tpath / "shards"

            build_res = build_shards_from_doc_jsonl(
                input_jsonl=in_jsonl,
                tokenizer=tok,
                output_dir=shards_dir,
                tokens_per_shard=4096,
                val_fraction=0.2,
                test_fraction=0.2,
                seed=42,
            )
            manifest = json.loads(Path(build_res["manifest_path"]).read_text(encoding="utf-8"))
            ckpt = tpath / "fetch.ckpt.json"
            ckpt.write_text(
                json.dumps(
                    {
                        "records_read_total": 30,
                        "records_accepted_total": 25,
                        "records_rejected_total": 2,
                        "records_duplicate_total": 3,
                        "updated_at_utc": "2026-12-20T00:00:00+00:00",
                    }
                ),
                encoding="utf-8",
            )
            good = compute_corpus_progress_report(
                shards_dir,
                acquisition_checkpoint_path=ckpt,
                verify_shards=True,
            )
            self.assertTrue(good["manifest_valid"])
            self.assertEqual(good["verified_train_tokens"], manifest["total_train_tokens"])
            self.assertEqual(good["verified_val_tokens"], manifest["total_val_tokens"])
            self.assertEqual(good["verified_test_tokens"], manifest["total_test_tokens"])
            self.assertEqual(good["total_verified_tokens"], good["verified_train_tokens"] + good["verified_val_tokens"] + good["verified_test_tokens"])
            self.assertEqual(good["rejected_documents"], 2)
            self.assertEqual(good["duplicate_documents"], 3)
            self.assertEqual(good["current_milestone"], 0)
            self.assertEqual(good["next_milestone"], 1_000_000)
            md = render_progress_report_markdown(good)
            self.assertIn("Verified Training Tokens", md)

            # Corrupt a train shard byte and confirm it is excluded from verified counts!
            train_shard_name = manifest["splits"]["train"][0]["filename"]
            shard_file = shards_dir / train_shard_name
            raw = bytearray(shard_file.read_bytes())
            raw[-1] ^= 0xFF
            shard_file.write_bytes(bytes(raw))

            bad = compute_corpus_progress_report(shards_dir, verify_shards=True)
            self.assertFalse(bad["manifest_valid"])
            self.assertEqual(bad["verified_train_tokens"], 0)
            self.assertEqual(len(bad["corrupted_or_unverified_shards"]), 1)
            self.assertEqual(bad["corrupted_or_unverified_shards"][0]["reason"], "sha256_mismatch")

    def test_quality_report_emits_transparent_warnings(self) -> None:
        tok = _load_tokenizer()
        reg = SourceRegister.load(ROOT / "data" / "registry" / "brainstine_source_register.json")
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "ds"
            splits = ds_dir / "splits"
            splits.mkdir(parents=True)
            bad_doc = {"text": "Short text.", "source": "common_crawl_raw", "license": "", "language": "en"}
            (splits / "train_docs.jsonl").write_text(json.dumps(bad_doc) + "\n", encoding="utf-8")
            (splits / "val_docs.jsonl").write_text("", encoding="utf-8")

            qr = compute_corpus_quality_report(ds_dir, tok, source_register=reg)
            self.assertEqual(qr["missing_license_documents"], 1)
            self.assertEqual(qr["missing_attribution_documents"], 1)
            joined = " | ".join(qr["warnings"])
            self.assertIn("Validation split is empty", joined)
            self.assertIn("Test split is absent", joined)
            self.assertIn("Unapproved sources detected", joined)
            self.assertIn("missing explicit license", joined)

    def test_preserved_phase10_to_14_datasets_and_checkpoints(self) -> None:
        for rel in (
            "data/corpus_phase10/shards",
            "data/corpus_phase11/shards",
            "data/corpus_phase13/shards",
            "data/corpus_phase14/shards",
        ):
            res = validate_dataset_dir(ROOT / rel, verify_checksums=True)
            self.assertIn("train", res["splits"], f"{rel} missing train split: {res}")
            self.assertGreater(res["splits"]["train"]["num_tokens"], 0)
        for ckpt in (
            "data/corpus_phase11/pilot_test_ckpt/brainstine_step_000005.pt",
            "data/corpus_phase13/progress_pilot_ckpt/brainstine_step_000010.pt",
        ):
            self.assertTrue((ROOT / ckpt).is_file(), f"Missing checkpoint {ckpt}")


if __name__ == "__main__":
    unittest.main()
