#!/usr/bin/env python3
"""Pure-Python integrity, security, determinism, and resume-safety tests for corpus recovery."""

from __future__ import annotations

from array import array
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent

from brainstine.phase8_2_corpus import (
    ALLOWED_OPEN_LICENSES,
    SimHashLSHIndex,
    compute_simhash64,
    materialize_binary_shards,
    sha256_file,
    write_dedup_split_jsonl,
)
from scripts import acquire_1b_corpus as acq
from scripts import recover_corpus_drive as rcd
from training import dataset_integrity_audit as dia


class TestCorpusRecoveryPhase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="brainstine_corpus_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_target_tokenizers_verified_exact_hashes_and_roundtrip(self) -> None:
        bundle = acq.load_and_verify_target_tokenizers()
        self.assertEqual(bundle["v3_15k"]["vocab_size"], 15_000)
        self.assertEqual(bundle["v2_30k"]["vocab_size"], 30_000)
        self.assertEqual(
            bundle["v3_15k"]["vocab_sha256"],
            "ccf40812f2a2292f3a4004f4f644d937ce72f624c33251d4494011ff737f0553",
        )
        self.assertEqual(
            bundle["v2_30k"]["vocab_sha256"],
            "ba8c9425647e3e464ea0be1e23741444cb28963749793bc327e1b1842209ccf5",
        )
        sample = "Brainstine independent corpus recovery check: 3 * 7 = 21."
        for key in ("v3_15k", "v2_30k"):
            tok = bundle[key]["tokenizer"]
            enc = tok.encode(sample, add_bos=True, add_eos=True)
            self.assertEqual(tok.decode(enc, skip_special_tokens=True), sample)

    def test_target_tokenizer_verification_refuses_tampered_hash(self) -> None:
        with self.assertRaises(ValueError):
            acq.load_and_verify_target_tokenizers(
                expected_v3_15k_vocab_sha="0" * 64,
                v3_15k_meta_path=self.tmp / "nonexistent.meta.json",
            )

    def test_acquire_pipeline_no_longer_defaults_to_v3_4k(self) -> None:
        src = (REPO_ROOT / "scripts/acquire_1b_corpus.py").read_text(encoding="utf-8")
        self.assertNotIn("DEFAULT_TOK_PATH =", src)
        self.assertIn("V3_15K_TOK_PATH", src)
        self.assertIn("V2_30K_TOK_PATH", src)
        self.assertIn('"counted_toward_v3_15k_or_v2_30k_targets": False', src)
        self.assertIn("_atomic_write_json", src)

    def test_sqlite_ledger_migrates_legacy_schema(self) -> None:
        db = self.tmp / "legacy.sqlite"
        con = sqlite3.connect(str(db))
        con.execute(
            """
            CREATE TABLE doc_hashes (
                hash BLOB PRIMARY KEY,
                split TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                source TEXT NOT NULL,
                source_url TEXT NOT NULL,
                license TEXT NOT NULL,
                subject TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                acquired_at_utc TEXT NOT NULL
            ) WITHOUT ROWID
            """
        )
        con.commit()
        con.close()

        con2 = acq._init_new_ledger(db)
        cols = {row[1] for row in con2.execute("PRAGMA table_info(doc_hashes)").fetchall()}
        con2.close()
        self.assertIn("token_count_v3_15k", cols)
        self.assertIn("token_count_v2_30k", cols)
        self.assertIn("norm_hash_hex", cols)

    def test_exact_and_near_duplicate_detection(self) -> None:
        t1 = "Photosynthesis converts sunlight into chemical energy inside chloroplasts across green plants and algae."
        t2 = "Photosynthesis converts sunlight into chemical energy inside chloroplasts across green plants and algae!"
        t3 = "Quantum mechanics describes wavefunctions, superposition, eigenvalues, and probability amplitudes of subatomic particles."
        h1 = compute_simhash64(t1)
        h2 = compute_simhash64(t2)
        h3 = compute_simhash64(t3)
        lsh = SimHashLSHIndex(max_distance=3)
        lsh.add(h1)
        self.assertTrue(lsh.has_near_duplicate(h2))
        self.assertFalse(lsh.has_near_duplicate(h3))

    def test_license_allowlist_strict(self) -> None:
        for ok_lic in ("CC-BY-SA-4.0", "CC-BY-4.0", "CC0-1.0", "Public Domain"):
            self.assertIn(ok_lic, acq.ALLOWED_LICENSES)
            self.assertIn(ok_lic, ALLOWED_OPEN_LICENSES)
        for bad_lic in ("All Rights Reserved", "NC-ND", "proprietary", "GPL-only-restricted"):
            self.assertNotIn(bad_lic, acq.ALLOWED_LICENSES)
            self.assertNotIn(bad_lic, ALLOWED_OPEN_LICENSES)

    def test_deterministic_binary_shard_rebuild_byte_identical(self) -> None:
        bundle = acq.load_and_verify_target_tokenizers()
        docs_order_a = {
            "train": [
                {"doc_id": "d_b", "content_sha256": "b" * 64, "text": "Gravity pulls massive objects together.", "domains": ["physics"]},
                {"doc_id": "d_a", "content_sha256": "a" * 64, "text": "Water freezes at zero degrees Celsius.", "domains": ["chemistry"]},
            ],
            "val": [
                {"doc_id": "v_1", "content_sha256": "c" * 64, "text": "A prime number has exactly two positive divisors.", "domains": ["mathematics"]},
            ],
            "test": [
                {"doc_id": "t_1", "content_sha256": "d" * 64, "text": "Hash tables offer average constant-time lookup.", "domains": ["computer_science"]},
            ],
        }
        docs_order_b = {
            "train": list(reversed(docs_order_a["train"])),
            "val": list(docs_order_a["val"]),
            "test": list(docs_order_a["test"]),
        }
        for label in ("v3_15k", "v2_30k"):
            tok = bundle[label]["tokenizer"]
            dir_a = self.tmp / f"{label}_a"
            dir_b = self.tmp / f"{label}_b"
            m_a = materialize_binary_shards(docs_order_a, tok, dir_a, tokenizer_label=label, shard_size_tokens=1024, deterministic_sort=True)
            m_b = materialize_binary_shards(docs_order_b, tok, dir_b, tokenizer_label=label, shard_size_tokens=1024, deterministic_sort=True)
            for split in ("train", "val", "test"):
                self.assertEqual(m_a["splits"][split]["total_tokens"], m_b["splits"][split]["total_tokens"])
                sha_a = sha256_file(dir_a / split / "shard_0000.bin")
                sha_b = sha256_file(dir_b / split / "shard_0000.bin")
                self.assertEqual(sha_a, sha_b)
                sidecar_sha = (dir_a / split / "shard_0000.bin.sha256").read_text(encoding="utf-8").split()[0]
                self.assertEqual(sidecar_sha, sha_a)

    def test_audit_catches_missing_train_split_missing_shards_and_sidecar_corruption(self) -> None:
        # 1. Missing train split must NEVER report leakage_free=True
        fake_root = self.tmp / "fake_repo"
        (fake_root / "data/phase8_2/dedup").mkdir(parents=True)
        write_dedup_split_jsonl(
            {
                "val": [{"doc_id": "v1", "text": "validation text sample", "license": "CC0-1.0", "simhash64": "000000000000000f"}],
                "test": [{"doc_id": "t1", "text": "test text sample", "license": "CC0-1.0", "simhash64": "ffffffff00000000"}],
            },
            fake_root / "data/phase8_2/dedup",
        )
        orig_root = dia.REPO_ROOT
        try:
            dia.REPO_ROOT = fake_root
            audit_missing = dia.run_dataset_integrity_audit(write_mm_manifest=False)
        finally:
            dia.REPO_ROOT = orig_root
        self.assertFalse(audit_missing["corpus_recovery_gate"]["all_splits_present"])
        self.assertFalse(audit_missing["text_corpus_splits"]["leakage_checks"]["leakage_free"])
        self.assertFalse(audit_missing["corpus_recovery_gate"]["recovery_complete"])

        # 2. Missing .bin shard with manifest present must fail manifest & range checks
        sdir = self.tmp / "missing_bin_shards"
        (sdir / "train").mkdir(parents=True)
        (sdir / "train/manifest.json").write_text(
            json.dumps({
                "total_tokens": 1000,
                "tokenizer_vocab_sha256": "ccf40812f2a2292f3a4004f4f644d937ce72f624c33251d4494011ff737f0553",
                "shards": [{"filename": "shard_0000.bin", "path": "shard_0000.bin", "sha256": "a" * 64}],
            }),
            encoding="utf-8",
        )
        tok_audit = dia._audit_tokenizer(
            "v3_15k", "v3",
            REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v3_15k.json",
            sdir,
            120_000_000,
        )
        self.assertFalse(tok_audit["all_shard_manifests_match"])
        self.assertFalse(tok_audit["all_shard_token_ids_in_range"])
        self.assertFalse(tok_audit["target_met"])
        self.assertEqual(tok_audit["shards"]["splits"]["train"]["missing_shards"], 1)

        # 3. Corrupt sidecar and out-of-range uint16 token ID must fail
        bad_dir = self.tmp / "bad_shards"
        for sp in ("train", "val", "test"):
            sd = bad_dir / sp
            sd.mkdir(parents=True)
            vals = array("H", [10, 20, 40000 if sp == "train" else 30])
            bp = sd / "shard_0000.bin"
            bp.write_bytes(vals.tobytes())
            digest = sha256_file(bp)
            (sd / "shard_0000.bin.sha256").write_text(
                ("0" * 64 if sp == "train" else digest) + "  shard_0000.bin\n",
                encoding="utf-8",
            )
            (sd / "manifest.json").write_text(
                json.dumps({
                    "total_tokens": 3,
                    "tokenizer_vocab_sha256": "ccf40812f2a2292f3a4004f4f644d937ce72f624c33251d4494011ff737f0553",
                    "shards": [{"filename": "shard_0000.bin", "path": str(bp), "sha256": digest}],
                }),
                encoding="utf-8",
            )
        bad_audit = dia._audit_tokenizer(
            "v3_15k", "v3",
            REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v3_15k.json",
            bad_dir,
            120_000_000,
        )
        self.assertEqual(bad_audit["shards"]["splits"]["train"]["sidecar_mismatches"], 1)
        self.assertEqual(bad_audit["shards"]["splits"]["train"]["out_of_range_token_ids"], 1)
        self.assertFalse(bad_audit["all_shard_manifests_match"])
        self.assertFalse(bad_audit["all_shard_token_ids_in_range"])

    def test_audit_catches_cross_split_simhash_near_duplicate(self) -> None:
        self.assertEqual(dia._count_simhash_near_overlap([0b1111], [0b1110], max_hamming=3), 1)
        self.assertEqual(dia._count_simhash_near_overlap([0xFFFF000000000000], [0x000000000000FFFF], max_hamming=3), 0)

    def test_single_eos_boundary_prevents_double_eos_and_matches_counter(self) -> None:
        bundle = acq.load_and_verify_target_tokenizers()
        docs = {
            "train": [
                {"doc_id": "d1", "content_sha256": "1" * 64, "text": "Thermodynamics studies heat, work, and entropy."},
                {"doc_id": "d2", "content_sha256": "2" * 64, "text": "Prime numbers are divisible only by one and themselves."},
            ],
            "val": [
                {"doc_id": "v1", "content_sha256": "3" * 64, "text": "Electromagnetism unifies electricity and magnetism."},
            ],
            "test": [
                {"doc_id": "t1", "content_sha256": "4" * 64, "text": "DNA carries genetic instructions for living organisms."},
            ],
        }
        for label in ("v3_15k", "v2_30k"):
            tok = bundle[label]["tokenizer"]
            sdir = self.tmp / f"eos_{label}"
            man = materialize_binary_shards(docs, tok, sdir, tokenizer_label=label, shard_size_tokens=2048)
            self.assertTrue(man["splits"]["train"]["double_eos_protected"])
            expected_train = sum(acq._count_tokens_with_single_eos(tok, d["text"])[0] for d in docs["train"])
            self.assertEqual(man["splits"]["train"]["total_tokens"], expected_train)
            audited = dia._audit_tokenizer(
                label,
                "v3" if label == "v3_15k" else "v2",
                REPO_ROOT / f"data/phase8_3/tokenizers/tokenizer_{label}.json",
                sdir,
                120_000_000 if label == "v3_15k" else 100_000_000,
            )
            sp_train = audited["shards"]["splits"]["train"]
            self.assertEqual(sp_train["double_eos_count"], 0)
            self.assertEqual(sp_train["eos_tokens_counted"], 2)
            self.assertTrue(sp_train["eos_matches_one_per_doc"])

    def test_rightsinfo_license_parser_rejects_unverified_and_disallowed(self) -> None:
        self.assertEqual(
            acq._parse_rightsinfo_license("https://creativecommons.org/licenses/by-sa/4.0/deed.en", "CC BY-SA 4.0"),
            "CC-BY-SA-4.0",
        )
        self.assertEqual(
            acq._parse_rightsinfo_license("https://creativecommons.org/licenses/by/4.0/", ""),
            "CC-BY-4.0",
        )
        self.assertIsNone(acq._parse_rightsinfo_license("", "All Rights Reserved"))
        self.assertIsNone(acq._parse_rightsinfo_license("https://creativecommons.org/licenses/by-nc-sa/4.0/", "CC BY-NC-SA 4.0"))

    def test_interrupted_stream_and_ledger_recovery_zero_double_counting(self) -> None:
        bundle = acq.load_and_verify_target_tokenizers()
        tok15 = bundle["v3_15k"]["tokenizer"]
        tok30 = bundle["v2_30k"]["tokenizer"]
        jsonl = self.tmp / "stream.jsonl"
        quar = self.tmp / "quarantine.jsonl"
        ledger = self.tmp / "ledger.sqlite"
        rec_ok = {"doc_id": "ok1", "text": "Conservation of energy states total energy remains constant.", "license": "CC-BY-SA-4.0", "split": "train"}
        rec_bad_lic = {"doc_id": "bad1", "text": "Proprietary content.", "license": "All Rights Reserved", "split": "train"}
        jsonl.write_text(
            json.dumps(rec_ok) + "\n"
            + json.dumps(rec_ok) + "\n"
            + json.dumps(rec_bad_lic) + "\n"
            + '{"doc_id": "trunc", "text": "cut off mid write\n',
            encoding="utf-8",
        )

        first = acq._recover_interrupted_stream_and_ledger(
            jsonl_path=jsonl, quarantine_path=quar, ledger_path=ledger, tok_v3_15k=tok15, tok_v2_30k=tok30
        )
        self.assertEqual(first["valid_stream_records"], 1)
        self.assertEqual(first["quarantined_corrupt_lines"], 2)
        self.assertEqual(first["deduped_stream_lines"], 1)
        self.assertEqual(first["reconciled_sqlite_inserts"], 1)

        second = acq._recover_interrupted_stream_and_ledger(
            jsonl_path=jsonl, quarantine_path=quar, ledger_path=ledger, tok_v3_15k=tok15, tok_v2_30k=tok30
        )
        self.assertEqual(second["valid_stream_records"], 1)
        self.assertEqual(second["reconciled_sqlite_inserts"], 0)
        self.assertEqual(second["repaired_sqlite_token_counts"], 0)
        con = sqlite3.connect(str(ledger))
        cnt = con.execute("SELECT COUNT(*) FROM doc_hashes").fetchone()[0]
        con.close()
        self.assertEqual(cnt, 1)

    def test_drive_restore_never_downgrades_larger_local_file_and_verifies_sha256(self) -> None:
        local_dir = self.tmp / "local_c1b"
        drive_dir = self.tmp / "drive_c1b"
        repo_dir = self.tmp / "repo"
        (local_dir / "fetched").mkdir(parents=True)
        (drive_dir / "fetched").mkdir(parents=True)
        (repo_dir / "data/phase8_2/dedup").mkdir(parents=True)

        local_jsonl = local_dir / "fetched/wikimedia_1b_stream.jsonl"
        drive_jsonl = drive_dir / "fetched/wikimedia_1b_stream.jsonl"
        local_jsonl.write_text('{"doc_id":"a","text":"much larger local record payload"}\n', encoding="utf-8")
        drive_jsonl.write_text('{"doc_id":"a"}\n', encoding="utf-8")

        res = rcd.restore_from_drive(local_dir, drive_dir, repo_dir)
        self.assertEqual(res["files_restored"], 0)
        self.assertIn("much larger local record payload", local_jsonl.read_text(encoding="utf-8"))

        # Syncing to drive updates drive directory cleanly with matching SHA-256
        synced = rcd.sync_corpus_state_to_drive(local_dir, drive_dir)
        self.assertEqual(synced, 1)
        self.assertEqual(sha256_file(local_jsonl), sha256_file(drive_jsonl))

        chk_ok = rcd.verify_drive_backup_checksums(local_corpus_dir=local_dir, drive_corpus_dir=drive_dir, repo_root=repo_dir)
        self.assertTrue(chk_ok["all_sha256_verified"])
        self.assertEqual(chk_ok["verified_files_count"], 1)

        drive_jsonl.write_text('{"doc_id":"tampered"}\n', encoding="utf-8")
        chk_bad = rcd.verify_drive_backup_checksums(local_corpus_dir=local_dir, drive_corpus_dir=drive_dir, repo_root=repo_dir)
        self.assertFalse(chk_bad["all_sha256_verified"])
        self.assertEqual(len(chk_bad["mismatches"]), 1)

    def test_notebook_safety_gates_and_drive_corpus_recovery_wiring(self) -> None:
        nb = json.loads((REPO_ROOT / "notebooks/brainstine_final_pretraining.ipynb").read_text(encoding="utf-8"))
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        for src in code_cells:
            ast.parse(src)
        full = "\n".join(code_cells)
        self.assertIn("BRAINSTINE COLAB DIAGNOSTIC", code_cells[0])
        for gate in (
            "EXPAND_CORPUS_NOW = False",
            "AUTO_BOOTSTRAP_INCOMPLETE_CORPUS = False",
            "ALLOW_REDUCED_CORPUS = False",
            "RUN_LONG_TRAINING = False",
        ):
            self.assertIn(gate, full)
        self.assertIn("scripts/recover_corpus_drive.py", full)
        self.assertIn("corpus_recovery_gate", full)
        self.assertIn("both_tokenizer_hashes_verified", full)
        self.assertIn("both_shard_sets_verified", full)
        self.assertIn("double_eos_detected", full)
        self.assertIn("verify_drive_backup_checksums", full)
        self.assertIn("120_000_000", full)
        self.assertIn("100_000_000", full)


if __name__ == "__main__":
    unittest.main(verbosity=2)

