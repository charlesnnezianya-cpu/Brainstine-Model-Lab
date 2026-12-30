#!/usr/bin/env python3
"""Pure-Python tests for LIGHTNING persistent-Drive corpus expansion, staging, promotion, and audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from brainstine.phase8_2_corpus import collect_and_deduplicate_local_corpus
from brainstine.tokenizer import BrainstineTokenizer
from scripts.build_shards_streaming import (
    build_shards_streaming,
    verify_shard_dir,
)
from training import dataset_integrity_audit as dia

REPO_ROOT = Path(__file__).resolve().parent.parent
TOK_V3_15K = REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v3_15k.json"
EXPECTED_V3_15K_SHA = "ccf40812f2a2292f3a4004f4f644d937ce72f624c33251d4494011ff737f0553"
EXPECTED_V2_30K_SHA = "ba8c9425647e3e464ea0be1e23741444cb28963749793bc327e1b1842209ccf5"


def _concat_split_bytes(split_dir: Path) -> bytes:
    m = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    chunks = []
    for entry in m["shards"]:
        chunks.append((split_dir / entry["filename"]).read_bytes())
    return b"".join(chunks)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class TestDriveExpansionPipeline(unittest.TestCase):
    def test_custom_stream_override_and_locked_held_out_anti_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_repo = root / "repo"
            fake_repo.mkdir()
            locked = root / "drive_dedup"
            _write_jsonl(
                locked / "val_docs.jsonl",
                [{"doc_id": "locked_v1", "license": "CC-BY-SA-4.0", "text": "Photosynthesis uses sunlight and chlorophyll to produce chemical energy in plants."}],
            )
            _write_jsonl(
                locked / "test_docs.jsonl",
                [{"doc_id": "locked_t1", "license": "CC-BY-SA-4.0", "text": "Newton established three classical laws of motion governing forces and acceleration."}],
            )
            stream_p = root / "drive_corpus" / "wikimedia_1b_stream.jsonl"
            _write_jsonl(
                stream_p,
                [
                    # Duplicate of locked val -> must be rejected from train
                    {"doc_id": "leak_v", "split": "train", "license": "CC-BY-SA-4.0", "text": "Photosynthesis uses sunlight and chlorophyll to produce chemical energy in plants."},
                    # Disallowed license -> must be rejected
                    {"doc_id": "bad_lic", "split": "train", "license": "ALL-RIGHTS-RESERVED", "text": "Proprietary textbook content that must never enter training shards or splits."},
                    # Marked val in stream -> must be excluded (only_record_split=train)
                    {"doc_id": "stream_val", "split": "val", "license": "CC-BY-SA-4.0", "text": "Archimedes studied buoyancy, levers, and geometric areas in ancient Syracuse."},
                    # Valid unique train doc
                    {"doc_id": "ok_1", "split": "train", "license": "CC-BY-SA-4.0", "text": "Plate tectonics explains how Earth's lithosphere moves across the upper mantle over geological time."},
                ],
            )
            res = collect_and_deduplicate_local_corpus(
                fake_repo,
                stream_jsonl_override=stream_p,
                locked_split_dir=locked,
            )
            self.assertEqual([d["doc_id"] for d in res["docs_by_split"]["val"]], ["locked_v1"])
            self.assertEqual([d["doc_id"] for d in res["docs_by_split"]["test"]], ["locked_t1"])
            self.assertEqual([d["doc_id"] for d in res["docs_by_split"]["train"]], ["ok_1"])
            self.assertFalse(res["contamination"]["leakage_detected"])
            self.assertGreaterEqual(res["dedup_stats"].get("prevented_train_leakage_exact", 0), 1)
            self.assertGreaterEqual(res["dedup_stats"].get("rejected_disallowed_license", 0), 1)

    def test_streaming_resume_bit_identical_and_atomic_promotion(self) -> None:
        tok = BrainstineTokenizer.load(TOK_V3_15K)
        self.assertEqual(tok.vocab_sha256, EXPECTED_V3_15K_SHA)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dedup = root / "dedup"
            _write_jsonl(
                dedup / "train_docs.jsonl",
                [
                    {"doc_id": "t1", "domains": ["science"], "text": "Thermodynamics describes heat, work, temperature, and energy conservation laws."},
                    {"doc_id": "t2", "domains": ["mathematics"], "text": "Prime numbers are integers greater than one divisible only by one and themselves."},
                    {"doc_id": "t3", "domains": ["programming"], "text": "Binary search divides a sorted array repeatedly to achieve logarithmic lookup time."},
                    {"doc_id": "t4", "domains": ["general"], "text": "Rivers carve valleys through erosion and deposit sediment across fertile floodplains."},
                ],
            )
            _write_jsonl(
                dedup / "val_docs.jsonl",
                [{"doc_id": "v1", "domains": ["science"], "text": "Mitosis produces two genetically identical daughter cells during eukaryotic cell division."}],
            )
            _write_jsonl(
                dedup / "test_docs.jsonl",
                [{"doc_id": "e1", "domains": ["general"], "text": "Compass needles align approximately with Earth's magnetic dipole field lines."}],
            )

            # Single-pass build into live_a
            live_a = root / "live_a"
            build_shards_streaming("v3_15k", dedup_dir=dedup, out_dir=live_a, shard_size_tokens=25, reset=True)
            ver_a = verify_shard_dir(live_a, expected_vocab_size=15000, expected_vocab_sha256=EXPECTED_V3_15K_SHA, eos_id=tok.eos_token_id)
            self.assertTrue(ver_a["ok"], msg=str(ver_a["errors"]))

            # Direct --reset on non-empty live_a must be refused
            with self.assertRaises(RuntimeError) as ctx:
                build_shards_streaming("v3_15k", dedup_dir=dedup, out_dir=live_a, shard_size_tokens=25, reset=True)
            self.assertIn("DIRECT_OVERWRITE_BLOCKED", str(ctx.exception))

            # Resumed build (max_docs=2 repeated) into staging -> promote to live_b
            live_b = root / "live_b"
            staging_b = root / "staging_b"
            st = build_shards_streaming("v3_15k", dedup_dir=dedup, out_dir=live_b, staging_dir=staging_b, max_docs_per_call=2, shard_size_tokens=25, reset=True)
            self.assertEqual(st["status"], "in_progress")
            # Drop stale .tmp file simulating crash mid-flush
            (staging_b / "train" / "shard_9999.bin.tmp").write_bytes(b"\x01\x02")
            for _ in range(10):
                if (staging_b / ".stream_build_state.json").is_file() and json.loads((staging_b / ".stream_build_state.json").read_text())["completed"]:
                    break
                build_shards_streaming("v3_15k", dedup_dir=dedup, out_dir=live_b, staging_dir=staging_b, promote=True, max_docs_per_call=2, shard_size_tokens=25)
            # If finished on the last loop call, live_b already exists
            self.assertTrue(live_b.is_dir())
            ver_b = verify_shard_dir(live_b, expected_vocab_size=15000, expected_vocab_sha256=EXPECTED_V3_15K_SHA, eos_id=tok.eos_token_id)
            self.assertTrue(ver_b["ok"], msg=str(ver_b["errors"]))

            # Bit-for-bit identical token stream across all splits
            for sp in ("train", "val", "test"):
                self.assertEqual(
                    hashlib.sha256(_concat_split_bytes(live_a / sp)).hexdigest(),
                    hashlib.sha256(_concat_split_bytes(live_b / sp)).hexdigest(),
                )
            # Promoted manifest paths must point at live_b, NOT staging_b
            ds_m = json.loads((live_b / "dataset_manifest.json").read_text(encoding="utf-8"))
            self.assertIn(str(live_b), ds_m["splits"]["train"]["manifest_path"])
            self.assertNotIn("staging_b", ds_m["splits"]["train"]["manifest_path"])

            # Failed promotion (--min-train-tokens unmet) must preserve old live_b untouched
            staging_fail = root / "staging_fail"
            with self.assertRaises(RuntimeError) as ctx2:
                build_shards_streaming(
                    "v3_15k",
                    dedup_dir=dedup,
                    out_dir=live_b,
                    staging_dir=staging_fail,
                    promote=True,
                    min_train_tokens=999_999_999,
                    shard_size_tokens=25,
                    reset=True,
                )
            self.assertIn("PROMOTION_BLOCKED", str(ctx2.exception))
            self.assertTrue(verify_shard_dir(live_b, expected_vocab_size=15000, expected_vocab_sha256=EXPECTED_V3_15K_SHA, eos_id=tok.eos_token_id)["ok"])

    def test_audit_catches_orphaned_missing_sidecar_odd_bytes_and_cross_shard_double_eos(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdir = root / "shards_v3_15k"
            tr = sdir / "train"
            tr.mkdir(parents=True)
            # Cross-shard double EOS: shard_0000 ends with EOS (3), shard_0001 starts with EOS (3)
            b0 = struct.pack("<HHH", 10, 11, 3)
            b1 = struct.pack("<HHH", 3, 12, 3)
            (tr / "shard_0000.bin").write_bytes(b0)
            (tr / "shard_0000.bin.sha256").write_text(f"{hashlib.sha256(b0).hexdigest()}  shard_0000.bin\n", encoding="utf-8")
            (tr / "shard_0001.bin").write_bytes(b1)
            # Intentionally omit shard_0001.bin.sha256 -> missing_sidecars=1
            # Add orphaned sidecar -> orphaned_sidecars=1
            (tr / "shard_0099.bin.sha256").write_text("deadbeef  shard_0099.bin\n", encoding="utf-8")
            # Add odd-byte shard -> odd_byte_files=1
            b2 = b"\x05\x00\x07"
            (tr / "shard_0002.bin").write_bytes(b2)
            (tr / "shard_0002.bin.sha256").write_text(f"{hashlib.sha256(b2).hexdigest()}  shard_0002.bin\n", encoding="utf-8")
            manifest = {
                "tokenizer_vocab_sha256": EXPECTED_V3_15K_SHA,
                "num_documents": 3,
                "eos_boundary_tokens": 3,
                "total_tokens": 7,
                "shards": [
                    {"filename": "shard_0000.bin", "sha256": hashlib.sha256(b0).hexdigest()},
                    {"filename": "shard_0001.bin", "sha256": hashlib.sha256(b1).hexdigest()},
                    {"filename": "shard_0002.bin", "sha256": hashlib.sha256(b2).hexdigest()},
                ],
            }
            (tr / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            audit = dia.run_dataset_integrity_audit(
                write_mm_manifest=False,
                dedup_dir=root / "dedup_missing",
                shards_v3_15k=sdir,
                shards_v2_30k=root / "shards_v2_missing",
                kb_db=root / "kb_missing.db",
            )
            sp = audit["tokenizers_and_shards"]["v3_15k"]["shards"]["splits"]["train"]
            self.assertEqual(sp["double_eos_count"], 1)
            self.assertEqual(sp["missing_sidecars"], 1)
            self.assertEqual(sp["orphaned_sidecars"], 1)
            self.assertEqual(sp["odd_byte_files"], 1)
            gate = audit["corpus_recovery_gate"]
            self.assertTrue(gate["double_eos_detected"])
            self.assertFalse(gate["both_shard_sets_verified"])
            self.assertFalse(gate["recovery_complete"])
            self.assertEqual(gate["v3_15k_target_tokens"], 120_000_000)
            self.assertEqual(gate["v2_30k_target_tokens"], 100_000_000)

    def test_expected_tokenizer_vocab_hashes_intact(self) -> None:
        from brainstine.tokenizer_v4 import BrainstineTokenizerV4

        t15 = BrainstineTokenizer.load(TOK_V3_15K)
        t30 = BrainstineTokenizerV4.load(REPO_ROOT / "data/phase8_3/tokenizers/tokenizer_v2_30k.json")
        self.assertEqual(t15.vocab_size, 15000)
        self.assertEqual(t15.vocab_sha256, EXPECTED_V3_15K_SHA)
        self.assertEqual(t30.vocab_size, 30000)
        self.assertEqual(t30.vocab_sha256, EXPECTED_V2_30K_SHA)


if __name__ == "__main__":
    unittest.main()
