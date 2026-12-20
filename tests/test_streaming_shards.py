"""Comprehensive tests for Phase 15.1 StreamingShardWriter and resumable sharding."""

from __future__ import annotations

from collections import namedtuple
import json
import os
from pathlib import Path
import shutil
import tracemalloc
from typing import Iterator, List

import pytest

from brainstine import (
    BrainstineTokenizer,
    InsufficientDiskSpaceError,
    ShardConflictError,
    ShardedTokenDataset,
    StreamingShardWriter,
    build_shards_from_doc_jsonl,
    compute_file_sha256,
    prepare_sharded_dataset_from_splits,
    read_shard_metadata,
    validate_dataset_dir,
)


def _make_tokenizer(extra_docs: List[str] | None = None) -> BrainstineTokenizer:
    seed_docs = [
        "Brainstine Model Lab builds an independent decoder-only Transformer.",
        "Mathematics explores calculus, linear algebra, topology, and statistics.",
        "Physics investigates thermodynamics, electromagnetism, and quantum mechanics.",
        "Computer science studies compilers, algorithms, operating systems, and cryptography.",
        "Validation text checks generalization across science, humanities, and reasoning.",
    ]
    if extra_docs:
        seed_docs = seed_docs + extra_docs
    return BrainstineTokenizer.train(seed_docs, vocab_size=384, min_pair_freq=2)


def test_small_corpus_compatibility_with_dataset_and_validator(tmp_path: Path) -> None:
    tok = _make_tokenizer()
    train_docs = [
        "Alpha document covers classical mechanics and energy conservation.",
        "Beta document discusses chemical bonding and molecular orbitals.",
    ]
    val_docs = [
        "Gamma validation document explains algorithmic complexity bounds.",
    ]
    ds_dir = tmp_path / "small_ds"

    manifest_path = prepare_sharded_dataset_from_splits(
        train_texts=iter(train_docs),
        val_texts=iter(val_docs),
        tokenizer=tok,
        output_dir=ds_dir,
        tokens_per_shard=512,
        max_buffer_tokens=64,
    )
    assert manifest_path.is_file()
    report = validate_dataset_dir(ds_dir, expected_vocab_size=tok.vocab_size)
    assert report["valid"] is True

    expected_train = [t for d in train_docs for t in tok.encode(d, add_bos=True, add_eos=True)]
    expected_val = [t for d in val_docs for t in tok.encode(d, add_bos=True, add_eos=True)]
    with ShardedTokenDataset(ds_dir, split="train", seq_len=8, expected_vocab_size=tok.vocab_size) as tr:
        assert tr.read_tokens(0, tr.num_tokens) == expected_train
    with ShardedTokenDataset(ds_dir, split="val", seq_len=8, expected_vocab_size=tok.vocab_size) as va:
        assert va.read_tokens(0, va.num_tokens) == expected_val


def test_multiple_shard_rollover_uint16_and_uint32(tmp_path: Path) -> None:
    tok = _make_tokenizer()
    train_docs = [f"Shard rollover document number {i} testing mathematics and science." for i in range(12)]
    val_docs = [f"Validation document {i} checking heldout split integrity." for i in range(3)]
    ds_dir = tmp_path / "rollover_u16"

    with StreamingShardWriter(
        ds_dir,
        tokenizer=tok,
        tokens_per_shard=23,
        max_buffer_tokens=7,
    ) as writer:
        writer.add_documents(train_docs, split="train")
        writer.add_documents(val_docs, split="val")
        manifest_path = writer.finalize(require_both_splits=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_entries = manifest["splits"]["train"]
    assert len(train_entries) >= 5
    for idx, entry in enumerate(train_entries[:-1]):
        assert entry["filename"] == f"train_{idx:04d}.bin"
        assert entry["num_tokens"] == 23
        assert entry["dtype_code"] == 2  # uint16

    # Also verify uint32 rollover explicitly via StreamingShardWriter.
    u32_dir = tmp_path / "rollover_u32"
    with StreamingShardWriter(
        u32_dir,
        tokenizer=tok,
        tokens_per_shard=20,
        max_buffer_tokens=5,
        dtype="uint32",
    ) as u32_writer:
        u32_writer.add_documents(train_docs[:4], split="train")
        u32_writer.add_documents(val_docs[:1], split="val")
        u32_manifest = json.loads(u32_writer.finalize(require_both_splits=True).read_text(encoding="utf-8"))

    assert len(u32_manifest["splits"]["train"]) >= 2
    assert u32_manifest["splits"]["train"][0]["dtype_code"] == 4
    meta0 = read_shard_metadata(u32_dir / "train_0000.bin")
    assert meta0.itemsize == 4
    assert validate_dataset_dir(u32_dir, expected_vocab_size=tok.vocab_size)["valid"] is True


def test_documents_crossing_multiple_shard_boundaries(tmp_path: Path) -> None:
    tok = _make_tokenizer()
    long_doc = " ".join(
        [f"Long scientific passage segment {k} explaining differential equations and topology." for k in range(15)]
    )
    short_doc = "Tail document after long crossing document."
    val_doc = "Independent validation sequence for boundary test."

    long_ids = tok.encode(long_doc, add_bos=True, add_eos=True)
    assert long_ids[0] == tok.bos_token_id
    assert long_ids[-1] == tok.eos_token_id
    assert len(long_ids) > 80

    ds_dir = tmp_path / "cross_boundary"
    with StreamingShardWriter(
        ds_dir,
        tokenizer=tok,
        tokens_per_shard=19,  # Single long_doc crosses 4+ shard boundaries.
        max_buffer_tokens=6,
    ) as writer:
        writer.add_document(long_doc, split="train")
        writer.add_document(short_doc, split="train")
        writer.add_document(val_doc, split="val")
        manifest_path = writer.finalize(require_both_splits=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["splits"]["train"]) >= 5

    expected = long_ids + tok.encode(short_doc, add_bos=True, add_eos=True)
    with ShardedTokenDataset(ds_dir, split="train", seq_len=12, expected_vocab_size=tok.vocab_size) as ds:
        actual = ds.read_tokens(0, ds.num_tokens)
        assert actual == expected
        assert actual[0] == tok.bos_token_id
        assert actual[len(long_ids) - 1] == tok.eos_token_id
        assert actual[len(long_ids)] == tok.bos_token_id
        assert actual[-1] == tok.eos_token_id


def test_train_val_isolation_and_incremental_jsonl_resume(tmp_path: Path) -> None:
    tok = _make_tokenizer()
    jsonl_path = tmp_path / "corpus.jsonl"
    initial_docs = [
        {
            "doc_id": f"doc_{i}",
            "source": "test_src",
            "license": "CC0-1.0",
            "attribution": "Test attribution",
            "source_url": "https://example.org/doc",
            "download_date": "2026-12-01",
            "text": f"Unique document {i} discussing astronomy, chemistry, and geometry.",
        }
        for i in range(10)
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(d) for d in initial_docs) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "shards_out"
    res1 = build_shards_from_doc_jsonl(
        input_jsonl=jsonl_path,
        tokenizer=tok,
        output_dir=out_dir,
        tokens_per_shard=40,
        val_fraction=0.2,
        seed=42,
        max_buffer_tokens=16,
        resume=True,
    )
    assert res1["overlap_documents"] == 0
    shard0_bytes = (out_dir / "train_0000.bin").read_bytes()

    # Append 4 brand new docs and re-run build_shards_from_doc_jsonl with resume=True.
    extra_docs = [
        {
            "doc_id": f"doc_{i}",
            "source": "test_src",
            "license": "CC0-1.0",
            "attribution": "Test attribution",
            "source_url": "https://example.org/doc",
            "download_date": "2026-12-01",
            "text": f"Appended document {i} covering neurobiology and graph theory.",
        }
        for i in range(10, 14)
    ]
    with jsonl_path.open("a", encoding="utf-8") as handle:
        for d in extra_docs:
            handle.write(json.dumps(d) + "\n")

    res2 = build_shards_from_doc_jsonl(
        input_jsonl=jsonl_path,
        tokenizer=tok,
        output_dir=out_dir,
        tokens_per_shard=40,
        val_fraction=0.2,
        seed=42,
        max_buffer_tokens=16,
        resume=True,
    )
    assert res2["overlap_documents"] == 0
    assert res2["train_documents"] + res2["val_documents"] == 14
    # Existing shard 0 must be preserved byte-for-byte.
    assert (out_dir / "train_0000.bin").read_bytes() == shard0_bytes
    assert validate_dataset_dir(out_dir, expected_vocab_size=tok.vocab_size)["valid"] is True


def test_exact_token_reconciliation_and_sha256_verification(tmp_path: Path) -> None:
    tok = _make_tokenizer()
    train_docs = [f"Reconciliation train sample {i} with formulas x + y = {i}." for i in range(7)]
    val_docs = [f"Reconciliation val sample {i} with proof {i}." for i in range(3)]
    ds_dir = tmp_path / "reconcile"

    with StreamingShardWriter(ds_dir, tokenizer=tok, tokens_per_shard=29, max_buffer_tokens=11) as writer:
        expected_tr_tokens = writer.add_documents(train_docs, split="train")
        expected_va_tokens = writer.add_documents(val_docs, split="val")
        manifest_path = writer.finalize(require_both_splits=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    m_train = json.loads((ds_dir / "manifest_train.json").read_text(encoding="utf-8"))
    m_val = json.loads((ds_dir / "manifest_val.json").read_text(encoding="utf-8"))

    assert manifest["streaming_status"] == "completed"
    assert manifest["total_train_tokens"] == expected_tr_tokens == m_train["total_tokens"]
    assert manifest["total_val_tokens"] == expected_va_tokens == m_val["total_tokens"]
    assert manifest["train_documents"] == len(train_docs) == m_train["document_count"]
    assert manifest["val_documents"] == len(val_docs) == m_val["document_count"]

    for split_name in ("train", "val"):
        split_sum = 0
        for entry in manifest["splits"][split_name]:
            shard_file = ds_dir / entry["filename"]
            meta = read_shard_metadata(shard_file)
            assert meta.num_tokens == entry["num_tokens"]
            assert compute_file_sha256(shard_file) == entry["sha256"]
            split_sum += meta.num_tokens
        with ShardedTokenDataset(ds_dir, split=split_name, seq_len=8) as ds:
            assert ds.num_tokens == split_sum


def test_interrupted_writing_mid_doc_boundary_and_resumption(tmp_path: Path) -> None:
    tok = _make_tokenizer()
    docs = [
        f"Sequential corpus document {i} discussing linear algebra, matrices, and eigenvalues."
        for i in range(7)
    ]
    val_doc = "Heldout validation paragraph for crash recovery test."
    ds_dir = tmp_path / "crash_resume"

    first_three_tokens = sum(len(tok.encode(d, add_bos=True, add_eos=True)) for d in docs[:3])
    doc3_tokens = len(tok.encode(docs[3], add_bos=True, add_eos=True))
    # Force shard 0 to finalize strictly inside doc[3], and shard 1 to stay open with remainder + doc[4].
    tokens_per_shard = first_three_tokens + max(2, doc3_tokens // 2)

    writer1 = StreamingShardWriter(
        ds_dir,
        tokenizer=tok,
        tokens_per_shard=tokens_per_shard,
        max_buffer_tokens=4,
    )
    for d in docs[:5]:
        writer1.add_document(d, split="train")
    # Do NOT call finalize(); close raw handles abruptly to leave train_0001.bin.tmp on disk!
    assert (ds_dir / "train_0000.bin").is_file()
    assert (ds_dir / "train_0001.bin.tmp").is_file()
    state_before = json.loads((ds_dir / ".streaming_state.json").read_text(encoding="utf-8"))
    partial_info = state_before["splits"]["train"]["partial_doc"]
    assert partial_info is not None and partial_info["tokens_written"] > 0
    writer1.close(finalize_active=False)

    # Also plant an orphan temporary manifest file to confirm full .tmp cleanup.
    stale_tmp = ds_dir / ".manifest.json.tmp"
    stale_tmp.write_text("{corrupt partial tmp", encoding="utf-8")

    # Resume and re-stream the FULL doc list (docs[0..6]) + validation doc.
    with StreamingShardWriter(
        ds_dir,
        tokenizer=tok,
        tokens_per_shard=tokens_per_shard,
        max_buffer_tokens=4,
        resume=True,
        deduplicate=True,
    ) as writer2:
        assert "train_0001.bin.tmp" in writer2.recovered_temp_files
        assert ".manifest.json.tmp" in writer2.recovered_temp_files
        assert not (ds_dir / "train_0001.bin.tmp").exists()
        assert not stale_tmp.exists()

        writer2.add_documents(docs, split="train")
        writer2.add_document(val_doc, split="val")
        # Docs 0..2 were fully committed in shard 0 and must be skipped as duplicates!
        assert writer2.duplicates_skipped["train"] == 3
        manifest_path = writer2.finalize(require_both_splits=True)

    # Reconcile resumed output against a completely fresh uninterrupted run.
    fresh_dir = tmp_path / "fresh_baseline"
    with StreamingShardWriter(fresh_dir, tokenizer=tok, tokens_per_shard=tokens_per_shard, max_buffer_tokens=4) as fresh:
        fresh.add_documents(docs, split="train")
        fresh.add_document(val_doc, split="val")
        fresh.finalize(require_both_splits=True)

    with (
        ShardedTokenDataset(ds_dir, split="train", seq_len=8) as resumed_ds,
        ShardedTokenDataset(fresh_dir, split="train", seq_len=8) as baseline_ds,
    ):
        assert resumed_ds.num_tokens == baseline_ds.num_tokens
        assert resumed_ds.read_tokens(0, resumed_ds.num_tokens) == baseline_ds.read_tokens(0, baseline_ds.num_tokens)
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["train_documents"] == len(docs)
    assert validate_dataset_dir(ds_dir, expected_vocab_size=tok.vocab_size)["valid"] is True


def test_corrupted_or_conflicting_shards_fail_without_modifying_valid_shards(tmp_path: Path) -> None:
    tok = _make_tokenizer()
    docs = [f"Integrity check document {i} on calculus and physics." for i in range(6)]
    val_docs = ["Validation integrity doc."]

    # 1. Byte corruption in existing finalized shard -> ShardConflictError, untouched bytes.
    ds1 = tmp_path / "corrupt_bytes"
    with StreamingShardWriter(ds1, tokenizer=tok, tokens_per_shard=25, max_buffer_tokens=8) as w:
        w.add_documents(docs, split="train")
        w.add_documents(val_docs, split="val")
        w.finalize(require_both_splits=True)

    shard0 = ds1 / "train_0000.bin"
    shard1 = ds1 / "train_0001.bin"
    valid_shard0_sha = compute_file_sha256(shard0)

    raw1 = bytearray(shard1.read_bytes())
    raw1[-1] ^= 0x01  # Flip 1 bit in payload.
    shard1.write_bytes(bytes(raw1))
    corrupt_shard1_sha = compute_file_sha256(shard1)

    with pytest.raises(ShardConflictError, match="SHA-256 mismatch"):
        StreamingShardWriter(ds1, tokenizer=tok, tokens_per_shard=25, resume=True)

    # Valid shard 0 and on-disk files remain completely unmodified.
    assert compute_file_sha256(shard0) == valid_shard0_sha
    assert compute_file_sha256(shard1) == corrupt_shard1_sha

    # 2. Orphan shard on disk not in manifest -> ShardConflictError.
    ds2 = tmp_path / "orphan_shard"
    with StreamingShardWriter(ds2, tokenizer=tok, tokens_per_shard=25, max_buffer_tokens=8) as w:
        w.add_documents(docs[:3], split="train")
        w.add_documents(val_docs, split="val")
        w.finalize(require_both_splits=True)

    orphan = ds2 / "train_0099.bin"
    orphan.write_bytes(b"BSTNSHD1" + b"\x00" * 20)
    with pytest.raises(ShardConflictError, match="unlisted files"):
        StreamingShardWriter(ds2, tokenizer=tok, tokens_per_shard=25, resume=True)
    assert orphan.exists()

    # 3. resume=False refuses to silently overwrite existing shards.
    ds3 = tmp_path / "refuse_overwrite"
    with StreamingShardWriter(ds3, tokenizer=tok, tokens_per_shard=25) as w:
        w.add_documents(docs[:2], split="train")
        w.add_documents(val_docs, split="val")
        w.finalize(require_both_splits=True)
    with pytest.raises(ShardConflictError, match="resume=False"):
        StreamingShardWriter(ds3, tokenizer=tok, tokens_per_shard=25, resume=False, overwrite=False)


def test_duplicate_prevention_on_resumption_and_within_stream(tmp_path: Path) -> None:
    tok = _make_tokenizer()
    docs = [f"Distinct knowledge document {i} about astrophysics and optics." for i in range(5)]
    val_docs = ["Distinct validation document."]
    ds_dir = tmp_path / "dedup_resume"

    with StreamingShardWriter(ds_dir, tokenizer=tok, tokens_per_shard=35, max_buffer_tokens=10) as w1:
        w1.add_documents(docs[:3], split="train")
        w1.add_documents(val_docs, split="val")
        w1.finalize(require_both_splits=True)

    # Re-stream docs[0..4] (overlapping with docs[0..2] plus whitespace-variant duplicates).
    with StreamingShardWriter(ds_dir, tokenizer=tok, tokens_per_shard=35, max_buffer_tokens=10, resume=True) as w2:
        w2.add_documents(docs[:3], split="train")
        w2.add_document("  " + docs[0].replace(" ", "   ") + "\n", split="train")
        w2.add_documents(docs[3:], split="train")
        w2.add_documents(val_docs, split="val")
        assert w2.duplicates_skipped["train"] == 4
        assert w2.duplicates_skipped["val"] == 1
        manifest = json.loads(w2.finalize(require_both_splits=True).read_text(encoding="utf-8"))

    assert manifest["train_documents"] == len(docs)
    assert manifest["val_documents"] == len(val_docs)
    expected_tokens = [t for d in docs for t in tok.encode(d, add_bos=True, add_eos=True)]
    with ShardedTokenDataset(ds_dir, split="train", seq_len=8) as ds:
        assert ds.read_tokens(0, ds.num_tokens) == expected_tokens


def test_insufficient_disk_space_halts_safely_preserves_shards_and_resumes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tok = _make_tokenizer()
    docs = [
        f"Disk protection test document {i} discussing thermodynamics and statistical physics."
        for i in range(6)
    ]
    val_doc = "Validation doc after disk space recovery."
    ds_dir = tmp_path / "disk_limit"

    Usage = namedtuple("usage", ["total", "used", "free"])
    # Allow first shard (~28 + 30*2 + 4096 bytes * 1.5), then simulate near-full disk.
    call_counter = {"count": 0}

    def fake_disk_usage(_path: object) -> Usage:
        call_counter["count"] += 1
        # Allow shard 0 creation + buffer flushes + manifest commit, then simulate low space on shard 1.
        if (ds_dir / "train_0000.bin").exists():
            return Usage(total=10_000_000, used=9_999_900, free=100)
        return Usage(total=10_000_000, used=1_000_000, free=9_000_000)

    monkeypatch.setattr(shutil, "disk_usage", fake_disk_usage)

    writer1 = StreamingShardWriter(
        ds_dir,
        tokenizer=tok,
        tokens_per_shard=30,
        max_buffer_tokens=8,
        disk_safety_margin=1.5,
    )
    with pytest.raises(InsufficientDiskSpaceError, match="Insufficient free disk space"):
        writer1.add_documents(docs, split="train")
    writer1.close(finalize_active=False)

    # Shard 0 must be safely finalized on disk, no leftover .tmp files, manifest updated.
    shard0 = ds_dir / "train_0000.bin"
    assert shard0.is_file()
    shard0_sha = compute_file_sha256(shard0)
    assert list(ds_dir.glob("*.tmp")) == []
    halted_manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    assert halted_manifest["streaming_status"] == "halted_insufficient_disk"
    assert len(halted_manifest["splits"]["train"]) == 1

    # Restore disk space and resume seamlessly.
    monkeypatch.undo()
    with StreamingShardWriter(
        ds_dir,
        tokenizer=tok,
        tokens_per_shard=30,
        max_buffer_tokens=8,
        resume=True,
    ) as writer2:
        writer2.add_documents(docs, split="train")
        writer2.add_document(val_doc, split="val")
        writer2.finalize(require_both_splits=True)

    # Shard 0 was preserved and total token stream matches uninterrupted baseline.
    assert compute_file_sha256(shard0) == shard0_sha
    expected_tokens = [t for d in docs for t in tok.encode(d, add_bos=True, add_eos=True)]
    with ShardedTokenDataset(ds_dir, split="train", seq_len=8) as ds:
        assert ds.read_tokens(0, ds.num_tokens) == expected_tokens


def test_bounded_memory_streaming_generator(tmp_path: Path) -> None:
    tok = _make_tokenizer()
    max_buf = 128
    tokens_per_shard = 512
    num_docs = 600  # Dozens of shards without retaining corpus/tokens in memory.

    def doc_generator() -> Iterator[str]:
        for idx in range(num_docs):
            yield (
                f"Streaming corpus record {idx} covers algebra, geometry, calculus, "
                f"physics, chemistry, and computer systems engineering."
            )

    ds_dir = tmp_path / "bounded_mem"
    tracemalloc.start()
    try:
        with StreamingShardWriter(
            ds_dir,
            tokenizer=tok,
            tokens_per_shard=tokens_per_shard,
            max_buffer_tokens=max_buf,
            deduplicate=True,
        ) as writer:
            for idx, doc in enumerate(doc_generator()):
                if idx % 20 == 0:
                    writer.add_document(doc, split="val")
                else:
                    writer.add_document(doc, split="train")
                # Buffer must strictly respect max_buffer_tokens bound at every step.
                assert len(writer._states["train"].mem_buf) <= max_buf
                assert len(writer._states["val"].mem_buf) <= max_buf
            manifest_path = writer.finalize(require_both_splits=True)
        _cur, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["total_train_tokens"] > 10_000
    assert len(manifest["splits"]["train"]) >= 15
    # Peak traced Python heap allocations must remain small (< 20 MiB) even across many shards.
    assert peak_bytes < 20 * 1024 * 1024


def test_existing_verified_shards_remain_untouched_on_resume(tmp_path: Path) -> None:
    tok = _make_tokenizer()
    docs_batch1 = [f"Batch one doc {i} exploring quantum optics and chemistry." for i in range(4)]
    docs_batch2 = [f"Batch two doc {i} exploring topology and compiler design." for i in range(4)]
    val_docs = ["Heldout validation document."]
    ds_dir = tmp_path / "preserve_shards"

    with StreamingShardWriter(ds_dir, tokenizer=tok, tokens_per_shard=30, max_buffer_tokens=10) as w1:
        w1.add_documents(docs_batch1, split="train")
        w1.add_documents(val_docs, split="val")
        w1.finalize(require_both_splits=True)

    shard0 = ds_dir / "train_0000.bin"
    stat_before = shard0.stat()
    sha_before = compute_file_sha256(shard0)

    # Set an unmistakable historic mtime on shard 0 to prove it is never rewritten.
    os.utime(shard0, (1_700_000_000, 1_700_000_000))
    mtime_before = shard0.stat().st_mtime_ns

    with StreamingShardWriter(ds_dir, tokenizer=tok, tokens_per_shard=30, max_buffer_tokens=10, resume=True) as w2:
        w2.add_documents(docs_batch1, split="train")
        w2.add_documents(docs_batch2, split="train")
        w2.finalize(require_both_splits=True)

    assert shard0.stat().st_mtime_ns == mtime_before
    assert compute_file_sha256(shard0) == sha_before
    assert shard0.stat().st_size == stat_before.st_size
    assert validate_dataset_dir(ds_dir, expected_vocab_size=tok.vocab_size)["valid"] is True
