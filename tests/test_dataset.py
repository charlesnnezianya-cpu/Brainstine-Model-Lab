"""Tests for memory-mapped binary shard datasets, cross-shard reads, and corruption detection."""

import json

import pytest

from brainstine import (
    BrainstineTokenizer,
    DatasetError,
    HEADER_SIZE,
    ShardedTokenDataset,
    generate_synthetic_dataset,
    prepare_sharded_dataset,
    read_shard_metadata,
    write_token_shard,
)


def test_prepare_and_read_across_shard_boundaries_without_dropping_tokens(tmp_path):
    texts = [
        "Brainstine builds scalable shards for training.",
        "Second document covers numbers 12345 and punctuation!",
        "Third document tests Unicode: café, 日本語, and 🚀.",
        "Fourth document keeps the validation split non-empty.",
        "Fifth document ensures multiple shards are written cleanly.",
    ]
    tok = BrainstineTokenizer.train(texts, vocab_size=320, min_pair_freq=2)
    ds_dir = tmp_path / "sharded"
    manifest_path = prepare_sharded_dataset(
        texts,
        tokenizer=tok,
        output_dir=ds_dir,
        tokens_per_shard=17,  # Force many shard boundaries.
        val_fraction=0.2,
        shuffle_docs=False,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["splits"]["train"]) >= 3
    assert len(manifest["splits"]["val"]) >= 1

    expected_train = [
        t for doc in texts[:-1] for t in tok.encode(doc, add_bos=True, add_eos=True)
    ]
    with ShardedTokenDataset(
        ds_dir, split="train", seq_len=10, expected_vocab_size=tok.vocab_size
    ) as ds:
        assert ds.num_tokens == len(expected_train)
        # Cross-shard full read matches exact original token stream.
        assert ds.read_tokens(0, ds.num_tokens) == expected_train

        batches = list(ds.iter_batches(batch_size=2, shuffle=False, include_remainder=True))
        total_non_pad_targets = sum(int(b.attention_mask.sum().item()) for b in batches)
        # Every full sequence has seq_len pairs; remainder (if >= 2) has (rem - 1) pairs.
        expected_pairs = ds.num_full_sequences * 10 + max(0, ds.remainder_tokens - 1)
        assert total_non_pad_targets == expected_pairs


def test_synthetic_dataset_splits_and_uint32_shard(tmp_path):
    syn_dir = tmp_path / "synthetic"
    generate_synthetic_dataset(
        syn_dir, vocab_size=128, num_train_tokens=250, num_val_tokens=60, tokens_per_shard=80, seed=7
    )
    with ShardedTokenDataset(syn_dir, split="train", seq_len=16, expected_vocab_size=128) as train_ds:
        with ShardedTokenDataset(syn_dir, split="val", seq_len=16, expected_vocab_size=128) as val_ds:
            assert train_ds.num_tokens == 250
            assert val_ds.num_tokens == 60
            # Train and val must be reproducible and distinct.
            assert train_ds.read_tokens(0, 20) != val_ds.read_tokens(0, 20)

    # Verify vocab > 65536 selects uint32 shard cleanly.
    big_path = tmp_path / "big_vocab.bin"
    meta = write_token_shard(big_path, [0, 70000, 99999], vocab_size=100000)
    assert meta.itemsize == 4
    reread = read_shard_metadata(big_path)
    assert reread.num_tokens == 3
    assert reread.vocab_size == 100000


def test_corrupt_truncated_and_incompatible_shards_raise_clear_errors(tmp_path):
    syn_dir = tmp_path / "bad_ds"
    generate_synthetic_dataset(
        syn_dir, vocab_size=64, num_train_tokens=40, num_val_tokens=20, tokens_per_shard=40
    )

    # Vocab mismatch against manifest.
    with pytest.raises(DatasetError, match="vocab_size"):
        ShardedTokenDataset(syn_dir, split="train", seq_len=8, expected_vocab_size=128)

    # Corrupt magic bytes.
    bad_magic = tmp_path / "bad_magic.bin"
    bad_magic.write_bytes(b"NOTMAGIC" + b"\x00" * 40)
    with pytest.raises(DatasetError, match="bad magic"):
        read_shard_metadata(bad_magic)

    # Truncated shard.
    shard_path = syn_dir / "train_0000.bin"
    original_bytes = shard_path.read_bytes()
    shard_path.write_bytes(original_bytes[:-4])
    with pytest.raises(DatasetError, match="truncated"):
        ShardedTokenDataset(syn_dir, split="train", seq_len=8)

    # Header shorter than 28 bytes.
    tiny = tmp_path / "tiny.bin"
    tiny.write_bytes(b"\x00" * (HEADER_SIZE - 1))
    with pytest.raises(DatasetError, match="smaller than header"):
        read_shard_metadata(tiny)

    # Out-of-range token rejected on write.
    with pytest.raises(DatasetError, match="out of range"):
        write_token_shard(tmp_path / "oor.bin", [1, 64], vocab_size=64)


def test_corrupt_manifest_and_missing_token_range(tmp_path):
    bad_dir = tmp_path / "bad_manifest"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(DatasetError, match="Corrupt dataset manifest"):
        ShardedTokenDataset(bad_dir, split="train", seq_len=8)

    # Manifest token count mismatch.
    mismatch_dir = tmp_path / "mismatch"
    generate_synthetic_dataset(
        mismatch_dir, vocab_size=64, num_train_tokens=30, num_val_tokens=10, tokens_per_shard=30
    )
    manifest_file = mismatch_dir / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest["splits"]["train"][0]["num_tokens"] = 99
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DatasetError, match="does not match manifest"):
        ShardedTokenDataset(mismatch_dir, split="train", seq_len=8)
