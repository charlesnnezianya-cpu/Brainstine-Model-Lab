"""Tests for BrainstineTokenizer vocabulary building, encoding, decoding, special tokens, and persistence."""

import pytest

from brainstine import (
    BOS_TOKEN,
    BrainstineTokenizer,
    EOS_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    UNK_TOKEN,
)


SAMPLE_TEXTS = [
    "Brainstine builds an independent Transformer language model from scratch.",
    "Tokens move through embeddings, causal attention, and feed-forward layers.",
    "Spaces, punctuation! And numbers 12345\nstay reversible.",
]


def test_special_tokens_and_vocab_size_validation():
    tok = BrainstineTokenizer.train(SAMPLE_TEXTS, vocab_size=128, min_pair_freq=2)
    assert tok.vocab_size <= 128
    assert tok.pad_token_id == SPECIAL_TOKENS[PAD_TOKEN] == 0
    assert tok.unk_token_id == SPECIAL_TOKENS[UNK_TOKEN] == 1
    assert tok.bos_token_id == SPECIAL_TOKENS[BOS_TOKEN] == 2
    assert tok.eos_token_id == SPECIAL_TOKENS[EOS_TOKEN] == 3

    with pytest.raises(ValueError, match="at least 4"):
        BrainstineTokenizer(vocab_size=3)

    with pytest.raises(ValueError, match="min_pair_freq"):
        BrainstineTokenizer.train(SAMPLE_TEXTS, vocab_size=64, min_pair_freq=0)


def test_encode_decode_roundtrip_and_bpe_compression():
    tok = BrainstineTokenizer.train(SAMPLE_TEXTS, vocab_size=256, min_pair_freq=2)
    assert len(tok.merges) > 0

    for text in SAMPLE_TEXTS:
        ids = tok.encode(text)
        assert len(ids) > 0
        # BPE merges should compress multi-character text below raw char count.
        assert len(ids) < len(text)
        decoded = tok.decode(ids, skip_special_tokens=True)
        assert decoded == text


def test_special_token_encoding_and_decoding():
    tok = BrainstineTokenizer.train(SAMPLE_TEXTS, vocab_size=128, min_pair_freq=2)
    ids = tok.encode("Brainstine", add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_token_id
    assert ids[-1] == tok.eos_token_id

    assert tok.decode(ids, skip_special_tokens=True) == "Brainstine"
    assert tok.decode(ids, skip_special_tokens=False) == "<BOS>Brainstine<EOS>"

    literal_ids = tok.encode("<BOS>hi<EOS>")
    assert literal_ids[0] == tok.bos_token_id
    assert literal_ids[-1] == tok.eos_token_id


def test_unknown_tokens_are_handled_safely():
    tok = BrainstineTokenizer.train(["hello world"], vocab_size=64, min_pair_freq=1)
    unseen_text = "hello Ω✓"
    ids = tok.encode(unseen_text)
    assert tok.unk_token_id in ids
    assert tok.decode(ids, skip_special_tokens=False).count("<UNK>") == 2
    assert tok.decode(ids, skip_special_tokens=True) == "hello "


def test_save_and_load_preserves_exact_token_ids(tmp_path):
    tok = BrainstineTokenizer.train(SAMPLE_TEXTS, vocab_size=200, min_pair_freq=2)
    path = tok.save(tmp_path / "tokenizer.json")
    loaded = BrainstineTokenizer.load(path)

    assert loaded.vocab_size == tok.vocab_size
    assert loaded.max_vocab_size == tok.max_vocab_size
    assert loaded.token_to_id == tok.token_to_id
    assert loaded.merges == tok.merges

    probe = "Brainstine builds tokens!\n12345"
    assert loaded.encode(probe, add_bos=True, add_eos=True) == tok.encode(
        probe, add_bos=True, add_eos=True
    )
    assert loaded.decode(loaded.encode(probe)) == tok.decode(tok.encode(probe))


def test_load_rejects_corrupted_vocab_exceeding_max_size():
    with pytest.raises(ValueError, match="exceeding max_vocab_size"):
        BrainstineTokenizer(
            vocab_size=4,
            token_to_id={
                PAD_TOKEN: 0,
                UNK_TOKEN: 1,
                BOS_TOKEN: 2,
                EOS_TOKEN: 3,
                "extra": 4,
            },
        )
    with pytest.raises(ValueError, match="contiguous"):
        BrainstineTokenizer(
            vocab_size=10,
            token_to_id={
                PAD_TOKEN: 0,
                UNK_TOKEN: 1,
                BOS_TOKEN: 2,
                EOS_TOKEN: 3,
                "gap": 9,
            },
        )
