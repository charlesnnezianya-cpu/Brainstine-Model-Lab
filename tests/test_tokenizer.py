"""Tests for BrainstineTokenizer vocabulary building, encoding, decoding, special tokens, and persistence."""

import pytest

from brainstine import (
    ASSISTANT_TOKEN,
    BASE_SPECIAL_TOKENS,
    BOS_TOKEN,
    BrainstineTokenizer,
    END_TURN_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    SYSTEM_TOKEN,
    UNK_TOKEN,
    USER_TOKEN,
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


def test_unknown_tokens_legacy_mode_without_byte_fallback():
    tok = BrainstineTokenizer.train(
        ["hello world"], vocab_size=64, min_pair_freq=1, byte_fallback=False
    )
    unseen_text = "hello Ω✓"
    ids = tok.encode(unseen_text)
    assert tok.unk_token_id in ids
    assert tok.decode(ids, skip_special_tokens=False).count("<UNK>") == 2
    assert tok.decode(ids, skip_special_tokens=True) == "hello "


def test_byte_fallback_lossless_roundtrip_for_unicode_emoji_and_symbols():
    tok = BrainstineTokenizer.train(
        ["Basic English training corpus only."],
        vocab_size=320,
        min_pair_freq=2,
    )
    assert tok.byte_fallback is True

    test_cases = [
        "English with numbers 0123456789 and punctuation: !@#$%^&*()_+-=[]{}|;':\",./<>?",
        "Whitespace:\tindented   multiple\n\nnewlines\r\nwindows.",
        "Accented Latin: café naïve résumé über façade jalapeño",
        "CJK & Korean: 日本語テスト 中文测试 한국어",
        "Arabic & Cyrillic & Greek: مرحبا بالعالم Привет мир Ω≈√π∞",
        "Emoji: 🚀🔥🧠✨🎉",
        "Literal byte-like string: <0xC3> <0xA9> should stay exact!",
    ]
    for sample in test_cases:
        ids = tok.encode(sample)
        assert tok.unk_token_id not in ids
        assert tok.decode(ids, skip_special_tokens=True) == sample


def test_save_and_load_preserves_exact_token_ids(tmp_path):
    tok = BrainstineTokenizer.train(SAMPLE_TEXTS, vocab_size=320, min_pair_freq=2)
    path = tok.save(tmp_path / "tokenizer_v2.json")
    loaded = BrainstineTokenizer.load(path)

    assert loaded.byte_fallback is True
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.max_vocab_size == tok.max_vocab_size
    assert loaded.token_to_id == tok.token_to_id
    assert loaded.merges == tok.merges

    probe = "Brainstine builds tokens!\n12345 café 🚀"
    assert loaded.encode(probe, add_bos=True, add_eos=True) == tok.encode(
        probe, add_bos=True, add_eos=True
    )
    assert loaded.decode(loaded.encode(probe)) == probe


def test_load_legacy_v1_tokenizer_json(tmp_path):
    import json

    v1_path = tmp_path / "legacy_v1.json"
    v1_payload = {
        "format_version": 1,
        "tokenizer_type": "brainstine_bpe",
        "max_vocab_size": 32,
        "special_tokens": BASE_SPECIAL_TOKENS,
        "token_to_id": {
            PAD_TOKEN: 0,
            UNK_TOKEN: 1,
            BOS_TOKEN: 2,
            EOS_TOKEN: 3,
            "a": 4,
            "b": 5,
            "ab": 6,
        },
        "merges": [["a", "b"]],
    }
    v1_path.write_text(json.dumps(v1_payload), encoding="utf-8")
    loaded = BrainstineTokenizer.load(v1_path)
    assert loaded.byte_fallback is False
    assert loaded.encode("ab") == [6]
    assert loaded.encode("z") == [loaded.unk_token_id]


def test_load_rejects_corrupted_vocab_exceeding_max_size():
    with pytest.raises(ValueError, match="exceeding max_vocab_size"):
        BrainstineTokenizer(
            vocab_size=8,
            token_to_id={
                **SPECIAL_TOKENS,
                "extra": 8,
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
    with pytest.raises(ValueError, match="at least 264"):
        BrainstineTokenizer(vocab_size=100, byte_fallback=True)


def test_v3_conversation_special_tokens_and_vocab_sha256(tmp_path):
    tok = BrainstineTokenizer.train(SAMPLE_TEXTS, vocab_size=320, min_pair_freq=1)
    assert tok.format_version == 3
    assert tok.token_to_id[SYSTEM_TOKEN] == 4
    assert tok.token_to_id[USER_TOKEN] == 5
    assert tok.token_to_id[ASSISTANT_TOKEN] == 6
    assert tok.token_to_id[END_TURN_TOKEN] == 7

    prompt = f"{SYSTEM_TOKEN}Be brief.\n{END_TURN_TOKEN}{USER_TOKEN}Hi\n{END_TURN_TOKEN}{ASSISTANT_TOKEN}"
    ids = tok.encode(prompt, add_bos=True, add_eos=False)
    assert ids[0] == tok.bos_token_id
    assert ids[1] == 4
    assert 7 in ids and 5 in ids
    assert ids[-1] == 6

    p = tmp_path / "tok_v3.json"
    tok.save(p)
    import json

    payload = json.loads(p.read_text(encoding="utf-8"))
    # Mutate a non-byte, non-special token while keeping vocab count within max_vocab_size.
    target_tok = next(k for k, v in payload["token_to_id"].items() if v >= 264)
    target_id = payload["token_to_id"].pop(target_tok)
    payload["token_to_id"][f"{target_tok}_tampered"] = target_id
    bad_p = tmp_path / "tok_tampered.json"
    bad_p.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="vocab_sha256 mismatch"):
        BrainstineTokenizer.load(bad_p)
