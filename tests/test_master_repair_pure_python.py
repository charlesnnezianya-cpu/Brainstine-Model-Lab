"""Pure-Python stdlib regression tests verifying Brainstine Master Repair fixes.

Runs cleanly with ``python3 -m unittest`` even in environments where optional GPU/ML
packages (``torch``, ``pytest``) are not installed.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import tempfile
import time
import unittest
from collections import Counter

from brainstine.knowledge import ALLOWED_LICENSES as KNOWLEDGE_ALLOWED_LICENSES
from brainstine.tokenizer import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    BrainstineTokenizer,
    END_TURN_TOKEN,
    EOS_TOKEN,
    MIN_BYTE_FALLBACK_VOCAB_SIZE,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    SYSTEM_TOKEN,
    UNK_TOKEN,
    USER_TOKEN,
    _TOKENIZER_FORMAT_VERSION_V3,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PRETRAIN_JSONL = REPO_ROOT / "data" / "pretraining" / "brainstine_general_cc0.jsonl"
PRETRAIN_README = REPO_ROOT / "data" / "pretraining" / "README.md"
SFT_TRAIN_JSONL = REPO_ROOT / "data" / "instruction" / "brainstine_sft_train_cc0.jsonl"
SFT_VAL_JSONL = REPO_ROOT / "data" / "instruction" / "brainstine_sft_val_cc0.jsonl"


def _normalize_kw_text(text: str) -> str:
    lowered = text.lower()
    lowered = re.sub(r"\s*([=+\-*/<>])\s*", r"\1", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def _keyword_matches(reply: str, keyword: str) -> bool:
    norm_reply = _normalize_kw_text(reply)
    raw_reply = reply.lower()
    for alt in keyword.split("|"):
        cand = alt.strip().lower()
        if not cand:
            continue
        norm_cand = _normalize_kw_text(cand)
        if re.fullmatch(r"[\d,]+(?:\.\d+)?", cand):
            pattern = rf"(?<![\w.]){re.escape(cand).replace(',', ',?')}(?![\w.])"
            if re.search(pattern, raw_reply) or re.search(pattern, raw_reply.replace(",", "")):
                return True
        if norm_cand in norm_reply:
            return True
        if cand.isalpha() and len(cand) >= 5:
            stem = cand[: max(4, len(cand) - 2)]
            if re.search(rf"\b{re.escape(stem)}\w*", raw_reply):
                return True
    return False


def _naive_reference_bpe_train(texts, vocab_size=500, min_pair_freq=1):
    """Reference naive BPE implementation mirroring BrainstineTokenizer.train merge rules."""
    word_freqs = Counter()
    char_counts = Counter()
    pretok_re = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)
    for t in texts:
        for piece in pretok_re.findall(t):
            word_freqs[tuple(piece)] += 1
            for ch in piece:
                char_counts[ch] += 1

    vocab = dict(SPECIAL_TOKENS)
    offset = len(SPECIAL_TOKENS)
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = offset + b

    for ch, _ in sorted(char_counts.items(), key=lambda item: (-item[1], item[0])):
        if ch not in vocab and len(vocab) < vocab_size:
            vocab[ch] = len(vocab)

    word_list = [[w, freq] for w, freq in word_freqs.items()]
    merges = []
    while len(vocab) < vocab_size:
        pair_counts = Counter()
        for syms, freq in word_list:
            for i in range(len(syms) - 1):
                pair_counts[(syms[i], syms[i + 1])] += freq
        if not pair_counts:
            break
        best_pair, best_freq = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if best_freq < min_pair_freq:
            break
        a, b = best_pair
        merged_tok = a + b
        if merged_tok in vocab:
            break
        merges.append((a, b))
        vocab[merged_tok] = len(vocab)
        for item in word_list:
            syms = item[0]
            if len(syms) < 2:
                continue
            new_syms = []
            i = 0
            n = len(syms)
            while i < n:
                if i < n - 1 and syms[i] == a and syms[i + 1] == b:
                    new_syms.append(merged_tok)
                    i += 2
                else:
                    new_syms.append(syms[i])
                    i += 1
            item[0] = tuple(new_syms)
    return vocab, merges


class TestMasterRepairPurePython(unittest.TestCase):
    def test_v3_tokenizer_specials_byte_offset_hash_and_legacy_compat(self):
        self.assertEqual(SPECIAL_TOKENS[PAD_TOKEN], 0)
        self.assertEqual(SPECIAL_TOKENS[UNK_TOKEN], 1)
        self.assertEqual(SPECIAL_TOKENS[BOS_TOKEN], 2)
        self.assertEqual(SPECIAL_TOKENS[EOS_TOKEN], 3)
        self.assertEqual(SPECIAL_TOKENS[SYSTEM_TOKEN], 4)
        self.assertEqual(SPECIAL_TOKENS[USER_TOKEN], 5)
        self.assertEqual(SPECIAL_TOKENS[ASSISTANT_TOKEN], 6)
        self.assertEqual(SPECIAL_TOKENS[END_TURN_TOKEN], 7)
        self.assertEqual(len(SPECIAL_TOKENS), 8)
        self.assertEqual(MIN_BYTE_FALLBACK_VOCAB_SIZE, 264)

        with self.assertRaises(ValueError):
            BrainstineTokenizer(vocab_size=263, byte_fallback=True)

        tok = BrainstineTokenizer.train(
            ["Energy conservation holds across isolated physical systems."],
            vocab_size=320,
            min_pair_freq=1,
        )
        self.assertEqual(tok.format_version, _TOKENIZER_FORMAT_VERSION_V3)
        prompt = f"{SYSTEM_TOKEN}Helpful.\n{END_TURN_TOKEN}{USER_TOKEN}What is energy?\n{END_TURN_TOKEN}{ASSISTANT_TOKEN}Capacity to do work.\n{END_TURN_TOKEN}"
        ids = tok.encode(prompt, add_bos=True, add_eos=True)
        self.assertEqual(ids[0], 2)
        self.assertEqual(ids[1], 4)
        self.assertIn(7, ids)
        self.assertIn(5, ids)
        self.assertIn(6, ids)
        self.assertEqual(ids[-2], 7)
        self.assertEqual(ids[-1], 3)
        self.assertEqual(
            tok.decode(ids, skip_special_tokens=True),
            "Helpful.\nWhat is energy?\nCapacity to do work.\n",
        )

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tok_v3.json"
            tok.save(p)
            loaded = BrainstineTokenizer.load(p)
            self.assertEqual(loaded.vocab_sha256, tok.vocab_sha256)
            self.assertEqual(loaded.encode(prompt, add_bos=True, add_eos=True), ids)

            # Tampered vocab triggers vocab_sha256 mismatch on load.
            raw = json.loads(p.read_text(encoding="utf-8"))
            raw["vocab_sha256"] = "0" * 64
            bad_p = Path(tmp) / "tok_bad.json"
            bad_p.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                BrainstineTokenizer.load(bad_p)

            # Legacy v2 payload loads with explicit 4-special mapping without breaking old artifacts.
            v2_vocab = {"<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3}
            for b in range(256):
                v2_vocab[f"<0x{b:02X}>"] = 4 + b
            v2_p = Path(tmp) / "tok_v2.json"
            v2_p.write_text(
                json.dumps(
                    {
                        "format_version": 2,
                        "tokenizer_type": "brainstine_bpe",
                        "byte_fallback": True,
                        "max_vocab_size": 260,
                        "special_tokens": {"<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3},
                        "token_to_id": v2_vocab,
                        "merges": [],
                    }
                ),
                encoding="utf-8",
            )
            v2_tok = BrainstineTokenizer.load(v2_p)
            self.assertEqual(v2_tok.format_version, 2)
            self.assertEqual(v2_tok.special_tokens, {"<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3})

    def test_fast_bpe_matches_naive_reference_and_runs_under_2s(self):
        texts = [
            json.loads(line)["text"]
            for line in PRETRAIN_JSONL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        subset = texts[:25]
        tok_fast = BrainstineTokenizer.train(subset, vocab_size=500, min_pair_freq=1)
        ref_vocab, ref_merges = _naive_reference_bpe_train(subset, vocab_size=500, min_pair_freq=1)
        self.assertEqual(tok_fast.token_to_id, ref_vocab)
        self.assertEqual(tok_fast.merges, ref_merges)

        t0 = time.perf_counter()
        full_tok = BrainstineTokenizer.train(texts, vocab_size=4096, min_pair_freq=1)
        elapsed = time.perf_counter() - t0
        self.assertEqual(full_tok.vocab_size, 4096)
        self.assertLess(elapsed, 2.0, f"Incremental BPE took {elapsed:.3f}s; expected < 2.0s")

    def test_sft_datasets_quality_17_categories_zero_leakage_and_keyword_consistency(self):
        train_rows = [
            json.loads(line)
            for line in SFT_TRAIN_JSONL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        val_rows = [
            json.loads(line)
            for line in SFT_VAL_JSONL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(train_rows), 72)
        self.assertEqual(len(val_rows), 30)

        train_cats = {r["task_category"] for r in train_rows}
        val_cats = {r["task_category"] for r in val_rows}
        self.assertEqual(len(train_cats), 17)
        self.assertEqual(train_cats, val_cats)

        # No duplicate example_ids and no train/val overlap in prompts or full conversations.
        all_ids = [r["example_id"] for r in train_rows + val_rows]
        self.assertEqual(len(all_ids), len(set(all_ids)))

        def first_user(row):
            for m in row["messages"]:
                if m["role"] == "user":
                    return " ".join(m["content"].lower().split())
            return ""

        def conv_sig(row):
            return tuple((m["role"], " ".join(m["content"].lower().split())) for m in row["messages"])

        self.assertEqual(set(map(first_user, train_rows)) & set(map(first_user, val_rows)), set())
        self.assertEqual(set(map(conv_sig, train_rows)) & set(map(conv_sig, val_rows)), set())

        # Every expected_keyword must match the record's gold final assistant answer.
        for split_name, rows in (("train", train_rows), ("val", val_rows)):
            for row in rows:
                asst = [m["content"] for m in row["messages"] if m["role"] == "assistant"][-1]
                for kw in row.get("expected_keywords", []):
                    self.assertTrue(
                        _keyword_matches(asst, kw),
                        f"{split_name} record {row['example_id']} keyword {kw!r} failed gold reply {asst!r}",
                    )

        # Check specific factual/math fixes.
        by_id = {r["example_id"]: r for r in train_rows + val_rows}
        self.assertEqual(by_id["sft-math-01"]["expected_keywords"], ["x = 7", "21"])
        self.assertEqual(by_id["sft-math-02"]["expected_keywords"], ["66", "60"])
        self.assertEqual(by_id["sft-reason-05"]["expected_keywords"], ["Monday", "Friday"])

    def test_pretraining_readme_char_count_and_odc_by_license_allowlist(self):
        texts = [
            json.loads(line)["text"]
            for line in PRETRAIN_JSONL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(texts), 224)
        self.assertEqual(sum(len(t) for t in texts), 59128)
        readme = PRETRAIN_README.read_text(encoding="utf-8")
        self.assertIn("59,128", readme)
        self.assertIn("224", readme)
        self.assertIn("ODC-By-1.0", KNOWLEDGE_ALLOWED_LICENSES)

    def test_stage_c_budget_engine_trimming_checkpoint_and_data_pipeline_contracts(self):
        # Verify Stage C default budget reconciliation in pretraining.py & train_cli.py
        pre_src = (REPO_ROOT / "brainstine" / "pretraining.py").read_text(encoding="utf-8")
        pre_tree = ast.parse(pre_src)
        stage_c_fn = next(
            n for n in pre_tree.body if isinstance(n, ast.FunctionDef) and n.name == "default_stage_c_scale"
        )
        defaults = {
            arg.arg: ast.literal_eval(val)
            for arg, val in zip(stage_c_fn.args.args[-len(stage_c_fn.args.defaults):], stage_c_fn.args.defaults)
        }
        self.assertEqual(defaults["max_steps"], 2442)
        self.assertEqual(defaults["max_tokens"], 20_000_000)
        self.assertEqual(defaults["min_corpus_tokens_required"], 100_000)
        self.assertLess((2442 - 1) * 8192, 20_000_000)
        self.assertGreaterEqual(2442 * 8192, 20_000_000)

        cli_src = (REPO_ROOT / "brainstine" / "train_cli.py").read_text(encoding="utf-8")
        self.assertIn('"--stage-c-steps"', cli_src)
        self.assertIn("default=2442", cli_src)

        engine_src = (REPO_ROOT / "brainstine" / "engine.py").read_text(encoding="utf-8")
        self.assertIn("_trim_batch_to_token_budget", engine_src)
        self.assertIn("_build_dataset_checksum_metadata", engine_src)
        self.assertIn("manifest_sha256", engine_src)
        self.assertIn("shard_sha256s", engine_src)

        ckpt_src = (REPO_ROOT / "brainstine" / "checkpoint.py").read_text(encoding="utf-8")
        self.assertIn("vocab_sha256", ckpt_src)
        self.assertIn("special_tokens", ckpt_src)

        dp_src = (REPO_ROOT / "brainstine" / "data_pipeline.py").read_text(encoding="utf-8")
        for sym in (
            '"ODC-By-1.0"',
            "ATTRIBUTION_REQUIRED_LICENSES",
            "PROVENANCE_STATUS_VALUES",
            "classify_provenance_status",
            "_GENERIC_PLACEHOLDERS",
            "processing_history",
        ):
            self.assertIn(sym, dp_src)


if __name__ == "__main__":
    unittest.main()
