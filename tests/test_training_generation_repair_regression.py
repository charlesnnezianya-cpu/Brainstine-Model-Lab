"""Fail-fast regression suite for Brainstine training, corpus curation, tokenizer, and generation repairs."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HAS_TORCH = importlib.util.find_spec("torch") is not None

from brainstine.corpus_engineering import clean_educational_text, normalize_prose_whitespace  # noqa: E402
from brainstine.generation_quality import analyze_generation_quality, detect_repetition_loop  # noqa: E402
from brainstine.tokenizer import (  # noqa: E402
    BrainstineTokenizer,
    assert_tokenizer_compatibility,
    verify_tokenizer_roundtrip,
)

EXPECTED_V3_VOCAB_SHA256 = "4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7"


class TestTokenizerAndQualityPurePython(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        tok_path = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
        if not tok_path.is_file():
            raise unittest.SkipTest(f"Production tokenizer missing: {tok_path}")
        cls.tokenizer = BrainstineTokenizer.load(tok_path)

    def test_v3_tokenizer_preserved_and_lossless_roundtrip(self) -> None:
        self.assertEqual(self.tokenizer.vocab_size, 4096)
        self.assertEqual(self.tokenizer.vocab_sha256, EXPECTED_V3_VOCAB_SHA256)

        report = verify_tokenizer_roundtrip(self.tokenizer)
        self.assertTrue(report["all_passed"], f"Round-trip failures: {report['failures']}")

        # Specific phrase reported during first training inspection must stay 100% lossless.
        for phrase in (
            "Water is important because",
            "Water is important because it dissolves essential nutrients.",
            "  leading and trailing  \n\n\tindented\n",
        ):
            ids = self.tokenizer.encode(phrase, add_bos=False, add_eos=False)
            self.assertEqual(self.tokenizer.decode(ids, skip_special_tokens=True), phrase)

    def test_whitespace_structure_exemptions_exclude_multispaces(self) -> None:
        exempt = set(self.tokenizer.whitespace_structure_token_ids())
        single_space = self.tokenizer.encode(" ", add_bos=False, add_eos=False)
        single_newline = self.tokenizer.encode("\n", add_bos=False, add_eos=False)
        self.assertEqual(len(single_space), 1)
        self.assertIn(single_space[0], exempt)
        if len(single_newline) == 1:
            self.assertIn(single_newline[0], exempt)
        # Double-space token (if merged in BPE) must NOT be exempted.
        double_space_id = self.tokenizer.token_to_id.get("  ")
        if double_space_id is not None:
            self.assertNotIn(double_space_id, exempt)

    def test_tokenizer_compatibility_check_catches_mismatch(self) -> None:
        ok = assert_tokenizer_compatibility(
            self.tokenizer,
            {
                "vocab_size": 4096,
                "format_version": 3,
                "vocab_sha256": EXPECTED_V3_VOCAB_SHA256,
                "pad_token_id": 0,
                "unk_token_id": 1,
                "bos_token_id": 2,
                "eos_token_id": 3,
                "special_tokens": self.tokenizer.special_tokens,
            },
        )
        self.assertTrue(ok["compatible"])
        with self.assertRaises(ValueError):
            assert_tokenizer_compatibility(
                self.tokenizer,
                {"vocab_size": 4096, "vocab_sha256": "0" * 64},
            )

    def test_normalize_prose_whitespace_preserves_code_and_paragraphs(self) -> None:
        raw_gutenberg = (
            "          CHAPTER I.\n\n"
            "   Down   the    rabbit-hole went    Alice   very quickly.\n\n"
            "    Second    paragraph with    excess spacing."
        )
        cleaned, norm_stats = normalize_prose_whitespace(raw_gutenberg, source="project_gutenberg_pd")
        self.assertGreater(norm_stats["lines_stripped_leading"], 0)
        self.assertGreater(norm_stats["lines_collapsed_multispace"], 0)
        self.assertIn("\n\n", cleaned)
        self.assertNotIn("    ", cleaned)
        self.assertIn("Down the rabbit-hole went Alice very quickly.", cleaned)

        code_doc = (
            "Recursion example:\n\n"
            "```python\n"
            "def fib(n):\n"
            "    if n < 2:\n"
            "        return n\n"
            "    return fib(n - 1) + fib(n - 2)\n"
            "```\n\n"
            "Also inline code line:\n"
            "    def helper(x):\n"
            "        return x + 1\n"
        )
        kept_text, kept_stats = clean_educational_text(code_doc, normalize_prose=True, source="wikibooks_en")
        self.assertTrue(kept_stats["prose_whitespace_normalized"])
        self.assertGreaterEqual(kept_stats["whitespace_stats"]["preserved_code_lines"], 7)
        self.assertIn("    if n < 2:\n        return n", kept_text)
        self.assertIn("    def helper(x):\n        return x + 1", kept_text)

    def test_curated_corpus_v3_report_and_v2_preservation(self) -> None:
        report_path = REPO_ROOT / "data" / "corpus_v3_curated" / "corpus_quality_report.json"
        if not report_path.is_file():
            self.skipTest("Curated corpus report not built yet.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        before = report["before_v2"]["train"]
        after = report["after_v3"]["train"]

        self.assertLessEqual(after["single_space_percent"], before["single_space_percent"])
        self.assertLess(after["multispace_docs"], before["multispace_docs"])
        self.assertLess(after["sources"]["project_gutenberg_pd"]["token_percent"], 25.0)
        self.assertEqual(
            report["three_way_overlap"],
            {"train_removed_heldout_overlap": 0, "train_val": 0, "train_test": 0, "val_test": 0},
        )
        self.assertTrue((REPO_ROOT / "data" / "corpus_v2_20m" / "splits" / "train_docs.jsonl").is_file())

    def test_generation_quality_diagnostics_detects_loops_and_passes_prose(self) -> None:
        loop_text = "Water is important because " + " ".join(["the"] * 40)
        loop_stats = analyze_generation_quality(loop_text, tokenizer=self.tokenizer)
        self.assertTrue(loop_stats["has_repetition_loop"])
        self.assertGreater(loop_stats["top_word_share"], 0.5)
        self.assertTrue(detect_repetition_loop(loop_text, tokenizer=self.tokenizer))

        good_text = (
            "Water is important because cells rely on it for biochemical reactions, "
            "nutrient transport, and temperature regulation across living organisms."
        )
        good_stats = analyze_generation_quality(good_text, tokenizer=self.tokenizer)
        self.assertFalse(good_stats["has_repetition_loop"])
        self.assertGreater(good_stats["distinct_2"], 0.7)
        self.assertEqual(good_stats["glued_long_word_count"], 0)

    def test_script_and_notebook_safety_contracts(self) -> None:
        script_src = (REPO_ROOT / "scripts" / "train_first_lm_colab.py").read_text(encoding="utf-8")
        nb_src = (REPO_ROOT / "notebooks" / "brainstine_first_lm_training_colab.ipynb").read_text(encoding="utf-8")
        ckpt_src = (REPO_ROOT / "brainstine" / "checkpoint.py").read_text(encoding="utf-8")

        ast.parse(script_src)
        ast.parse(ckpt_src)
        self.assertIn("--overwrite", script_src)
        self.assertIn("verify_checkpoint_dir_safe_to_write", script_src)
        self.assertIn("lm_v2_repaired", script_src)
        self.assertIn("brainstine_lm_v2_repaired", nb_src)
        self.assertIn("corpus_v3_curated", nb_src)
        self.assertIn("overwrite: bool = True", ckpt_src)


@unittest.skipUnless(HAS_TORCH, "PyTorch required for tensor-level LM/checkpoint/decoding tests")
class TestTrainingLossCheckpointAndDecodingPyTorch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import torch  # noqa: F401
        from brainstine.config import BrainstineConfig  # noqa: F401

        cls.torch = torch
        tok_path = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
        if tok_path.is_file():
            cls.tokenizer = BrainstineTokenizer.load(tok_path)
        else:
            cls.tokenizer = BrainstineTokenizer(vocab_size=512)
            cls.tokenizer.train(["Water is important because cells need energy and oxygen."])

    def _tiny_config(self) -> "BrainstineConfig":
        from brainstine.config import BrainstineConfig

        return BrainstineConfig(
            vocab_size=self.tokenizer.vocab_size,
            context_length=32,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            dropout=0.0,
            pad_token_id=self.tokenizer.pad_token_id,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

    def test_cross_doc_target_masking_and_train_eval_loss_parity(self) -> None:
        from brainstine.dataset import PreparedBatch
        from brainstine.model import BrainstineLM
        from brainstine.training import (
            create_optimizer,
            evaluate_step,
            mask_cross_document_targets_and_padding,
            train_accumulation_step,
        )

        torch = self.torch
        cfg = self._tiny_config()
        torch.manual_seed(7)
        model = BrainstineLM(cfg)
        model.eval()

        bos, eos, pad = cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id
        # Sequence with two packed docs + trailing pad.
        raw_seq = torch.tensor(
            [
                [bos, 20, 21, eos, bos, 25, 26, eos, pad, pad, pad],
                [bos, 30, 31, 32, eos, bos, 33, eos, pad, pad, pad],
            ],
            dtype=torch.long,
        )
        input_ids = raw_seq[:, :-1]
        targets = raw_seq[:, 1:]
        attn_mask = (input_ids != pad).long()

        masked = mask_cross_document_targets_and_padding(
            input_ids=input_ids,
            targets=targets,
            attention_mask=attn_mask,
            eos_token_id=eos,
            ignore_index=pad,
            mask_cross_document=True,
        )
        # Position where input_ids == eos must target ignore_index (pad), never cross-doc BOS.
        eos_positions = input_ids == eos
        self.assertTrue(bool((masked[eos_positions] == pad).all().item()))
        self.assertTrue(bool((masked[attn_mask == 0] == pad).all().item()))

        batch = PreparedBatch(
            input_ids=input_ids,
            targets=targets,
            attention_mask=attn_mask,
            raw_tokens=raw_seq,
        )
        ev = evaluate_step(
            model,
            batch,
            ignore_index=pad,
            isolate_documents=True,
            eos_token_id=eos,
            shift_targets=False,
        )
        opt = create_optimizer(model, learning_rate=1e-4)
        # Zero LR test check equivalence via compute before step on clone or 0 LR.
        opt_zero = create_optimizer(model, learning_rate=0.0)
        tr = train_accumulation_step(
            model=model,
            optimizer=opt_zero,
            micro_batches=[batch],
            ignore_index=pad,
            isolate_documents=True,
            eos_token_id=eos,
            shift_targets=False,
        )
        self.assertEqual(tr.num_non_pad_tokens, ev.num_non_pad_tokens)
        self.assertAlmostEqual(tr.loss, ev.loss, places=5)
        del opt

    def test_checkpoint_overwrite_protection_and_directory_guard(self) -> None:
        from brainstine.checkpoint import save_checkpoint, verify_checkpoint_dir_safe_to_write
        from brainstine.model import BrainstineLM

        cfg = self._tiny_config()
        model = BrainstineLM(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp)
            saved = save_checkpoint(ckpt_dir, model, step=5, name="best_val", overwrite=False)
            self.assertTrue(saved.is_file())
            with self.assertRaises(FileExistsError):
                save_checkpoint(ckpt_dir, model, step=6, name="best_val", overwrite=False)
            with self.assertRaises(FileExistsError):
                verify_checkpoint_dir_safe_to_write(ckpt_dir, allow_overwrite=False, resuming=False)
            # Resuming or explicit overwrite permits intentionally writing.
            verify_checkpoint_dir_safe_to_write(ckpt_dir, allow_overwrite=False, resuming=True)
            verify_checkpoint_dir_safe_to_write(ckpt_dir, allow_overwrite=True, resuming=False)

    def test_repetition_penalty_breaks_the_loop_without_starving_spaces(self) -> None:
        from brainstine.generation import generate_text
        from brainstine.model import BrainstineLM

        torch = self.torch
        cfg = self._tiny_config()
        model = BrainstineLM(cfg)
        model.eval()

        # Construct biased output head favoring alternating 'the' and ' ' (token 264) to mimic mode collapse.
        space_ids = self.tokenizer.encode(" ", add_bos=False, add_eos=False)
        the_ids = self.tokenizer.encode("the", add_bos=False, add_eos=False)
        word_ids = self.tokenizer.encode("energy", add_bos=False, add_eos=False)
        if len(space_ids) == 1 and len(the_ids) == 1 and len(word_ids) == 1:
            with torch.no_grad():
                model.lm_head.weight.zero_()
                if model.lm_head.bias is not None:
                    model.lm_head.bias.fill_(-10.0)
                model.tok_emb.weight.zero_()
                # Tie-safe: modulate final logits via lm_head only if untied; here weights are tied,
                # so verify via exempt_repetition_token_ids direct unit check on _apply_repetition_penalties.
            from brainstine.generation import _apply_repetition_penalties

            logits = torch.tensor([[0.0] * cfg.vocab_size])
            logits[0, space_ids[0]] = 5.0
            logits[0, the_ids[0]] = 5.0
            logits[0, word_ids[0]] = 4.6
            window = torch.tensor([[the_ids[0], space_ids[0], the_ids[0], space_ids[0]]], dtype=torch.long)

            penalized = _apply_repetition_penalties(
                logits,
                window,
                repetition_penalty=1.25,
                frequency_penalty=0.5,
                presence_penalty=0.2,
                exempt_token_ids=tuple(space_ids),
            )
            # Single space stays untouched, repeated 'the' drops below fresh word!
            self.assertAlmostEqual(float(penalized[0, space_ids[0]].item()), 5.0, places=5)
            self.assertLess(float(penalized[0, the_ids[0]].item()), float(penalized[0, word_ids[0]].item()))

        gen1 = torch.Generator(device="cpu").manual_seed(123)
        gen2 = torch.Generator(device="cpu").manual_seed(123)
        out1 = generate_text(
            model, self.tokenizer, "Water is important because",
            max_new_tokens=16, temperature=0.8, top_k=20,
            repetition_penalty=1.15, frequency_penalty=0.25, presence_penalty=0.10,
            no_repeat_ngram_size=3, generator=gen1,
        )
        out2 = generate_text(
            model, self.tokenizer, "Water is important because",
            max_new_tokens=16, temperature=0.8, top_k=20,
            repetition_penalty=1.15, frequency_penalty=0.25, presence_penalty=0.10,
            no_repeat_ngram_size=3, generator=gen2,
        )
        self.assertEqual(out1, out2)


if __name__ == "__main__":
    unittest.main()
