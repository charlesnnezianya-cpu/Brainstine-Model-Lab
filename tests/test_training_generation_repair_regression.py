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
        from brainstine.model import BrainstineLM, build_document_ids
        from brainstine.training import (
            PreparedBatch,
            create_optimizer,
            evaluate_batches,
            evaluate_step,
            mask_cross_document_targets_and_padding,
            prepare_causal_lm_batch,
            train_accumulation_step,
        )

        torch = self.torch
        cfg = self._tiny_config()
        torch.manual_seed(7)
        model = BrainstineLM(cfg)
        model.eval()

        bos, eos, pad = cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id
        # seq1 packs two documents separated by [..., eos, bos, ...] (7 shifted tokens, 6 valid when isolated).
        # seq2 has a single shorter document (3 shifted tokens, 4 padding slots -> 3 valid tokens).
        seq1 = [bos, 20, 21, eos, bos, 25, 26, eos]
        seq2 = [bos, 30, 31, eos]

        masked_batch = prepare_causal_lm_batch(
            [seq1, seq2],
            pad_token_id=pad,
            eos_token_id=eos,
            mask_cross_document_targets=True,
        )
        self.assertIsInstance(masked_batch, PreparedBatch)
        self.assertEqual(tuple(masked_batch.input_ids.shape), (2, 7))
        self.assertEqual(tuple(masked_batch.targets.shape), (2, 7))
        self.assertEqual(tuple(masked_batch.attention_mask.shape), (2, 7))

        # Verify shifted alignment, cross-doc EOS->BOS masking at (0, 3), and padding masking at seq2[3:].
        self.assertEqual(masked_batch.input_ids[0].tolist(), seq1[:-1])
        self.assertEqual(int(masked_batch.input_ids[0, 3].item()), eos)
        self.assertEqual(int(masked_batch.targets[0, 3].item()), pad)
        self.assertEqual(masked_batch.targets[0, :3].tolist(), [20, 21, eos])
        self.assertEqual(masked_batch.targets[0, 4:].tolist(), [25, 26, eos])
        self.assertTrue(bool((masked_batch.attention_mask[1, 3:] == 0).all().item()))
        self.assertTrue(bool((masked_batch.targets[1, 3:] == pad).all().item()))

        # Build an unmasked shifted batch to verify runtime masking inside forward, eval, and train_accumulation_step.
        unmasked_batch = prepare_causal_lm_batch(
            [seq1, seq2],
            pad_token_id=pad,
            eos_token_id=eos,
            mask_cross_document_targets=False,
        )
        self.assertEqual(int(unmasked_batch.targets[0, 3].item()), bos)

        runtime_masked = mask_cross_document_targets_and_padding(
            input_ids=unmasked_batch.input_ids,
            targets=unmasked_batch.targets,
            attention_mask=unmasked_batch.attention_mask,
            eos_token_id=eos,
            ignore_index=pad,
            mask_cross_document=True,
        )
        self.assertTrue(bool(torch.equal(runtime_masked, masked_batch.targets)))

        doc_ids = build_document_ids(unmasked_batch.input_ids, eos_token_id=eos)
        self.assertEqual(doc_ids[0].tolist(), [0, 0, 0, 0, 1, 1, 1])

        expected_valid_tokens = 9  # 6 from seq1 (excluding EOS->BOS at col 3) + 3 from seq2 (excluding 4 pads)
        fwd_out = model(
            input_ids=unmasked_batch.input_ids,
            targets=unmasked_batch.targets,
            attention_mask=unmasked_batch.attention_mask,
            isolate_documents=True,
            ignore_index=pad,
            shift_targets=False,
        )
        ev_step = evaluate_step(
            model=model,
            input_ids=unmasked_batch.input_ids,
            targets=unmasked_batch.targets,
            attention_mask=unmasked_batch.attention_mask,
            ignore_index=pad,
            isolate_documents=True,
        )
        ev_batches = evaluate_batches(
            model=model,
            batches=[unmasked_batch],
            ignore_index=pad,
            isolate_documents=True,
        )
        opt_zero = create_optimizer(model, learning_rate=0.0)
        tr_step = train_accumulation_step(
            model=model,
            optimizer=opt_zero,
            micro_batches=[unmasked_batch],
            ignore_index=pad,
            isolate_documents=True,
        )
        self.assertEqual(ev_step.num_non_pad_tokens, expected_valid_tokens)
        self.assertEqual(ev_batches.num_non_pad_tokens, expected_valid_tokens)
        self.assertEqual(tr_step.num_non_pad_tokens, expected_valid_tokens)
        self.assertAlmostEqual(float(fwd_out.loss.item()), ev_step.loss, places=5)
        self.assertAlmostEqual(ev_batches.loss, ev_step.loss, places=5)
        self.assertAlmostEqual(tr_step.loss, ev_step.loss, places=5)

        # Also verify uneven 2-microbatch accumulation weighting parity.
        mb_a = prepare_causal_lm_batch([seq1], pad_token_id=pad, eos_token_id=eos, mask_cross_document_targets=False)
        mb_b = prepare_causal_lm_batch([seq2], pad_token_id=pad, eos_token_id=eos, mask_cross_document_targets=False)
        ev_split = evaluate_batches(model, [mb_a, mb_b], ignore_index=pad, isolate_documents=True)
        tr_split = train_accumulation_step(
            model=model,
            optimizer=opt_zero,
            micro_batches=[mb_a, mb_b],
            ignore_index=pad,
            isolate_documents=True,
        )
        self.assertEqual(tr_split.num_non_pad_tokens, expected_valid_tokens)
        self.assertEqual(ev_split.num_non_pad_tokens, expected_valid_tokens)
        self.assertAlmostEqual(tr_split.loss, ev_split.loss, places=5)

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
        from brainstine.generation import _apply_repetition_penalties, generate_text
        from brainstine.model import BrainstineLM

        torch = self.torch
        cfg = self._tiny_config()
        model = BrainstineLM(cfg)
        model.eval()
        self.assertTrue(hasattr(model, "token_emb"))
        self.assertTrue(hasattr(model, "final_norm"))
        self.assertTrue(hasattr(model, "lm_head"))

        space_ids = self.tokenizer.encode(" ", add_bos=False, add_eos=False)
        newline_ids = self.tokenizer.encode("\n", add_bos=False, add_eos=False)
        the_ids = self.tokenizer.encode("the", add_bos=False, add_eos=False)
        word2_ids = self.tokenizer.encode("light", add_bos=False, add_eos=False)
        word3_ids = self.tokenizer.encode("oxygen", add_bos=False, add_eos=False)
        word4_ids = self.tokenizer.encode("water", add_bos=False, add_eos=False)
        self.assertEqual(len(space_ids), 1)
        self.assertEqual(len(newline_ids), 1)
        self.assertEqual(len(the_ids), 1)
        self.assertEqual(len(word2_ids), 1)
        self.assertEqual(len(word3_ids), 1)
        self.assertEqual(len(word4_ids), 1)

        space_id = space_ids[0]
        newline_id = newline_ids[0]
        the_id = the_ids[0]
        word2_id = word2_ids[0]
        word3_id = word3_ids[0]
        word4_id = word4_ids[0]

        # Configure real BrainstineLM layers (final_norm.bias + tied token_emb/lm_head.weight)
        # so unpenalized greedy decoding reproduces a pathological "the" repetition loop.
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
            model.final_norm.bias[0] = 1.0
            model.token_emb.weight[the_id, 0] = 6.0
            model.token_emb.weight[word2_id, 0] = 5.5
            model.token_emb.weight[space_id, 0] = 5.1
            model.token_emb.weight[newline_id, 0] = 5.05
            model.token_emb.weight[word3_id, 0] = 4.6
            model.token_emb.weight[word4_id, 0] = 4.5

        prompt = "Water is\nenergy"
        prompt_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long)

        # Direct logit check through real BrainstineLM.forward + _apply_repetition_penalties.
        raw_logits = model(prompt_tensor).logits[:, -1, :].float()
        exempt_ids = self.tokenizer.whitespace_structure_token_ids()
        penalized_logits = _apply_repetition_penalties(
            raw_logits,
            window=torch.cat([prompt_tensor, torch.tensor([[the_id, the_id]], dtype=torch.long)], dim=1),
            repetition_penalty=1.25,
            frequency_penalty=0.5,
            presence_penalty=0.2,
            exempt_token_ids=exempt_ids,
        )
        self.assertAlmostEqual(float(penalized_logits[0, space_id].item()), 5.1, places=5)
        self.assertAlmostEqual(float(penalized_logits[0, newline_id].item()), 5.05, places=5)
        self.assertLess(float(penalized_logits[0, the_id].item()), float(penalized_logits[0, word2_id].item()))

        # 1) Without penalties, real BrainstineLM greedy decoding collapses into a "the" loop.
        loop_out = generate_text(
            model,
            self.tokenizer,
            prompt,
            max_new_tokens=10,
            do_sample=False,
            temperature=0.0,
            repetition_penalty=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
        )
        loop_cont = loop_out[len(prompt) :]
        self.assertEqual(loop_cont, "the" * 10)
        self.assertTrue(analyze_generation_quality(loop_out, tokenizer=self.tokenizer)["has_repetition_loop"])

        # 2) Penalties WITHOUT whitespace exemption starve both ' ' and '\n' already in the prompt.
        starved_out = generate_text(
            model,
            self.tokenizer,
            prompt,
            max_new_tokens=6,
            do_sample=False,
            temperature=0.0,
            repetition_penalty=1.25,
            frequency_penalty=0.5,
            presence_penalty=0.2,
            exempt_repetition_token_ids=(),
            auto_exempt_whitespace=False,
            no_repeat_ngram_size=3,
        )
        starved_cont = starved_out[len(prompt) :]
        self.assertNotIn(" ", starved_cont)
        self.assertNotIn("\n", starved_cont)

        # 3) Penalties WITH auto_exempt_whitespace=True break the "the" loop while preserving ' ' and '\n'.
        repaired_out = generate_text(
            model,
            self.tokenizer,
            prompt,
            max_new_tokens=6,
            do_sample=False,
            temperature=0.0,
            repetition_penalty=1.25,
            frequency_penalty=0.5,
            presence_penalty=0.2,
            auto_exempt_whitespace=True,
            no_repeat_ngram_size=3,
        )
        repaired_cont = repaired_out[len(prompt) :]
        self.assertEqual(repaired_cont.count("the"), 1)
        self.assertIn(" ", repaired_cont)
        self.assertIn("\n", repaired_cont)

        # 4) Seeded stochastic sampling remains deterministic with repetition penalties + space exemption.
        gen1 = torch.Generator(device="cpu").manual_seed(123)
        gen2 = torch.Generator(device="cpu").manual_seed(123)
        out1 = generate_text(
            model,
            self.tokenizer,
            prompt,
            max_new_tokens=16,
            temperature=0.8,
            top_k=20,
            repetition_penalty=1.15,
            frequency_penalty=0.25,
            presence_penalty=0.10,
            no_repeat_ngram_size=3,
            generator=gen1,
        )
        out2 = generate_text(
            model,
            self.tokenizer,
            prompt,
            max_new_tokens=16,
            temperature=0.8,
            top_k=20,
            repetition_penalty=1.15,
            frequency_penalty=0.25,
            presence_penalty=0.10,
            no_repeat_ngram_size=3,
            generator=gen2,
        )
        self.assertEqual(out1, out2)


if __name__ == "__main__":
    unittest.main()
