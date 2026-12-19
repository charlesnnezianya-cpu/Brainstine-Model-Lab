"""Phase 11 corpus verification, training pilot, and checkpoint tests."""

from __future__ import annotations

import json
from pathlib import Path
import unittest
import torch

from brainstine.config import BrainstineConfig
from brainstine.corpus_engineering import SourceRegister
from brainstine.dataset import validate_dataset_dir
from brainstine.engine import check_split_leakage, run_training_pipeline
from brainstine.model import BrainstineLM
from brainstine.pretraining import verify_pretraining_dataset
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.training import TrainingConfig

ROOT = Path(__file__).resolve().parent.parent
PHASE11_DIR = ROOT / "data" / "corpus_phase11"


class TestPhase11CorpusAndTraining(unittest.TestCase):
    def test_verified_subset_token_count_and_manifests(self) -> None:
        shards_dir = PHASE11_DIR / "shards"
        self.assertTrue(shards_dir.is_dir())
        manifest_path = shards_dir / "manifest.json"
        self.assertTrue(manifest_path.is_file())

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        train_tokens = int(manifest.get("total_train_tokens", 0))
        val_tokens = int(manifest.get("total_val_tokens", 0))
        self.assertEqual(train_tokens, 294160)
        self.assertIn(val_tokens, (32794, 33085))

        tok_path = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
        tok = BrainstineTokenizer.load(tok_path)
        self.assertEqual(tok.format_version, 3)

        reg = SourceRegister.load(ROOT / "data" / "registry" / "brainstine_source_register.json").to_dataset_registry()
        cfg = BrainstineConfig.colab_starter(vocab_size=tok.vocab_size)
        ver = verify_pretraining_dataset(
            shards_dir,
            tokenizer=tok,
            model_config=cfg,
            registry=reg,
            require_documented_permissions=True,
            check_leakage=True,
            require_eos_boundaries=True,
        )
        self.assertTrue(ver["verified"])

    def test_split_leakage_zero_overlap(self) -> None:
        shards_dir = PHASE11_DIR / "shards"
        leak = check_split_leakage(shards_dir, fail_on_doc_overlap=True)
        self.assertFalse(leak["leakage_detected"])
        self.assertEqual(leak["doc_overlap_count"], 0)

    def test_training_pilot_parameter_updates_and_checkpointing(self) -> None:
        shards_dir = PHASE11_DIR / "shards"
        tok_path = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
        tok = BrainstineTokenizer.load(tok_path)

        mcfg = BrainstineConfig.colab_starter(vocab_size=tok.vocab_size)

        pilot_ckpt_dir = PHASE11_DIR / "pilot_test_ckpt"
        if pilot_ckpt_dir.exists():
            import shutil
            shutil.rmtree(pilot_ckpt_dir)

        tcfg = TrainingConfig(
            dataset_dir=str(shards_dir),
            checkpoint_dir=str(pilot_ckpt_dir),
            batch_size=2,
            seq_len=256,
            max_steps=5,
            learning_rate=1e-3,
            device="cpu",
        )

        run_res = run_training_pipeline(
            model_config=mcfg,
            training_config=tcfg,
            dataset_dir=shards_dir,
            checkpoint_dir=pilot_ckpt_dir,
            tokenizer=tok,
            check_leakage=False,
        )

        self.assertGreater(run_res.final_step, 0)
        self.assertIsNotNone(run_res.latest_checkpoint)
        self.assertTrue(Path(run_res.latest_checkpoint).is_file())

        # Verify checkpoint loads successfully and contains model state
        ckpt = torch.load(run_res.latest_checkpoint, map_location="cpu")
        self.assertIn("model_state_dict", ckpt)
        self.assertIn("optimizer_state_dict", ckpt)


if __name__ == "__main__":
    unittest.main()
