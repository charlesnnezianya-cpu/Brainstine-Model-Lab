"""Phase 14 Actual Acquisition, Shards, and Colab Notebook Tests."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from brainstine.config import BrainstineConfig
from brainstine.corpus_engineering import SourceRegister
from brainstine.dataset import validate_dataset_dir
from brainstine.engine import check_split_leakage
from brainstine.pretraining import verify_pretraining_dataset
from brainstine.tokenizer import BrainstineTokenizer

ROOT = Path(__file__).resolve().parent.parent
PHASE14_DIR = ROOT / "data" / "corpus_phase14"


class TestPhase14AcquisitionAndShards(unittest.TestCase):
    def test_phase14_shards_and_token_count(self) -> None:
        shards_dir = PHASE14_DIR / "shards"
        self.assertTrue(shards_dir.is_dir())
        manifest_path = shards_dir / "manifest.json"
        self.assertTrue(manifest_path.is_file())

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        train_tokens = int(manifest.get("total_train_tokens", 0))
        self.assertGreaterEqual(train_tokens, 300_000)

        tok_path = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
        tok = BrainstineTokenizer.load(tok_path)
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

    def test_colab_notebook_exists(self) -> None:
        nb_path = ROOT / "notebooks" / "brainstine_phase14_colab.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertIn("cells", nb)
        self.assertGreaterEqual(len(nb["cells"]), 4)


if __name__ == "__main__":
    unittest.main()
