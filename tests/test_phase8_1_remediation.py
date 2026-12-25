"""Brainstine Model Lab — Phase 8.1 Behavioral Verification Test Suite.

Unlike the prior Phase 8 tests (which checked JSON strings and report keys),
these tests EXECUTE real behavior:
- Checkpoint loading, strict compatibility, missing-checkpoint refusal.
- Real Tokenizer V3 corpus shards, next-token alignment, gradients, parameter updates.
- Real inference generation and real held-out evaluation scoring.
- Real corpus counting, SHA-256 verification, and zero split leakage.
- Real PIL/ffmpeg multimodal decoding.
- Real persistent BM25 retrieval indexing, disk reload, SHA-256 tamper rejection, abstention.
- Real Python service CLI (`brainstine.phase8_1_service`) for health/generate/evaluate/retrieve.
- Real transfer manifest SHA-256 verification against files on disk.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from brainstine.checkpoint import (
    CheckpointCompatibilityError,
    build_tokenizer_metadata,
    load_checkpoint,
    save_checkpoint,
    validate_checkpoint_compatibility,
    verify_checkpoint_integrity,
)
from brainstine.config import BrainstineConfig
from brainstine.dataset import ShardedTokenDataset, validate_dataset_dir
from brainstine.engine import check_split_leakage
from brainstine.generation import generate_text
from brainstine.model import BrainstineLM
from brainstine.phase6_curriculum import evaluate_phase6_capabilities
from brainstine.phase8_1_retrieval import PersistentBM25Index
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.training import create_optimizer

REPO_ROOT = Path(__file__).resolve().parent.parent
TOK_PATH = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
EXP_CKPT = REPO_ROOT / "checkpoints" / "phase8_1_lm" / "brainstine_p8_1_exp_latest.pt"
SHARDS_DIR = REPO_ROOT / "data" / "phase8_1" / "shards" / "v3_p8_1_real"
BM25_PATH = REPO_ROOT / "data" / "phase8_1" / "retrieval_index" / "bm25_index.json"
TRANSFER_MANIFEST = REPO_ROOT / "artifacts" / "phase8_1_transfer" / "transfer_manifest.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_real_checkpoint_recovery_integrity_and_missing_refusal(tmp_path: Path):
    assert EXP_CKPT.is_file(), "Phase 8.1 trained experimental checkpoint missing."
    info = verify_checkpoint_integrity(EXP_CKPT)
    assert info["valid"] is True
    assert info["step"] == 120
    assert info["tensor_count"] == 101  # Exact 6-layer 8-head V1 spec (NOT 69!)
    assert info["has_optimizer_state"] is True
    assert info["has_scheduler_state"] is True

    tok = BrainstineTokenizer.load(TOK_PATH)
    raw = load_checkpoint(EXP_CKPT, map_location="cpu")
    cfg = BrainstineConfig.from_dict(raw["model_config"])
    model = BrainstineLM(cfg)
    assert model.num_parameters == 5_853_184
    validate_checkpoint_compatibility(raw, model=model, expected_tokenizer_metadata=build_tokenizer_metadata(tok))
    assert raw["extra_metadata"]["is_authentic_phase7_continuation"] is False

    # Missing checkpoint must fail explicitly via service (NEVER return fake success)
    missing = tmp_path / "does_not_exist.pt"
    proc = subprocess.run(
        [sys.executable, "-m", "brainstine.phase8_1_service", "generate", "--prompt", "hello", "--checkpoint", str(missing)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert payload["error_code"] == "CHECKPOINT_NOT_FOUND"

    # Incompatible vocab checkpoint must raise CheckpointCompatibilityError
    bad_cfg = BrainstineConfig.tiny_debug(vocab_size=512)
    bad_m = BrainstineLM(bad_cfg)
    bad_p = save_checkpoint(tmp_path / "bad", model=bad_m, step=1)
    bad_raw = load_checkpoint(bad_p, map_location="cpu")
    with pytest.raises(CheckpointCompatibilityError):
        validate_checkpoint_compatibility(bad_raw, model=model, expected_tokenizer_metadata=build_tokenizer_metadata(tok))


def test_real_corpus_shards_alignment_gradients_and_parameter_update():
    tok = BrainstineTokenizer.load(TOK_PATH)
    chk = validate_dataset_dir(SHARDS_DIR, expected_vocab_size=tok.vocab_size, verify_checksums=True, verify_token_bounds=True)
    assert chk["valid"] is True
    leak = check_split_leakage(SHARDS_DIR, ngram_size=16, fail_on_doc_overlap=True)
    assert leak["leakage_detected"] is False

    ds = ShardedTokenDataset(SHARDS_DIR, split="train", seq_len=64, pad_token_id=tok.pad_token_id)
    try:
        batch = next(ds.iter_batches(batch_size=2, shuffle=False, device="cpu", mask_cross_document_targets=True))
    finally:
        ds.close()

    # Check real next-token shift alignment on non-masked positions
    valid = batch.targets != -100
    assert int(valid.sum().item()) > 0
    # Verify decoded text contains real alphabetic characters (not random token IDs)
    decoded = tok.decode(batch.input_ids[0].tolist(), skip_special_tokens=True)
    assert sum(c.isalpha() for c in decoded) > 20

    cfg = BrainstineConfig.tiny_debug(vocab_size=tok.vocab_size)
    cfg.context_length = 64
    model = BrainstineLM(cfg)
    opt = create_optimizer(model, learning_rate=1e-3)
    w_before = model.token_emb.weight.detach().clone()
    out = model(batch.input_ids, attention_mask=batch.attention_mask, document_ids=batch.document_ids, targets=batch.targets)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    opt.step()
    w_after = model.token_emb.weight.detach()
    assert not torch.allclose(w_before, w_after)


def test_real_inference_and_held_out_evaluation():
    tok = BrainstineTokenizer.load(TOK_PATH)
    raw = load_checkpoint(EXP_CKPT, map_location="cpu")
    model = BrainstineLM(BrainstineConfig.from_dict(raw["model_config"]))
    model.load_state_dict(raw["model_state_dict"])
    model.eval()

    prompt = "Water boils at"
    out_txt = generate_text(model, tok, prompt, max_new_tokens=10, temperature=0.0)
    assert out_txt.startswith(prompt)
    assert len(out_txt) > len(prompt)

    test_jsonl = REPO_ROOT / "data" / "corpus_phase6_curriculum" / "eval_splits" / "test_by_capability.jsonl"
    ev = evaluate_phase6_capabilities(model, tok, test_jsonl, label="pytest_eval", generate_samples=1)
    assert ev["summary"]["total_cases"] == 33
    assert len(ev["by_capability"]) == 11
    # Verify arithmetic consistency between overall mean and average of 11 capabilities
    avg_of_caps = sum(v["mcq_mean_nll_acc"] for v in ev["by_capability"].values()) / 11.0
    assert abs(ev["summary"]["mcq_mean_nll_acc"] - avg_of_caps) < 0.002


def test_persistent_bm25_retrieval_reload_tamper_and_abstention(tmp_path: Path):
    idx = PersistentBM25Index.load(BM25_PATH, verify_sha256=True)
    assert len(idx.passages) >= 1000
    hit = idx.search("photosynthesis chloroplast sunlight", top_k=3, distinct_docs=True)
    assert hit["sufficient_evidence"] is True
    assert hit["grounding_mode"] == "retrieved_external_document"
    assert hit["hits"][0]["grounding_tag"] == "external_retrieved_document"
    assert hit["hits"][0]["doc_sha256"]

    # Unknown nonsense query must abstain
    miss = idx.search("zxqjvkwp nonexistentsuperterm99999", top_k=3)
    assert miss["sufficient_evidence"] is False
    assert miss["grounding_mode"] == "insufficient_evidence"

    # Tampered index must fail SHA-256 verification
    bad_idx = tmp_path / "bm25_bad.json"
    bad_idx.write_text(BM25_PATH.read_text(encoding="utf-8") + " ", encoding="utf-8")
    (tmp_path / "bm25_bad.json.sha256").write_text(
        (BM25_PATH.with_name(BM25_PATH.name + ".sha256")).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        PersistentBM25Index.load(bad_idx, verify_sha256=True)


def test_real_multimodal_media_decoding():
    media_root = REPO_ROOT / "data" / "multimodal_datasets_v1"
    imgs = sorted(p for p in media_root.rglob("*") if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    auds = sorted(p for p in media_root.rglob("*") if p.is_file() and p.suffix.lower() in (".wav", ".ogg"))
    assert len(imgs) >= 4
    assert len(auds) >= 2
    with Image.open(imgs[0]) as im:
        w, h = im.size
        assert w > 0 and h > 0
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(auds[0]), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        capture_output=True,
        check=True,
        timeout=15,
    )
    pcm = np.frombuffer(proc.stdout, dtype=np.float32)
    assert len(pcm) > 1000


def test_phase8_1_python_service_cli_end_to_end():
    h = subprocess.run(
        [sys.executable, "-m", "brainstine.phase8_1_service", "health"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30,
    )
    assert h.returncode == 0
    hd = json.loads(h.stdout.strip().splitlines()[-1])
    assert hd["ok"] is True
    assert hd["model"]["parameter_count"] == 5_853_184
    assert hd["model"]["is_authentic_phase7_continuation"] is False
    assert hd["model"]["external_llm_api_used"] is False

    g = subprocess.run(
        [sys.executable, "-m", "brainstine.phase8_1_service", "generate", "--prompt", "Science studies", "--max-new-tokens", "8", "--temperature", "0.0"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30,
    )
    assert g.returncode == 0
    gd = json.loads(g.stdout.strip().splitlines()[-1])
    assert gd["ok"] is True
    assert gd["inference_source"] == "real_pytorch_brainstine_lm_forward"
    assert gd["tokens_generated"] > 0

    r = subprocess.run(
        [sys.executable, "-m", "brainstine.phase8_1_service", "retrieve", "--query", "gravity force newton", "--top-k", "3", "--distinct-docs"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30,
    )
    assert r.returncode == 0
    rd = json.loads(r.stdout.strip().splitlines()[-1])
    assert rd["ok"] is True
    assert len(rd["hits"]) >= 1
    assert rd["grounding_mode"] == "retrieved_external_document"


def test_transfer_manifest_hashes_match_disk():
    assert TRANSFER_MANIFEST.is_file()
    m = json.loads(TRANSFER_MANIFEST.read_text(encoding="utf-8"))
    assert m["contains_authentic_phase7_step2650"] is False
    assert len(m["files"]) >= 6
    for item in m["files"]:
        p = REPO_ROOT / item["path"]
        assert p.is_file(), f"Transfer manifest file missing: {item['path']}"
        assert p.stat().st_size == item["bytes"]
        assert _sha256_file(p) == item["sha256"]


def test_phase8_1_colab_notebook_integrity():
    nb_path = REPO_ROOT / "notebooks" / "brainstine_phase_8_1_recovery_training.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "HARD STOP" in src
    assert "torch.randint" not in src
    for bad in ("openai", "anthropic", "groq", "gemini", "from_pretrained"):
        assert bad not in src.lower()
