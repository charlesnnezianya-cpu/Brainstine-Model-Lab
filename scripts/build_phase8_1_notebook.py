"""Generate and validate `notebooks/brainstine_phase_8_1_recovery_training.ipynb`.

Enforces:
- Clean Colab runtime compatibility (explicit Drive mount, hardware detection, no assumed GPU).
- Strict SHA-256 & Tokenizer V3 verification.
- NEVER silently initializes random weights if an expected checkpoint is missing.
- Real corpus shard training (zero torch.randint!) + held-out evaluation.
- Zero external/commercial LLM dependencies (no Gemini, OpenAI, Anthropic, Groq, HuggingFace).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = REPO_ROOT / "notebooks" / "brainstine_phase_8_1_recovery_training.ipynb"


def _md(lines: list[str]) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines]}


def _code(lines: list[str]) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in lines],
    }


def build_notebook() -> dict:
    cells = [
        _md([
            "# Brainstine Model Lab — Phase 8.1 Recovery & Genuine Training Notebook",
            "",
            "This notebook enforces strict integrity and honesty rules:",
            "- Never claims GPU training if only CPU is available.",
            "- Never silently initializes random weights if an expected historical checkpoint is missing.",
            "- Trains exclusively on real approved Tokenizer V3 corpus shards (never `torch.randint`).",
            "- Zero external/commercial LLM API dependencies.",
        ]),
        _code([
            "# 1. Hardware detection & Google Drive mount (if running in Colab)",
            "import os, platform, sys, torch",
            "from pathlib import Path",
            "IN_COLAB = 'google.colab' in sys.modules",
            "if IN_COLAB:",
            "    from google.colab import drive",
            "    drive.mount('/content/drive')",
            "CUDA_OK = bool(torch.cuda.is_available())",
            "DEVICE = 'cuda' if CUDA_OK else 'cpu'",
            "AMP_MODE = 'bf16' if (CUDA_OK and torch.cuda.is_bf16_supported()) else ('fp16' if CUDA_OK else 'none')",
            "print(f'Platform: {platform.platform()}')",
            "print(f'PyTorch: {torch.__version__} | Device: {DEVICE} | CUDA: {CUDA_OK} | AMP: {AMP_MODE}')",
            "if CUDA_OK:",
            "    props = torch.cuda.get_device_properties(0)",
            "    print(f'GPU: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GiB')",
            "else:",
            "    print('HONEST LABEL: CPU_ONLY_TRAINING_NO_GPU_DETECTED')",
        ]),
        _code([
            "# 2. Locate repository, authentic checkpoint (or explicit fresh experiment mode), and transfer manifest",
            "import hashlib, json",
            "REPO_DIR = Path(os.environ.get('BRAINSTINE_REPO_DIR', '/content/brainstine')) if IN_COLAB else Path.cwd()",
            "if str(REPO_DIR) not in sys.path:",
            "    sys.path.insert(0, str(REPO_DIR))",
            "DRIVE_ROOT = Path('/content/drive/MyDrive/brainstine_phase8_1')",
            "EXPECTED_TOK_SHA = '4db0749dce0becfd4a8a5c122d4f132d42f37db89eb6d19e99e17ebd148bb2a7'",
            "def sha256_file(p: Path) -> str:",
            "    h = hashlib.sha256()",
            "    with p.open('rb') as f:",
            "        for chunk in iter(lambda: f.read(1 << 20), b''):",
            "            h.update(chunk)",
            "    return h.hexdigest()",
            "TOK_PATH = REPO_DIR / 'data' / 'corpus_phase10' / 'tokenizer_v3.json'",
            "assert TOK_PATH.is_file(), f'HARD STOP: Tokenizer V3 missing at {TOK_PATH}'",
            "from brainstine.tokenizer import BrainstineTokenizer",
            "tok = BrainstineTokenizer.load(TOK_PATH)",
            "assert tok.vocab_sha256 == EXPECTED_TOK_SHA, f'HARD STOP: Tokenizer V3 hash mismatch: {tok.vocab_sha256}'",
            "print(f'Tokenizer V3 verified: vocab_size={tok.vocab_size}, sha256={tok.vocab_sha256[:16]}...')",
        ]),
        _code([
            "# 3. Strict Checkpoint Verification (HARD STOP if resuming and file is missing/corrupt!)",
            "RUN_MODE = os.environ.get('BRAINSTINE_RUN_MODE', 'resume_required')  # 'resume_required' or 'fresh_experiment'",
            "CKPT_CANDIDATES = [",
            "    DRIVE_ROOT / 'brainstine_step_002500.pt',",
            "    DRIVE_ROOT / 'brainstine_p8_1_exp_latest.pt',",
            "    REPO_DIR / 'checkpoints' / 'phase8_1_lm' / 'brainstine_p8_1_exp_latest.pt',",
            "]",
            "CKPT_PATH = next((p for p in CKPT_CANDIDATES if p.is_file()), None)",
            "if RUN_MODE == 'resume_required' and CKPT_PATH is None:",
            "    raise FileNotFoundError('HARD STOP: No authentic checkpoint found in Drive or workspace. Never silently initialize random weights on resume!')",
            "if CKPT_PATH is not None:",
            "    from brainstine.checkpoint import verify_checkpoint_integrity, load_checkpoint",
            "    info = verify_checkpoint_integrity(CKPT_PATH)",
            "    assert info.get('valid') is True, f'HARD STOP: Corrupt checkpoint: {info}'",
            "    sidecar = CKPT_PATH.with_name(CKPT_PATH.name + '.sha256')",
            "    actual_sha = sha256_file(CKPT_PATH)",
            "    if sidecar.is_file():",
            "        expected_sha = sidecar.read_text().strip().split()[0]",
            "        assert actual_sha == expected_sha, f'HARD STOP: SHA-256 mismatch: {actual_sha} != {expected_sha}'",
            "    print(f'Verified checkpoint: {CKPT_PATH} | step={info[\"step\"]} | tensors={info[\"tensor_count\"]} | sha={actual_sha[:16]}...')",
            "else:",
            "    print('EXPLICIT FRESH EXPERIMENT MODE: Starting from step=0 (NOT a continuation).')",
        ]),
        _code([
            "# 4. Verify REAL approved corpus shards & zero leakage (no random token generation)",
            "from brainstine.dataset import ShardedTokenDataset, validate_dataset_dir",
            "from brainstine.engine import check_split_leakage",
            "SHARDS_DIR = REPO_DIR / 'data' / 'phase8_1' / 'shards' / 'v3_p8_1_real'",
            "assert (SHARDS_DIR / 'manifest.json').is_file(), f'HARD STOP: Real corpus shards missing at {SHARDS_DIR}'",
            "ds_chk = validate_dataset_dir(SHARDS_DIR, expected_vocab_size=tok.vocab_size, verify_checksums=True, verify_token_bounds=True)",
            "assert ds_chk.get('valid') is True, f'HARD STOP: Invalid dataset shards: {ds_chk}'",
            "leak = check_split_leakage(SHARDS_DIR, ngram_size=16, fail_on_doc_overlap=True)",
            "assert not leak.get('leakage_detected'), f'HARD STOP: Split leakage detected: {leak}'",
            "print('Real corpus shards verified & contamination-free:', SHARDS_DIR)",
        ]),
        _code([
            "# 5. Preflight batch & real corpus training loop (saves resumable checkpoints to separate phase8_1_colab dir)",
            "from brainstine.config import BrainstineConfig",
            "from brainstine.model import BrainstineLM",
            "from brainstine.training import create_optimizer",
            "from brainstine.checkpoint import save_checkpoint, build_tokenizer_metadata, load_checkpoint",
            "OUT_DIR = (DRIVE_ROOT / 'phase8_1_colab_runs') if IN_COLAB else (REPO_DIR / 'checkpoints' / 'phase8_1_colab')",
            "OUT_DIR.mkdir(parents=True, exist_ok=True)",
            "cfg = BrainstineConfig.colab_starter(vocab_size=tok.vocab_size)",
            "model = BrainstineLM(cfg).to(DEVICE)",
            "opt = create_optimizer(model, learning_rate=3e-4, weight_decay=0.1)",
            "start_step = 0",
            "if CKPT_PATH is not None:",
            "    raw = load_checkpoint(CKPT_PATH, model=model, optimizer=opt, map_location=DEVICE)",
            "    start_step = int(raw.get('step', 0))",
            "MAX_NEW_STEPS = int(os.environ.get('BRAINSTINE_MAX_NEW_STEPS', '50'))",
            "ds = ShardedTokenDataset(SHARDS_DIR, split='train', seq_len=128, pad_token_id=tok.pad_token_id)",
            "it = ds.iter_batches(batch_size=8 if CUDA_OK else 4, shuffle=True, seed=42, device=DEVICE, mask_cross_document_targets=True)",
            "tokens_seen = 0",
            "model.train()",
            "for s in range(1, MAX_NEW_STEPS + 1):",
            "    try:",
            "        b = next(it)",
            "    except StopIteration:",
            "        it = ds.iter_batches(batch_size=8 if CUDA_OK else 4, shuffle=True, seed=42 + s, device=DEVICE, mask_cross_document_targets=True)",
            "        b = next(it)",
            "    opt.zero_grad(set_to_none=True)",
            "    out = model(b.input_ids, attention_mask=b.attention_mask, document_ids=b.document_ids, targets=b.targets)",
            "    assert torch.isfinite(out.loss), 'Non-finite loss detected'",
            "    out.loss.backward()",
            "    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)",
            "    opt.step()",
            "    tokens_seen += int((b.targets != -100).sum().item())",
            "    if s % 10 == 0 or s == MAX_NEW_STEPS:",
            "        print(f'step={start_step + s} loss={out.loss.item():.4f} tokens_seen={tokens_seen}')",
            "ds.close()",
            "saved = save_checkpoint(OUT_DIR, model=model, optimizer=opt, step=start_step + MAX_NEW_STEPS, name=f'brainstine_p8_1_colab_step_{start_step + MAX_NEW_STEPS:06d}', tokenizer_metadata=build_tokenizer_metadata(tok), extra_metadata={'device': DEVICE, 'cuda': CUDA_OK, 'tokens_seen_this_run': tokens_seen})",
            "saved_sha = sha256_file(saved)",
            "saved.with_name(saved.name + '.sha256').write_text(f'{saved_sha}  {saved.name}\\n')",
            "print(f'Saved: {saved} | sha256={saved_sha}')",
        ]),
        _code([
            "# 6. Held-out 11-capability evaluation on live trained model",
            "from brainstine.phase6_curriculum import evaluate_phase6_capabilities",
            "EVAL_JSONL = REPO_DIR / 'data' / 'corpus_phase6_curriculum' / 'eval_splits' / 'test_by_capability.jsonl'",
            "if EVAL_JSONL.is_file():",
            "    ev = evaluate_phase6_capabilities(model.cpu(), tok, EVAL_JSONL, label='phase8_1_colab_test', generate_samples=4)",
            "    print(json.dumps(ev['summary'], indent=2))",
            "else:",
            "    print('Eval split not found; skipping capability eval:', EVAL_JSONL)",
        ]),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return nb


def main() -> None:
    nb = build_notebook()
    # Validate syntax of every code cell and forbid external LLM references
    forbidden = ("openai", "anthropic", "groq", "gemini", "huggingface", "from_pretrained", "torch.randint")
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            ast.parse(src)
            low = src.lower()
            for bad in forbidden:
                assert bad not in low, f"Forbidden token {bad!r} in cell {idx}"
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    NB_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote & validated {NB_PATH} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
