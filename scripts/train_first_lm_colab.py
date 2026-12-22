#!/usr/bin/env python3
"""Turnkey, verifiable first genuine language-model training script for Brainstine.

Designed to run end-to-end on a Google Colab GPU (T4 / L4 / A100) with persistent
Google Drive checkpointing, while also supporting an explicitly labeled CPU smoke
test (``--cpu-smoke``) and a pure-Python manifest/config dry-run (``--dry-run``).

Uses only existing Brainstine modules:
- ``brainstine.config`` (``BrainstineConfig``, ``TrainingConfig``)
- ``brainstine.model`` (``BrainstineLM``, ``validate_architecture_consistency``)
- ``brainstine.tokenizer`` (``BrainstineTokenizer``)
- ``brainstine.dataset`` (``ShardedTokenDataset``, ``validate_dataset_dir``, ``compute_file_sha256``)
- ``brainstine.training`` (``CosineWarmupScheduler``, ``create_optimizer``, ``evaluate_batches``,
  ``get_device_info``, ``get_memory_stats``, ``resolve_amp_settings``, ``select_device``,
  ``train_accumulation_step``)
- ``brainstine.engine`` (``EpochBatchCursor``, ``TrainingInstabilityError``,
  ``_validate_vocab_and_specials``, ``analyze_training_health``, ``check_split_leakage``)
- ``brainstine.checkpoint`` (``build_tokenizer_metadata``, ``find_latest_checkpoint``,
  ``load_checkpoint``, ``load_model_from_checkpoint``, ``save_checkpoint``,
  ``verify_checkpoint_integrity``)
- ``brainstine.generation`` (``generate_text``)

Contains ZERO external pretrained models, ZERO paid APIs, and ZERO fabricated metrics.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Verified corpus_v2_20m shard expectations (exact on-disk BSTNSHD1 uint16 counts).
EXPECTED_CORPUS_DIR = "data/corpus_v2_20m/shards"
EXPECTED_TOKENIZER_PATH = "data/corpus_phase10/tokenizer_v3.json"
EXPECTED_VOCAB_SIZE = 4096
EXPECTED_SHARD_COUNTS: Dict[str, int] = {"train": 25, "val": 2, "test": 2}
EXPECTED_TOKEN_COUNTS: Dict[str, int] = {
    "train": 12_755_301,
    "val": 579_526,
    "test": 846_448,
}
EXPECTED_DOC_COUNTS: Dict[str, int] = {"train": 3_287, "val": 163, "test": 257}

DEFAULT_EVAL_PROMPTS: Tuple[str, ...] = (
    "In physics, energy is conserved when",
    "The cell nucleus contains genetic material called",
    "A prime number greater than one is divisible only by",
    "In software engineering, version control allows teams to",
    "Water is important because",
    "Photosynthesis is the process by which",
)

PROFILES: Dict[str, Dict[str, Any]] = {
    "cpu_smoke": {
        "model_preset": "tiny_debug",
        "seq_len": 32,
        "batch_size": 2,
        "grad_accum_steps": 1,
        "learning_rate": 3e-4,
        "min_learning_rate": 3e-5,
        "warmup_steps": 1,
        "max_steps": 3,
        "eval_interval": 1,
        "checkpoint_interval": 3,
        "log_interval": 1,
        "max_val_batches": 4,
        "max_test_batches": 4,
        "mixed_precision": "none",
        "evidence_grade": "smoke_only",
        "run_mode": "CPU_SMOKE_TEST_NOT_GPU_TRAINING",
    },
    "t4_starter": {
        "model_preset": "colab_starter",
        "seq_len": 256,
        "batch_size": 32,
        "grad_accum_steps": 4,
        "learning_rate": 6e-4,
        "min_learning_rate": 6e-5,
        "warmup_steps": 50,
        "max_steps": 400,
        "eval_interval": 50,
        "checkpoint_interval": 50,
        "log_interval": 10,
        "max_val_batches": None,
        "max_test_batches": None,
        "mixed_precision": "auto",
        "evidence_grade": "gpu_training_run",
        "run_mode": "GPU_PRETRAINING_COLAB_STARTER",
    },
    "l4_starter": {
        "model_preset": "colab_starter",
        "seq_len": 256,
        "batch_size": 64,
        "grad_accum_steps": 2,
        "learning_rate": 6e-4,
        "min_learning_rate": 6e-5,
        "warmup_steps": 50,
        "max_steps": 400,
        "eval_interval": 50,
        "checkpoint_interval": 50,
        "log_interval": 10,
        "max_val_batches": None,
        "max_test_batches": None,
        "mixed_precision": "auto",
        "evidence_grade": "gpu_training_run",
        "run_mode": "GPU_PRETRAINING_COLAB_STARTER",
    },
    "a100_starter": {
        "model_preset": "colab_starter",
        "seq_len": 256,
        "batch_size": 64,
        "grad_accum_steps": 2,
        "learning_rate": 6e-4,
        "min_learning_rate": 6e-5,
        "warmup_steps": 50,
        "max_steps": 400,
        "eval_interval": 50,
        "checkpoint_interval": 50,
        "log_interval": 10,
        "max_val_batches": None,
        "max_test_batches": None,
        "mixed_precision": "auto",
        "evidence_grade": "gpu_training_run",
        "run_mode": "GPU_PRETRAINING_COLAB_STARTER",
    },
    "colab_medium_4096": {
        "model_preset": "colab_medium_4096",
        "seq_len": 256,
        "batch_size": 32,
        "grad_accum_steps": 4,
        "learning_rate": 4e-4,
        "min_learning_rate": 4e-5,
        "warmup_steps": 60,
        "max_steps": 400,
        "eval_interval": 50,
        "checkpoint_interval": 50,
        "log_interval": 10,
        "max_val_batches": None,
        "max_test_batches": None,
        "mixed_precision": "auto",
        "evidence_grade": "gpu_training_run",
        "run_mode": "GPU_PRETRAINING_COLAB_MEDIUM_4096",
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_sha256_sidecar(path: Path) -> str:
    digest = _file_sha256(path)
    sidecar = path.with_name(path.name + ".sha256")
    sidecar.write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def _get_git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or None
    except Exception:
        return None


def _check_three_way_doc_leakage(dataset_dir: Path) -> Dict[str, Any]:
    """Verify zero exact normalized-document overlap across train, val, and test."""
    candidates = [dataset_dir / "splits", dataset_dir.parent / "splits"]
    splits_dir = next((p for p in candidates if (p / "train_docs.jsonl").is_file()), None)
    if splits_dir is None:
        return {"performed": False, "reason": "splits/*_docs.jsonl not found"}

    hashes: Dict[str, Set[bytes]] = {}
    counts: Dict[str, int] = {}
    for split in ("train", "val", "test"):
        fp = splits_dir / f"{split}_docs.jsonl"
        if not fp.is_file():
            continue
        seen: Set[bytes] = set()
        n_docs = 0
        with fp.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                text = rec.get("text", "")
                if isinstance(text, str) and text.strip():
                    norm = " ".join(text.lower().split())
                    seen.add(hashlib.sha256(norm.encode("utf-8")).digest())
                    n_docs += 1
        hashes[split] = seen
        counts[split] = n_docs

    overlaps: Dict[str, int] = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if a in hashes and b in hashes:
            overlaps[f"{a}_{b}"] = len(hashes[a] & hashes[b])

    has_overlap = any(v > 0 for v in overlaps.values())
    return {
        "performed": True,
        "splits_dir": str(splits_dir),
        "doc_counts": counts,
        "pairwise_overlaps": overlaps,
        "leakage_detected": has_overlap,
    }


def _select_profile(requested: str, cpu_smoke: bool, cuda_available: bool, gpu_mem_gib: float) -> str:
    if cpu_smoke:
        return "cpu_smoke"
    if requested != "auto":
        return requested
    if not cuda_available:
        raise RuntimeError(
            "No CUDA GPU detected with --profile auto. To run a genuine GPU training run, "
            "execute this script on a Colab GPU runtime (Runtime -> Change runtime type -> T4/L4/A100 GPU). "
            "For an explicitly labeled local verification only, pass --cpu-smoke."
        )
    if gpu_mem_gib >= 35.0:
        return "a100_starter"
    if gpu_mem_gib >= 20.0:
        return "l4_starter"
    return "t4_starter"


def _build_model_config(preset: str, vocab_size: int, pad_id: int, bos_id: int, eos_id: int) -> Any:
    from brainstine.config import BrainstineConfig

    if preset == "tiny_debug":
        cfg = BrainstineConfig.tiny_debug(vocab_size=vocab_size)
        return BrainstineConfig(
            **{
                **cfg.to_dict(),
                "pad_token_id": pad_id,
                "bos_token_id": bos_id,
                "eos_token_id": eos_id,
            }
        )
    if preset == "colab_starter":
        cfg = BrainstineConfig.colab_starter(vocab_size=vocab_size)
        return BrainstineConfig(
            **{
                **cfg.to_dict(),
                "pad_token_id": pad_id,
                "bos_token_id": bos_id,
                "eos_token_id": eos_id,
            }
        )
    if preset == "colab_medium_4096":
        return BrainstineConfig(
            vocab_size=vocab_size,
            context_length=256,
            d_model=384,
            n_layers=8,
            n_heads=6,
            d_ff=1536,
            dropout=0.1,
            pad_token_id=pad_id,
            bos_token_id=bos_id,
            eos_token_id=eos_id,
        )
    raise ValueError(f"Unknown model preset: {preset!r}")


def _verify_corpus_and_tokenizer_pure_python(
    dataset_dir: Path,
    tokenizer_path: Path,
    strict_expected_counts: bool = True,
) -> Dict[str, Any]:
    """Verify tokenizer V3, manifest.json, all shard headers/SHA-256s, and token bounds."""
    from brainstine.dataset import validate_dataset_dir
    from brainstine.tokenizer import BrainstineTokenizer, verify_tokenizer_roundtrip

    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

    tokenizer = BrainstineTokenizer.load(tokenizer_path)
    roundtrip = verify_tokenizer_roundtrip(tokenizer)
    if not roundtrip.get("all_passed"):
        raise ValueError(f"Tokenizer lossless round-trip check failed: {roundtrip.get('failures')}")
    tok_file_sha = _file_sha256(tokenizer_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = _file_sha256(manifest_path)

    if int(manifest.get("vocab_size", -1)) != tokenizer.vocab_size:
        raise ValueError(
            f"Manifest vocab_size={manifest.get('vocab_size')} != tokenizer vocab_size={tokenizer.vocab_size}"
        )

    man_tok = manifest.get("tokenizer") or {}
    if man_tok.get("vocab_sha256") and man_tok["vocab_sha256"] != tokenizer.vocab_sha256:
        raise ValueError(
            f"Manifest tokenizer vocab_sha256={man_tok['vocab_sha256']} != loaded {tokenizer.vocab_sha256}"
        )
    if man_tok.get("file_sha256") and man_tok["file_sha256"] != tok_file_sha:
        raise ValueError(
            f"Manifest tokenizer file_sha256={man_tok['file_sha256']} != actual {tok_file_sha}"
        )

    val_report = validate_dataset_dir(
        dataset_dir,
        expected_vocab_size=tokenizer.vocab_size,
        verify_checksums=True,
        verify_token_bounds=True,
    )

    splits_summary = val_report.get("splits", {})
    if strict_expected_counts:
        for split, exp_shards in EXPECTED_SHARD_COUNTS.items():
            actual = splits_summary.get(split) or {}
            if int(actual.get("num_shards", -1)) != exp_shards:
                raise ValueError(
                    f"Split {split!r} shard count mismatch: expected {exp_shards}, got {actual.get('num_shards')}"
                )
            if int(actual.get("num_tokens", -1)) != EXPECTED_TOKEN_COUNTS[split]:
                raise ValueError(
                    f"Split {split!r} token count mismatch: expected {EXPECTED_TOKEN_COUNTS[split]:,}, "
                    f"got {actual.get('num_tokens')}"
                )

    leakage_3way = _check_three_way_doc_leakage(dataset_dir)
    if leakage_3way.get("leakage_detected"):
        raise ValueError(f"Cross-split document leakage detected: {leakage_3way}")

    return {
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_format_version": int(getattr(tokenizer, "format_version", 3)),
        "tokenizer_vocab_size": int(tokenizer.vocab_size),
        "tokenizer_vocab_sha256": str(tokenizer.vocab_sha256),
        "tokenizer_file_sha256": tok_file_sha,
        "tokenizer_roundtrip": roundtrip,
        "special_tokens": {
            "pad_token_id": int(tokenizer.pad_token_id),
            "unk_token_id": int(tokenizer.unk_token_id),
            "bos_token_id": int(tokenizer.bos_token_id),
            "eos_token_id": int(tokenizer.eos_token_id),
        },
        "dataset_dir": str(dataset_dir),
        "manifest_sha256": manifest_sha,
        "validation_report": val_report,
        "doc_counts_from_manifest": {
            "train": manifest.get("train_documents"),
            "val": manifest.get("val_documents"),
            "test": manifest.get("test_documents"),
        },
        "unique_train_tokens": int((splits_summary.get("train") or {}).get("num_tokens", 0)),
        "held_out_val_tokens": int((splits_summary.get("val") or {}).get("num_tokens", 0)),
        "held_out_test_tokens": int((splits_summary.get("test") or {}).get("num_tokens", 0)),
        "three_way_doc_leakage": leakage_3way,
    }


def _collect_eval_batches(dataset: Any, batch_size: int, max_batches: Optional[int]) -> List[Any]:
    batches: List[Any] = []
    for idx, batch in enumerate(
        dataset.iter_batches(batch_size=batch_size, shuffle=False, mask_cross_document_targets=True)
    ):
        batches.append(batch)
        if max_batches is not None and (idx + 1) >= max_batches:
            break
    return batches


def _sample_prompts(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    seed: int,
    frequency_penalty: float = 0.25,
    presence_penalty: float = 0.10,
    no_repeat_ngram_size: Optional[int] = 3,
) -> List[Dict[str, Any]]:
    import torch
    from brainstine.generation import analyze_generation_quality, generate_text

    device = next(model.parameters()).device
    suppress_ids = tuple(
        t
        for t in (
            getattr(tokenizer, "pad_token_id", None),
            getattr(tokenizer, "unk_token_id", None),
            getattr(tokenizer, "bos_token_id", None),
        )
        if t is not None
    )
    samples: List[Dict[str, Any]] = []
    for idx, prompt in enumerate(prompts):
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + idx)
        text = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            auto_exempt_whitespace=True,
            no_repeat_ngram_size=no_repeat_ngram_size,
            suppress_token_ids=suppress_ids,
            do_sample=temperature > 0.0,
            add_bos=True,
            stop_on_eos=True,
            skip_special_tokens=True,
            generator=gen,
        )
        quality = analyze_generation_quality(text, tokenizer=tokenizer)
        samples.append(
            {
                "prompt": prompt,
                "output": text,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "repetition_penalty": repetition_penalty,
                "frequency_penalty": frequency_penalty,
                "presence_penalty": presence_penalty,
                "no_repeat_ngram_size": no_repeat_ngram_size,
                "quality_metrics": quality,
                "seed": seed + idx,
            }
        )
    return samples


def _render_markdown_report(evidence: Dict[str, Any]) -> str:
    hw = evidence.get("hardware", {})
    corpus = evidence.get("corpus_verification", {})
    model_info = evidence.get("model", {})
    base_val = evidence.get("baseline_val_metrics") or {}
    best_val = evidence.get("best_val_metrics") or {}
    test_m = evidence.get("final_test_metrics") or {}
    reload_chk = evidence.get("reload_verification") or {}
    train_sum = evidence.get("training_summary") or {}

    lines = [
        "# Brainstine First LM Training Evidence Report",
        "",
        f"- **Generated (UTC):** `{evidence.get('generated_at_utc')}`",
        f"- **Run mode:** `{evidence.get('run_mode')}`",
        f"- **Evidence grade:** `{evidence.get('evidence_grade')}`",
        f"- **Git commit:** `{evidence.get('git_commit') or 'unavailable (no .git in environment)'}`",
        f"- **Learning verified:** `{evidence.get('learning_verified')}`",
        "",
        "## Hardware & Software",
        f"- **Device:** `{hw.get('device')}`",
        f"- **GPU:** `{hw.get('gpu_name') or 'CPU only'}`",
        f"- **VRAM (GiB):** `{hw.get('gpu_total_memory_gib')}`",
        f"- **PyTorch / CUDA:** `{hw.get('torch_version')}` / `{hw.get('cuda_version')}`",
        f"- **Precision:** `{train_sum.get('resolved_precision')}`",
        f"- **Peak allocated memory (MiB):** `{train_sum.get('peak_memory_mib')}`",
        "",
        "## Verified Corpus & Tokenizer",
        f"- **Tokenizer:** `{corpus.get('tokenizer_path')}` (v{corpus.get('tokenizer_format_version')}, vocab={corpus.get('tokenizer_vocab_size')})",
        f"- **Tokenizer vocab SHA-256:** `{corpus.get('tokenizer_vocab_sha256')}`",
        f"- **Dataset manifest SHA-256:** `{corpus.get('manifest_sha256')}`",
        f"- **Unique train tokens:** `{corpus.get('unique_train_tokens', 0):,}`",
        f"- **Held-out val tokens:** `{corpus.get('held_out_val_tokens', 0):,}`",
        f"- **Held-out test tokens:** `{corpus.get('held_out_test_tokens', 0):,}`",
        f"- **3-way doc leakage detected:** `{corpus.get('three_way_doc_leakage', {}).get('leakage_detected')}`",
        "",
        "## Model & Training",
        f"- **Architecture:** `{model_info.get('architecture')}` (`{model_info.get('preset')}`)",
        f"- **Unique tied parameters:** `{model_info.get('num_parameters', 0):,}`",
        f"- **Steps completed:** `{train_sum.get('final_step')}` (start={train_sum.get('start_step')})",
        f"- **Epoch reached:** `{train_sum.get('final_epoch')}`",
        f"- **Tokens processed (non-pad):** `{train_sum.get('total_non_pad_tokens_seen', 0):,}`",
        f"- **Elapsed (s):** `{train_sum.get('elapsed_sec')}`",
        f"- **Mean throughput (tok/s):** `{train_sum.get('mean_tokens_per_sec')}`",
        f"- **Skipped AMP overflow steps:** `{train_sum.get('skipped_amp_steps', 0)}`",
        "",
        "## Validation & Held-Out Test Comparison",
        f"- **Untrained step-0 val loss / ppl:** `{base_val.get('val_loss')}` / `{base_val.get('val_perplexity')}`",
        f"- **Best trained val loss / ppl:** `{best_val.get('val_loss')}` / `{best_val.get('val_perplexity')}` (step {best_val.get('step')})",
        f"- **Val loss delta (trained - untrained):** `{evidence.get('val_loss_delta')}`",
        f"- **Final held-out test loss / ppl / acc:** `{test_m.get('test_loss')}` / `{test_m.get('test_perplexity')}` / `{test_m.get('test_accuracy')}`",
        "",
        "## Checkpoint Reload Integrity",
        f"- **Selected checkpoint:** `{reload_chk.get('checkpoint_path')}`",
        f"- **Checkpoint SHA-256:** `{reload_chk.get('checkpoint_sha256')}`",
        f"- **weights_only=True finite check:** `{reload_chk.get('integrity_valid')}`",
        f"- **Fresh-model exact weight equality:** `{reload_chk.get('weights_exact_equal')}`",
        f"- **Reloaded val loss:** `{reload_chk.get('reloaded_val_loss')}`",
        "",
        "## Generation Samples (After Training, From Reloaded Checkpoint)",
    ]
    for sample in evidence.get("post_training_samples", []):
        qm = sample.get("quality_metrics") or {}
        lines.append(f"- **Prompt:** `{sample['prompt']}`")
        lines.append(f"  - **Output:** `{sample['output']}`")
        if qm:
            lines.append(
                f"  - **Quality:** `loop={qm.get('has_repetition_loop')}`, "
                f"`distinct_2={qm.get('distinct_2')}`, `top_word_share={qm.get('top_word_share')}`"
            )
    lines.append("")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="First genuine Brainstine LM training & verification workflow (Colab GPU ready)."
    )
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / EXPECTED_CORPUS_DIR)
    parser.add_argument("--tokenizer-path", type=Path, default=REPO_ROOT / EXPECTED_TOKENIZER_PATH)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "lm_v2_repaired",
        help="Persistent output dir (pass Google Drive path on Colab).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing checkpoint/evidence directory.",
    )
    parser.add_argument(
        "--profile",
        choices=("auto", "cpu_smoke", "t4_starter", "l4_starter", "a100_starter", "colab_medium_4096"),
        default="auto",
    )
    parser.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="Run an explicitly labeled tiny CPU smoke test (NOT a GPU training run).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify tokenizer, shards, SHA-256 checksums, and 3-way leakage without PyTorch.",
    )
    parser.add_argument("--resume-from", type=str, default=None, help="'latest' or path to .pt checkpoint.")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-new-tokens", type=int, default=64)
    parser.add_argument("--allow-non-default-counts", action="store_true")
    parser.add_argument(
        "--write-repo-report",
        action="store_true",
        help="Also write docs/FIRST_LM_TRAINING_EVIDENCE.{json,md} inside the repo.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    dataset_dir = args.dataset_dir.resolve()
    tokenizer_path = args.tokenizer_path.resolve()
    checkpoint_dir = args.checkpoint_dir.resolve()

    print("=" * 72)
    print("BRAINSTINE MODEL LAB — GENUINE LM TRAINING & REPAIR WORKFLOW")
    print("=" * 72)
    print(f"Dataset dir     : {dataset_dir}")
    print(f"Tokenizer path  : {tokenizer_path}")
    print(f"Checkpoint dir  : {checkpoint_dir}")
    print(f"Git commit      : {_get_git_commit() or 'unavailable (no .git)'}")

    # Phase 1: Pure-Python corpus, tokenizer round-trip, SHA-256, and 3-way leakage verification.
    is_default_v2 = dataset_dir == (REPO_ROOT / EXPECTED_CORPUS_DIR).resolve()
    strict_counts = is_default_v2 and (not args.allow_non_default_counts)
    corpus_info = _verify_corpus_and_tokenizer_pure_python(
        dataset_dir=dataset_dir,
        tokenizer_path=tokenizer_path,
        strict_expected_counts=strict_counts,
    )
    print(
        f"[PREFLIGHT OK] vocab={corpus_info['tokenizer_vocab_size']} "
        f"train={corpus_info['unique_train_tokens']:,} "
        f"val={corpus_info['held_out_val_tokens']:,} "
        f"test={corpus_info['held_out_test_tokens']:,} "
        f"leakage={corpus_info['three_way_doc_leakage'].get('leakage_detected')}"
    )

    if args.dry_run:
        report = {
            "generated_at_utc": _utc_now(),
            "run_mode": "DRY_RUN_PREFLIGHT_ONLY_NO_TRAINING",
            "evidence_grade": "preflight_only",
            "git_commit": _get_git_commit(),
            "python_version": platform.python_version(),
            "corpus_verification": corpus_info,
        }
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        out_path = _write_json_atomic(checkpoint_dir / "first_lm_preflight.json", report)
        print(f"[DRY-RUN OK] Wrote {out_path}")
        return 0

    # Phase 2: Import PyTorch & Brainstine training stack.
    import torch
    from brainstine.checkpoint import (
        build_tokenizer_metadata,
        find_latest_checkpoint,
        load_checkpoint,
        load_model_from_checkpoint,
        save_checkpoint,
        verify_checkpoint_dir_safe_to_write,
        verify_checkpoint_integrity,
    )
    from brainstine.config import TrainingConfig
    from brainstine.dataset import ShardedTokenDataset
    from brainstine.engine import (
        EpochBatchCursor,
        TrainingInstabilityError,
        _validate_vocab_and_specials,
        analyze_training_health,
        check_split_leakage,
    )
    from brainstine.model import BrainstineLM, validate_architecture_consistency
    from brainstine.tokenizer import BrainstineTokenizer, assert_tokenizer_compatibility
    from brainstine.training import (
        CosineWarmupScheduler,
        create_optimizer,
        evaluate_batches,
        get_device_info,
        get_memory_stats,
        resolve_amp_settings,
        select_device,
        train_accumulation_step,
    )

    verify_checkpoint_dir_safe_to_write(
        checkpoint_dir,
        allow_overwrite=bool(args.overwrite),
        resuming=bool(args.resume_from),
    )

    device = select_device("cpu" if args.cpu_smoke else "auto")
    hw = get_device_info(device)
    gpu_mem_gib = float(hw.get("gpu_total_memory_gib") or 0.0)
    profile_name = _select_profile(args.profile, args.cpu_smoke, bool(hw["cuda_available"]), gpu_mem_gib)
    profile = dict(PROFILES[profile_name])

    # Real tensor smoke op on selected device before touching training state.
    t_a = torch.randn((256, 256), device=device)
    t_b = torch.randn((256, 256), device=device)
    t_c = torch.matmul(t_a, t_b)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    if not bool(torch.isfinite(t_c).all().item()):
        raise RuntimeError(f"Device matmul smoke test returned non-finite values on {device}.")
    del t_a, t_b, t_c

    # Resolve hyperparameters from selected profile + explicit CLI overrides.
    seq_len = int(args.seq_len or profile["seq_len"])
    batch_size = int(args.batch_size or profile["batch_size"])
    grad_accum = int(args.grad_accum_steps or profile["grad_accum_steps"])
    max_steps = int(args.max_steps or profile["max_steps"])
    lr = float(args.lr if args.lr is not None else profile["learning_rate"])
    min_lr = float(args.min_lr if args.min_lr is not None else profile["min_learning_rate"])
    warmup_steps = int(args.warmup_steps if args.warmup_steps is not None else profile["warmup_steps"])
    warmup_steps = min(warmup_steps, max_steps)
    eval_interval = int(args.eval_interval if args.eval_interval is not None else profile["eval_interval"])
    ckpt_interval = int(args.checkpoint_interval if args.checkpoint_interval is not None else profile["checkpoint_interval"])
    log_interval = int(args.log_interval if args.log_interval is not None else profile["log_interval"])
    max_val_batches = args.max_val_batches if args.max_val_batches is not None else profile["max_val_batches"]
    max_test_batches = args.max_test_batches if args.max_test_batches is not None else profile["max_test_batches"]

    amp = resolve_amp_settings(device, str(profile["mixed_precision"]))
    tokenizer = BrainstineTokenizer.load(tokenizer_path)
    tokenizer_meta = build_tokenizer_metadata(tokenizer)
    tokenizer_meta["file_sha256"] = corpus_info["tokenizer_file_sha256"]

    model_config = _build_model_config(
        preset=str(profile["model_preset"]),
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_token_id,
        bos_id=tokenizer.bos_token_id,
        eos_id=tokenizer.eos_token_id,
    )
    if seq_len > model_config.context_length:
        raise ValueError(f"seq_len={seq_len} exceeds model context_length={model_config.context_length}")

    training_config = TrainingConfig(
        batch_size=batch_size,
        seq_len=seq_len,
        learning_rate=lr,
        min_learning_rate=min_lr,
        warmup_steps=warmup_steps,
        lr_schedule="cosine",
        grad_accum_steps=grad_accum,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        adam_eps=1e-8,
        max_grad_norm=1.0,
        max_steps=max_steps,
        eval_interval=eval_interval,
        checkpoint_interval=ckpt_interval,
        log_interval=log_interval,
        seed=int(args.seed),
        dataset_dir=str(dataset_dir),
        tokenizer_path=str(tokenizer_path),
        checkpoint_dir=str(checkpoint_dir),
        device=str(device),
        mixed_precision=amp.resolved_mode if amp.resolved_mode in ("fp16", "bf16") else "none",  # type: ignore[arg-type]
        isolate_documents=True,
    )

    print(
        f"[RUNTIME] profile={profile_name} mode={profile['run_mode']} device={device} "
        f"gpu={hw.get('gpu_name') or 'CPU'} vram_gib={gpu_mem_gib:.2f} "
        f"torch={hw['torch_version']} cuda={hw.get('cuda_version')} amp={amp.resolved_mode}"
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_log_path = checkpoint_dir / "train_metrics.jsonl"

    # Secondary token n-gram leakage check from engine.py (never touches test split).
    ngram_leakage = check_split_leakage(dataset_dir, ngram_size=16, fail_on_doc_overlap=True)
    dataset_meta: Dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "manifest_sha256": corpus_info["manifest_sha256"],
        "unique_train_tokens": corpus_info["unique_train_tokens"],
        "held_out_val_tokens": corpus_info["held_out_val_tokens"],
        "held_out_test_tokens": corpus_info["held_out_test_tokens"],
        "three_way_doc_leakage": corpus_info["three_way_doc_leakage"],
        "train_val_ngram_leakage": ngram_leakage,
    }
    software_versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "git_commit": _get_git_commit(),
    }

    t_run_start = time.perf_counter()
    train_history: List[Dict[str, Any]] = []
    eval_history: List[Dict[str, Any]] = []
    skipped_amp_steps = 0
    consecutive_skipped_amp = 0

    try:
        with (
            ShardedTokenDataset(
                dataset_dir, split="train", seq_len=seq_len,
                expected_vocab_size=tokenizer.vocab_size, pad_token_id=tokenizer.pad_token_id,
            ) as train_ds,
            ShardedTokenDataset(
                dataset_dir, split="val", seq_len=seq_len,
                expected_vocab_size=tokenizer.vocab_size, pad_token_id=tokenizer.pad_token_id,
            ) as val_ds,
        ):
            _validate_vocab_and_specials(model_config, tokenizer, train_ds, val_ds)
            cursor = EpochBatchCursor(
                train_ds,
                batch_size=batch_size,
                seed=args.seed,
                shuffle=True,
                include_remainder=True,
                mask_cross_document_targets=True,
            )
            val_batches = _collect_eval_batches(val_ds, batch_size=batch_size, max_batches=max_val_batches)

            model = BrainstineLM(model_config).to(device)
            validate_architecture_consistency(model_config, model=model, tokenizer=tokenizer, strict_vocab_match=True)
            n_params = int(model.num_parameters)
            print(f"[MODEL] BrainstineLM ({profile['model_preset']}) | params={n_params:,} | context={model_config.context_length}")

            optimizer = create_optimizer(
                model,
                learning_rate=lr,
                weight_decay=training_config.weight_decay,
                betas=training_config.betas,
                eps=training_config.adam_eps,
            )
            scheduler = CosineWarmupScheduler(
                optimizer=optimizer,
                max_steps=max(1, max_steps),
                warmup_steps=warmup_steps,
                min_learning_rate=min_lr,
                schedule="cosine",
            )
            scaler = torch.amp.GradScaler("cuda", enabled=True) if (amp.use_scaler and device.type == "cuda") else None

            start_step = 0
            micro_step = 0
            current_epoch = 0
            total_tokens_seen = 0
            best_val_loss = float("inf")
            best_val_record: Optional[Dict[str, Any]] = None
            best_ckpt_path: Optional[Path] = None
            baseline_val_record: Optional[Dict[str, Any]] = None
            baseline_samples: List[Dict[str, Any]] = []

            if args.resume_from is not None:
                if args.resume_from.lower() == "latest":
                    resolved = find_latest_checkpoint(checkpoint_dir)
                    if resolved is None:
                        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir} to resume.")
                else:
                    resolved = Path(args.resume_from).resolve()
                verify_checkpoint_integrity(resolved)
                ckpt_data = load_checkpoint(
                    resolved,
                    map_location=device,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    expected_tokenizer_metadata=tokenizer_meta,
                    restore_rng=True,
                )
                assert_tokenizer_compatibility(
                    tokenizer,
                    ckpt_data.get("tokenizer_metadata") or {},
                    context="resume checkpoint vs active tokenizer",
                )
                start_step = int(ckpt_data.get("step", 0))
                micro_step = int(ckpt_data.get("micro_step", start_step * grad_accum))
                current_epoch = int(ckpt_data.get("epoch", cursor.epoch_for_micro_step(micro_step)))
                extra = ckpt_data.get("extra_metadata") or {}
                total_tokens_seen = int(ckpt_data.get("total_tokens_seen", extra.get("total_non_pad_tokens_seen", 0)))
                baseline_val_record = extra.get("baseline_val_metrics")
                baseline_samples = list(extra.get("baseline_samples") or [])
                best_val_record = extra.get("best_val_metrics")
                if isinstance(best_val_record, dict) and best_val_record.get("val_loss") is not None:
                    best_val_loss = float(best_val_record["val_loss"])
                maybe_best = checkpoint_dir / "best_val.pt"
                if maybe_best.is_file():
                    best_ckpt_path = maybe_best
                print(
                    f"[RESUME] Loaded {resolved.name} | step={start_step} micro_step={micro_step} "
                    f"epoch={current_epoch} tokens_seen={total_tokens_seen:,} best_val={best_val_loss}"
                )
            else:
                # True untrained step-0 baseline BEFORE any gradient update.
                init_ev = evaluate_batches(
                    model, val_batches, ignore_index=model_config.pad_token_id,
                    isolate_documents=True, amp_dtype=amp.dtype, use_amp=amp.enabled,
                )
                baseline_val_record = {
                    "event": "eval_baseline",
                    "timestamp_utc": _utc_now(),
                    "step": 0,
                    "epoch": 0,
                    "val_loss": round(init_ev.loss, 6),
                    "val_perplexity": round(init_ev.perplexity, 6),
                    "val_accuracy": round(init_ev.accuracy, 6),
                    "val_num_non_pad_tokens": int(init_ev.num_non_pad_tokens),
                }
                eval_history.append(baseline_val_record)
                _append_jsonl(metrics_log_path, baseline_val_record)
                theoretical_uniform = math.log(model_config.vocab_size)
                print(
                    f"[BASELINE STEP 0] val_loss={init_ev.loss:.4f} ppl={init_ev.perplexity:.2f} "
                    f"(uniform ln({model_config.vocab_size})={theoretical_uniform:.4f})"
                )
                baseline_samples = _sample_prompts(
                    model, tokenizer, DEFAULT_EVAL_PROMPTS,
                    max_new_tokens=min(32, args.sample_new_tokens),
                    temperature=0.8, top_k=40, top_p=0.95, repetition_penalty=1.1, seed=args.seed,
                )

            def _save_bundle(name: str, step_num: int, ckpt_metrics: Dict[str, Any]) -> Path:
                p = save_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    step=step_num,
                    micro_step=micro_step,
                    epoch=current_epoch,
                    metrics=ckpt_metrics,
                    training_config=training_config.to_dict(),
                    tokenizer_metadata=tokenizer_meta,
                    dataset_metadata=dataset_meta,
                    name=name,
                    extra_metadata={
                        "total_non_pad_tokens_seen": total_tokens_seen,
                        "resolved_precision": amp.resolved_mode,
                        "resolved_device": str(device),
                        "profile": profile_name,
                        "run_mode": profile["run_mode"],
                        "evidence_grade": profile["evidence_grade"],
                        "software_versions": software_versions,
                        "baseline_val_metrics": baseline_val_record,
                        "baseline_samples": baseline_samples,
                        "best_val_metrics": best_val_record,
                        "skipped_amp_steps": skipped_amp_steps,
                    },
                )
                _write_sha256_sidecar(p)
                return p

            final_step = start_step
            last_ckpt_path: Optional[Path] = None
            best_in_memory_state: Optional[Dict[str, Any]] = None
            last_in_memory_state: Optional[Dict[str, Any]] = None

            for step in range(start_step + 1, max_steps + 1):
                micro_batches = []
                for _ in range(grad_accum):
                    micro_step += 1
                    micro_batches.append(cursor.get_batch(micro_step))

                current_epoch = cursor.epoch_for_micro_step(micro_step)
                step_m = train_accumulation_step(
                    model=model,
                    optimizer=optimizer,
                    micro_batches=micro_batches,
                    max_grad_norm=training_config.max_grad_norm,
                    ignore_index=model_config.pad_token_id,
                    isolate_documents=True,
                    scheduler=scheduler,
                    scaler=scaler,
                    amp_dtype=amp.dtype,
                    use_amp=amp.enabled,
                )

                if not math.isfinite(step_m.loss):
                    raise TrainingInstabilityError(f"Non-finite loss at step {step}: {step_m.loss!r}")
                if not math.isfinite(step_m.grad_norm):
                    if step_m.optimizer_stepped or scaler is None:
                        raise TrainingInstabilityError(
                            f"Non-finite grad_norm at step {step}: loss={step_m.loss!r}, grad_norm={step_m.grad_norm!r}"
                        )
                    skipped_amp_steps += 1
                    consecutive_skipped_amp += 1
                    print(f"[AMP SKIP] step={step} GradScaler backed off (consecutive={consecutive_skipped_amp})")
                    if consecutive_skipped_amp >= 10:
                        raise TrainingInstabilityError(
                            f"GradScaler skipped {consecutive_skipped_amp} consecutive steps at step {step}."
                        )
                else:
                    consecutive_skipped_amp = 0

                if step_m.optimizer_stepped:
                    total_tokens_seen += step_m.num_non_pad_tokens
                final_step = step

                rec = {
                    "event": "train_step",
                    "timestamp_utc": _utc_now(),
                    "step": int(step),
                    "epoch": int(current_epoch),
                    "loss": round(step_m.loss, 6),
                    "perplexity": round(step_m.perplexity, 6),
                    "grad_norm": round(step_m.grad_norm, 6) if math.isfinite(step_m.grad_norm) else None,
                    "learning_rate": float(step_m.learning_rate),
                    "num_non_pad_tokens": int(step_m.num_non_pad_tokens),
                    "tokens_processed": int(total_tokens_seen),
                    "tokens_per_sec": round(step_m.tokens_per_sec, 2),
                    "optimizer_stepped": bool(step_m.optimizer_stepped),
                    "precision": step_m.precision,
                    "peak_memory_mib": round(step_m.peak_memory_mib, 2) if step_m.peak_memory_mib is not None else None,
                }
                train_history.append(rec)

                is_end = step == max_steps
                if (log_interval > 0 and step % log_interval == 0) or is_end:
                    _append_jsonl(metrics_log_path, rec)
                    print(
                        f"step {step:4d}/{max_steps} | ep {current_epoch} | loss {step_m.loss:.4f} | "
                        f"ppl {step_m.perplexity:.2f} | lr {step_m.learning_rate:.2e} | "
                        f"{step_m.tokens_per_sec:,.0f} tok/s | total_tok {total_tokens_seen:,}"
                    )

                if (eval_interval > 0 and step % eval_interval == 0) or is_end:
                    ev = evaluate_batches(
                        model, val_batches, ignore_index=model_config.pad_token_id,
                        isolate_documents=True, amp_dtype=amp.dtype, use_amp=amp.enabled,
                    )
                    ev_rec = {
                        "event": "eval",
                        "timestamp_utc": _utc_now(),
                        "step": int(step),
                        "epoch": int(current_epoch),
                        "val_loss": round(ev.loss, 6),
                        "val_perplexity": round(ev.perplexity, 6),
                        "val_accuracy": round(ev.accuracy, 6),
                        "val_num_non_pad_tokens": int(ev.num_non_pad_tokens),
                        "eval_tokens_per_sec": round(ev.tokens_per_sec, 2),
                    }
                    eval_history.append(ev_rec)
                    _append_jsonl(metrics_log_path, ev_rec)
                    print(
                        f"  [VAL step {step:4d}] val_loss={ev.loss:.4f} | ppl={ev.perplexity:.2f} | "
                        f"acc={ev.accuracy * 100:.2f}% | tokens={ev.num_non_pad_tokens:,}"
                    )
                    if ev.loss < best_val_loss:
                        best_val_loss = ev.loss
                        best_val_record = ev_rec
                        best_in_memory_state = {
                            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                        }
                        best_ckpt_path = _save_bundle(
                            "best_val",
                            step,
                            {
                                "train_loss": step_m.loss,
                                "val_loss": ev.loss,
                                "val_perplexity": ev.perplexity,
                                "val_accuracy": ev.accuracy,
                            },
                        )
                        print(f"  [BEST CKPT] Saved {best_ckpt_path.name} (val_loss={ev.loss:.4f})")

                if (ckpt_interval > 0 and step % ckpt_interval == 0) or is_end:
                    last_ckpt_path = _save_bundle(
                        f"brainstine_step_{step:06d}",
                        step,
                        {
                            "train_loss": step_m.loss,
                            "val_loss": best_val_record["val_loss"] if best_val_record else None,
                        },
                    )
                    if is_end:
                        last_in_memory_state = {
                            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                        }
                        last_ckpt_path = _save_bundle(
                            "final_latest",
                            step,
                            {
                                "train_loss": step_m.loss,
                                "val_loss": best_val_record["val_loss"] if best_val_record else None,
                            },
                        )
                    print(f"  [CKPT] Saved {last_ckpt_path.name}")

            # Snapshot in-memory weights of the selected checkpoint for fresh-reload verification.
            using_best = best_ckpt_path is not None and best_ckpt_path.is_file()
            selected_ckpt = best_ckpt_path if using_best else last_ckpt_path
            if selected_ckpt is None or not selected_ckpt.is_file():
                raise RuntimeError("No checkpoint was saved during training.")

            selected_integrity = verify_checkpoint_integrity(selected_ckpt)
            selected_sha = _file_sha256(selected_ckpt)

            # Reload selected checkpoint into a brand-new BrainstineLM instance.
            reloaded_model, reloaded_ckpt = load_model_from_checkpoint(selected_ckpt, device=device)
            assert_tokenizer_compatibility(
                tokenizer,
                reloaded_ckpt.get("tokenizer_metadata") or {},
                context="reloaded checkpoint vs inference tokenizer",
            )
            expected_state = (
                best_in_memory_state
                if (using_best and best_in_memory_state is not None)
                else (last_in_memory_state if last_in_memory_state is not None else reloaded_ckpt["model_state_dict"])
            )
            reload_compared_against = (
                "in_memory_snapshot"
                if (
                    (using_best and best_in_memory_state is not None)
                    or (not using_best and last_in_memory_state is not None)
                )
                else "checkpoint_payload"
            )
            weights_exact_equal = True
            mismatched_keys: List[str] = []
            for key, tensor in reloaded_model.state_dict().items():
                saved_t = expected_state[key].to(device=tensor.device, dtype=tensor.dtype)
                if not bool(torch.equal(tensor, saved_t)):
                    weights_exact_equal = False
                    mismatched_keys.append(key)

            reloaded_val = evaluate_batches(
                reloaded_model, val_batches, ignore_index=model_config.pad_token_id,
                isolate_documents=True, amp_dtype=amp.dtype, use_amp=amp.enabled,
            )

            # Evaluate held-out TEST split strictly ONCE after training & model selection.
            with ShardedTokenDataset(
                dataset_dir, split="test", seq_len=seq_len,
                expected_vocab_size=tokenizer.vocab_size, pad_token_id=tokenizer.pad_token_id,
            ) as test_ds:
                test_batches = _collect_eval_batches(test_ds, batch_size=batch_size, max_batches=max_test_batches)
                test_ev = evaluate_batches(
                    reloaded_model, test_batches, ignore_index=model_config.pad_token_id,
                    isolate_documents=True, amp_dtype=amp.dtype, use_amp=amp.enabled,
                )
            test_record = {
                "step": int(reloaded_ckpt.get("step", final_step)),
                "test_loss": round(test_ev.loss, 6),
                "test_perplexity": round(test_ev.perplexity, 6),
                "test_accuracy": round(test_ev.accuracy, 6),
                "test_num_non_pad_tokens": int(test_ev.num_non_pad_tokens),
                "eval_tokens_per_sec": round(test_ev.tokens_per_sec, 2),
                "evaluated_once_post_selection": True,
            }
            print(
                f"[FINAL TEST (ONCE)] test_loss={test_ev.loss:.4f} | ppl={test_ev.perplexity:.2f} | "
                f"acc={test_ev.accuracy * 100:.2f}% | tokens={test_ev.num_non_pad_tokens:,}"
            )

            # Real autoregressive sample completions from the reloaded trained model.
            post_samples = _sample_prompts(
                reloaded_model, tokenizer, DEFAULT_EVAL_PROMPTS,
                max_new_tokens=int(args.sample_new_tokens),
                temperature=0.8, top_k=40, top_p=0.95, repetition_penalty=1.1, seed=args.seed,
            )

    except torch.cuda.OutOfMemoryError as exc:
        err_report = {
            "generated_at_utc": _utc_now(),
            "status": "FAILED_CUDA_OOM",
            "profile": profile_name,
            "error": str(exc),
            "suggestion": "Re-run with smaller --batch-size (e.g. half) and larger --grad-accum-steps (e.g. double) to preserve effective batch size.",
            "memory_stats": get_memory_stats(device),
        }
        _write_json_atomic(checkpoint_dir / "first_lm_oom_error.json", err_report)
        print(f"[CUDA OOM] Saved diagnostic to {checkpoint_dir / 'first_lm_oom_error.json'}")
        print(err_report["suggestion"])
        return 2
    except Exception as exc:
        err_report = {
            "generated_at_utc": _utc_now(),
            "status": "FAILED",
            "profile": profile_name,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        _write_json_atomic(checkpoint_dir / "first_lm_error.json", err_report)
        print(f"[ERROR] {exc}")
        return 1

    elapsed = max(time.perf_counter() - t_run_start, 1e-9)
    tokens_this_run = sum(r["num_non_pad_tokens"] for r in train_history if r.get("optimizer_stepped"))
    mem_stats = get_memory_stats(device)
    health = analyze_training_health(train_history, eval_history, ngram_leakage)

    base_loss = float(baseline_val_record["val_loss"]) if baseline_val_record else None
    best_loss = float(best_val_record["val_loss"]) if best_val_record else None
    val_loss_delta = round(best_loss - base_loss, 6) if (base_loss is not None and best_loss is not None) else None
    learning_verified = bool(
        base_loss is not None
        and best_loss is not None
        and best_loss < base_loss
        and weights_exact_equal
        and selected_integrity.get("valid")
        and any(r.get("optimizer_stepped") for r in train_history)
    )

    evidence: Dict[str, Any] = {
        "generated_at_utc": _utc_now(),
        "run_mode": profile["run_mode"],
        "evidence_grade": profile["evidence_grade"],
        "profile": profile_name,
        "git_commit": software_versions["git_commit"],
        "software_versions": software_versions,
        "hardware": hw,
        "corpus_verification": corpus_info,
        "model": {
            "architecture": "BrainstineLM",
            "preset": profile["model_preset"],
            "config": model_config.to_dict(),
            "num_parameters": n_params,
        },
        "training_config": training_config.to_dict(),
        "training_summary": {
            "start_step": start_step,
            "final_step": final_step,
            "final_epoch": current_epoch,
            "total_non_pad_tokens_seen": total_tokens_seen,
            "tokens_this_run": tokens_this_run,
            "elapsed_sec": round(elapsed, 4),
            "mean_tokens_per_sec": round(tokens_this_run / elapsed, 2),
            "resolved_precision": amp.resolved_mode,
            "fallback_reason": amp.fallback_reason,
            "peak_memory_mib": round(mem_stats["peak_allocated_mib"], 2) if mem_stats["peak_allocated_mib"] is not None else None,
            "skipped_amp_steps": skipped_amp_steps,
            "health": health,
        },
        "baseline_val_metrics": baseline_val_record,
        "best_val_metrics": best_val_record,
        "val_loss_delta": val_loss_delta,
        "final_test_metrics": test_record,
        "reload_verification": {
            "checkpoint_path": str(selected_ckpt),
            "checkpoint_sha256": selected_sha,
            "integrity_valid": bool(selected_integrity.get("valid")),
            "weights_exact_equal": weights_exact_equal,
            "compared_against": reload_compared_against,
            "mismatched_keys": mismatched_keys,
            "reloaded_val_loss": round(reloaded_val.loss, 6),
            "reloaded_val_perplexity": round(reloaded_val.perplexity, 6),
        },
        "baseline_samples": baseline_samples,
        "post_training_samples": post_samples,
        "learning_verified": learning_verified,
    }

    ev_json = _write_json_atomic(checkpoint_dir / "first_lm_training_evidence.json", evidence)
    ev_md_path = checkpoint_dir / "first_lm_training_evidence.md"
    ev_md_path.write_text(_render_markdown_report(evidence), encoding="utf-8")

    if args.write_repo_report:
        docs_dir = REPO_ROOT / "docs"
        _write_json_atomic(docs_dir / "FIRST_LM_TRAINING_EVIDENCE.json", evidence)
        (docs_dir / "FIRST_LM_TRAINING_EVIDENCE.md").write_text(_render_markdown_report(evidence), encoding="utf-8")

    print("=" * 72)
    print(f"DONE | mode={profile['run_mode']} | learning_verified={learning_verified}")
    print(f"Baseline val_loss : {base_loss}")
    print(f"Best val_loss     : {best_loss} (delta={val_loss_delta})")
    print(f"Final test_loss   : {test_record['test_loss']} | ppl={test_record['test_perplexity']}")
    print(f"Reload exact eq   : {weights_exact_equal}")
    print(f"Evidence JSON     : {ev_json}")
    print(f"Evidence MD       : {ev_md_path}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
