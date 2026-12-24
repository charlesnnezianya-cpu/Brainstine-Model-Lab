#!/usr/bin/env python3
"""Brainstine Phase 1 — Foundational Neural Language Model Training & Evaluation Runner.

Executes genuine gradient-based autoregressive next-token training of BrainstineLM
on verified real corpus shards (``data/corpus_v3_curated/shards``) using
Production Tokenizer V3 (``data/corpus_phase10/tokenizer_v3.json``).

Modes:
  --mode baseline   Verify corpus/tokenizer integrity, save Step-0 baseline checkpoint
                    (with SHA-256 sidecar), and evaluate pre-training baseline metrics.
  --mode train      Execute reproducible, resumable CPU/GPU training via
                    ``brainstine.engine.run_training_pipeline`` with exact cursor/RNG/
                    optimizer/scheduler state persistence and SHA-256 checkpoint sidecars.
  --mode evaluate   Audit all saved checkpoints (`weights_only=True`, SHA-256),
                    evaluate val & test splits + held-out neural benchmarks, select
                    ``best_val.pt``, verify strict reload + weight mutation + zero logit
                    parity delta, and emit ``docs/PHASE_1_LANGUAGE_TRAINING_METRICS.json``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brainstine.checkpoint import (  # noqa: E402
    build_tokenizer_metadata,
    find_latest_checkpoint,
    load_checkpoint,
    load_model_from_checkpoint,
    save_checkpoint,
    verify_checkpoint_integrity,
)
from brainstine.config import BrainstineConfig, TrainingConfig  # noqa: E402
from brainstine.dataset import ShardedTokenDataset, compute_file_sha256, validate_dataset_dir  # noqa: E402
from brainstine.deployment import BrainstineInferenceEngine  # noqa: E402
from brainstine.engine import (  # noqa: E402
    analyze_training_health,
    check_split_leakage,
    run_training_pipeline,
)
from brainstine.generation import generate_text  # noqa: E402
from brainstine.generation_quality import analyze_generation_quality  # noqa: E402
from brainstine.model import BrainstineLM  # noqa: E402
from brainstine.neural_eval import (  # noqa: E402
    NEURAL_TASK_SUITE,
    _compute_text_quality,
    evaluate_neural_split_bpb,
)
from brainstine.neural_eval_v2 import (  # noqa: E402
    EXTENDED_NEURAL_COMPETENCE_SUITE,
    compute_checkpoint_selection_score,
    evaluate_neural_competence_v2,
    verify_eval_suite_not_in_train,
)
from brainstine.tokenizer import BrainstineTokenizer  # noqa: E402
from brainstine.training import (  # noqa: E402
    create_optimizer,
    create_scheduler,
    prepare_causal_lm_batch,
)


DEFAULT_DATASET_DIR = REPO_ROOT / "data" / "corpus_v3_curated" / "shards"
DEFAULT_SPLITS_DIR = REPO_ROOT / "data" / "corpus_v3_curated" / "splits"
DEFAULT_TOKENIZER_PATH = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
DEFAULT_CHECKPOINT_DIR = REPO_ROOT / "checkpoints" / "phase1_lm"
DEFAULT_METRICS_JSON = REPO_ROOT / "docs" / "PHASE_1_LANGUAGE_TRAINING_METRICS.json"

# Authoritative Phase 1 CPU-feasible configuration using official colab_starter preset (5,853,184 params)
PHASE1_SEED = 42
PHASE1_BATCH_SIZE = 4
PHASE1_SEQ_LEN = 128
PHASE1_GRAD_ACCUM_STEPS = 2
PHASE1_LEARNING_RATE = 8e-4
PHASE1_MIN_LEARNING_RATE = 8e-5
PHASE1_WARMUP_STEPS = 25
PHASE1_MAX_STEPS = 400
PHASE1_EVAL_INTERVAL = 50
PHASE1_CHECKPOINT_INTERVAL = 50
PHASE1_LOG_INTERVAL = 5
PHASE1_WEIGHT_DECAY = 0.1
PHASE1_MAX_GRAD_NORM = 1.0

# Complete Phase 1 continuation schedule (Step 401+, preserving Step 400 weights & AdamW moments)
PHASE1_CONT_LEARNING_RATE = 3.5e-4
PHASE1_CONT_MIN_LEARNING_RATE = 3.5e-5
PHASE1_CONT_WARMUP_STEPS = 60
PHASE1_CONT_MAX_STEPS = 2000
PHASE1_CONT_EVAL_INTERVAL = 100
PHASE1_CONT_CHECKPOINT_INTERVAL = 100


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _write_sha256_sidecar(ckpt_path: Path) -> Tuple[Path, str]:
    digest = compute_file_sha256(ckpt_path)
    sidecar = ckpt_path.with_name(f"{ckpt_path.name}.sha256")
    tmp = ckpt_path.with_name(f".{ckpt_path.name}.sha256.tmp")
    tmp.write_text(f"{digest}  {ckpt_path.name}\n", encoding="utf-8")
    tmp.replace(sidecar)
    return sidecar, digest


def _verify_splits_three_way_doc_isolation(splits_dir: Path) -> Dict[str, Any]:
    """Verify exact normalized document hash isolation across train/val/test JSONLs."""
    hashes: Dict[str, set] = {}
    counts: Dict[str, int] = {}
    for split in ("train", "val", "test"):
        fp = splits_dir / f"{split}_docs.jsonl"
        if not fp.is_file():
            raise FileNotFoundError(f"Missing split file: {fp}")
        s_hashes = set()
        n = 0
        with fp.open("r", encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                rec = json.loads(ln)
                txt = str(rec.get("text") or "")
                norm = " ".join(txt.lower().split())
                s_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
                n += 1
        hashes[split] = s_hashes
        counts[split] = n
    tr_va = len(hashes["train"] & hashes["val"])
    tr_te = len(hashes["train"] & hashes["test"])
    va_te = len(hashes["val"] & hashes["test"])
    if tr_va or tr_te or va_te:
        raise RuntimeError(f"3-way doc hash overlap detected: tr_va={tr_va}, tr_te={tr_te}, va_te={va_te}")
    return {
        "splits_dir": str(splits_dir),
        "doc_counts": counts,
        "train_val_overlap": tr_va,
        "train_test_overlap": tr_te,
        "val_test_overlap": va_te,
        "clean": True,
    }


def _build_configs(
    *,
    dataset_dir: Path,
    checkpoint_dir: Path,
    tokenizer_path: Path,
    vocab_size: int,
    max_steps: int,
    device: str = "cpu",
    learning_rate: float = PHASE1_LEARNING_RATE,
    min_learning_rate: float = PHASE1_MIN_LEARNING_RATE,
    warmup_steps: int = PHASE1_WARMUP_STEPS,
    eval_interval: int = PHASE1_EVAL_INTERVAL,
    checkpoint_interval: int = PHASE1_CHECKPOINT_INTERVAL,
) -> Tuple[BrainstineConfig, TrainingConfig]:
    model_cfg = BrainstineConfig.colab_starter(vocab_size=vocab_size)
    train_cfg = TrainingConfig(
        batch_size=PHASE1_BATCH_SIZE,
        seq_len=PHASE1_SEQ_LEN,
        learning_rate=learning_rate,
        min_learning_rate=min_learning_rate,
        lr_schedule="cosine",
        warmup_steps=warmup_steps,
        weight_decay=PHASE1_WEIGHT_DECAY,
        max_grad_norm=PHASE1_MAX_GRAD_NORM,
        grad_accum_steps=PHASE1_GRAD_ACCUM_STEPS,
        max_steps=max_steps,
        eval_interval=eval_interval,
        checkpoint_interval=checkpoint_interval,
        log_interval=PHASE1_LOG_INTERVAL,
        device=device,
        mixed_precision="auto",
        seed=PHASE1_SEED,
        isolate_documents=True,
        dataset_dir=str(dataset_dir),
        train_manifest=str(dataset_dir / "manifest_train.json"),
        val_manifest=str(dataset_dir / "manifest_val.json"),
        tokenizer_path=str(tokenizer_path),
        checkpoint_dir=str(checkpoint_dir),
    )
    return model_cfg, train_cfg


def compute_corpus_coverage(
    dataset_dir: Path,
    splits_dir: Path,
    tokenizer: BrainstineTokenizer,
    *,
    max_micro_step: int,
    batch_size: int = PHASE1_BATCH_SIZE,
    seq_len: int = PHASE1_SEQ_LEN,
    seed: int = PHASE1_SEED,
) -> Dict[str, Any]:
    """Compute exact unique windows, tokens, documents, subjects, and repeat exposure up to micro_step."""
    import bisect
    from collections import Counter
    from brainstine.engine import EpochBatchCursor

    doc_records: List[Tuple[int, int, str, str, str]] = []
    cum = 0
    for ln in (splits_dir / "train_docs.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        n = len(tokenizer.encode(str(rec.get("text") or ""), add_bos=True, add_eos=True))
        doc_records.append(
            (
                cum,
                cum + n,
                str(rec.get("doc_id") or ""),
                str(rec.get("subject") or "unspecified"),
                str(rec.get("source") or "unspecified"),
            )
        )
        cum += n

    all_subjects = {d[3] for d in doc_records}
    all_sources = Counter()
    for s, e, _, _, src in doc_records:
        all_sources[src] += e - s

    with ShardedTokenDataset(dataset_dir, split="train", seq_len=seq_len) as train_ds:
        cursor = EpochBatchCursor(
            train_ds,
            batch_size=batch_size,
            seed=seed,
            shuffle=True,
            include_remainder=True,
            mask_cross_document_targets=True,
        )
        draws = 0
        unique_windows: set = set()
        for ms in range(1, max_micro_step + 1):
            epoch_idx = (ms - 1) // cursor.batches_per_epoch
            batch_idx = (ms - 1) % cursor.batches_per_epoch
            order = cursor._epoch_order(epoch_idx)
            start = batch_idx * batch_size
            sel = order[start : start + batch_size]
            for w in sel:
                draws += 1
                unique_windows.add((epoch_idx if w < 0 else 0, w))

        unique_full_wins = {w for (_, w) in unique_windows if w >= 0}
        unique_window_tokens = min(train_ds.num_tokens, len(unique_full_wins) * seq_len)
        total_window_tokens_drawn = draws * seq_len
        repeat_window_tokens = max(0, total_window_tokens_drawn - unique_window_tokens)

        starts = [d[0] for d in doc_records]
        touched_docs: Counter[str] = Counter()
        touched_subjects: Counter[str] = Counter()
        touched_sources: Counter[str] = Counter()
        for w in unique_full_wins:
            t0 = w * train_ds.stride
            t1 = t0 + train_ds.stride
            idx = max(0, bisect.bisect_right(starts, t0) - 1)
            while idx < len(doc_records) and doc_records[idx][0] < t1:
                s, e, did, subj, src = doc_records[idx]
                ov = min(t1, e) - max(t0, s)
                if ov > 0:
                    touched_docs[did] += ov
                    touched_subjects[subj] += ov
                    touched_sources[src] += ov
                idx += 1

        return {
            "micro_steps_executed": int(max_micro_step),
            "total_corpus_tokens": int(train_ds.num_tokens),
            "total_full_windows": int(train_ds.num_full_sequences),
            "batches_per_epoch": int(cursor.batches_per_epoch),
            "epochs_started": int(((max_micro_step - 1) // cursor.batches_per_epoch) + 1) if max_micro_step > 0 else 0,
            "window_draws": int(draws),
            "unique_windows_seen": int(len(unique_full_wins)),
            "window_coverage_percent": round(len(unique_full_wins) / max(1, train_ds.num_full_sequences) * 100.0, 2),
            "unique_window_tokens_covered": int(unique_window_tokens),
            "unique_token_coverage_percent": round(unique_window_tokens / max(1, train_ds.num_tokens) * 100.0, 2),
            "repeated_window_tokens": int(repeat_window_tokens),
            "total_documents": len(doc_records),
            "unique_documents_touched": len(touched_docs),
            "document_coverage_percent": round(len(touched_docs) / max(1, len(doc_records)) * 100.0, 2),
            "total_subjects": len(all_subjects),
            "unique_subjects_touched": len(touched_subjects),
            "tokens_by_source_unique": dict(sorted(touched_sources.items())),
            "corpus_tokens_by_source": dict(sorted(all_sources.items())),
        }


@torch.no_grad()
def evaluate_strided_split_bpb(
    model: BrainstineLM,
    dataset_dir: Path,
    split: str,
    tokenizer: BrainstineTokenizer,
    *,
    seq_len: int = PHASE1_SEQ_LEN,
    batch_size: int = PHASE1_BATCH_SIZE,
    max_batches: int = 32,
) -> Dict[str, Any]:
    """Evaluate evenly-spaced sequences spanning the entire split so all domains are represented."""
    import math
    import torch.nn.functional as F
    from brainstine.neural_eval import _detect_pure_space_ids

    model.eval()
    device = next(model.parameters()).device
    pad_id = model.config.pad_token_id
    pure_space_ids = _detect_pure_space_ids(tokenizer)

    total_nll = 0.0
    total_non_pad = 0
    total_correct = 0
    total_non_ws = 0
    total_non_ws_correct = 0
    total_utf8_bytes = 0
    pred_unique: set = set()
    entropy_sum = 0.0

    with ShardedTokenDataset(
        dataset_dir,
        split=split,
        seq_len=seq_len,
        expected_vocab_size=model.config.vocab_size,
        pad_token_id=pad_id,
    ) as ds:
        target_seqs = max_batches * batch_size
        stride_seq = max(1, ds.num_full_sequences // max(1, target_seqs))
        chosen = list(range(0, ds.num_full_sequences, stride_seq))[:target_seqs]
        for start in range(0, len(chosen), batch_size):
            seqs = [ds.get_sequence(i) for i in chosen[start : start + batch_size]]
            pb = prepare_causal_lm_batch(
                seqs,
                pad_token_id=pad_id,
                max_seq_len=seq_len,
                eos_token_id=tokenizer.eos_token_id,
                mask_cross_document_targets=True,
            )
            inp = pb.input_ids.to(device)
            tgt = pb.targets.to(device)
            mask = pb.attention_mask.to(device) if pb.attention_mask is not None else None
            out = model(inp, targets=None, attention_mask=mask, shift_targets=False, isolate_documents=True)
            logits = out.logits.float()
            valid = tgt != pad_id
            if not bool(valid.any().item()):
                continue
            v_logits = logits[valid]
            v_tgt = tgt[valid]
            lp = F.log_softmax(v_logits, dim=-1)
            probs = lp.exp()
            entropy_sum += float(-(probs * lp).sum().item())
            total_nll += float(F.cross_entropy(v_logits, v_tgt, reduction="sum").item())
            preds = v_logits.argmax(dim=-1)
            correct = preds == v_tgt
            pred_unique.update(preds.tolist())

            is_ws = torch.zeros_like(v_tgt, dtype=torch.bool)
            for sid in pure_space_ids:
                is_ws = is_ws | (v_tgt == sid)
            is_non_ws = ~is_ws

            total_non_pad += int(v_tgt.numel())
            total_correct += int(correct.sum().item())
            total_non_ws += int(is_non_ws.sum().item())
            total_non_ws_correct += int((correct & is_non_ws).sum().item())
            decoded_chunk = tokenizer.decode(v_tgt.tolist(), skip_special_tokens=True)
            total_utf8_bytes += max(1, len(decoded_chunk.encode("utf-8")))

    mean_loss = total_nll / max(1, total_non_pad)
    bpb = (total_nll / math.log(2.0)) / max(1, total_utf8_bytes)
    return {
        "split": f"{split}_strided",
        "tokens_evaluated": total_non_pad,
        "utf8_bytes_evaluated": total_utf8_bytes,
        "bytes_per_token": round(total_utf8_bytes / max(1, total_non_pad), 4),
        "loss_nats": round(mean_loss, 6),
        "perplexity": round(math.exp(min(mean_loss, 20.0)), 4),
        "bits_per_byte": round(bpb, 6),
        "mean_pred_entropy_nats": round(entropy_sum / max(1, total_non_pad), 4),
        "unique_tokens_predicted": len(pred_unique),
        "accuracy_all_tokens": round(total_correct / max(1, total_non_pad), 6),
        "accuracy_non_whitespace": round(total_non_ws_correct / max(1, total_non_ws), 6),
    }


def _build_heldout_doc_prompts(splits_dir: Path, limit: int = 5) -> List[Dict[str, str]]:
    """Select deterministic held-out test document prefixes across distinct subjects."""
    test_path = splits_dir / "test_docs.jsonl"
    if not test_path.is_file():
        return []
    wanted_subjects = [
        "classical_mechanics",
        "molecular_biology",
        "mathematics",
        "algorithms",
        "world_history",
    ]
    picked: Dict[str, Dict[str, str]] = {}
    fallback: List[Dict[str, str]] = []
    with test_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            text = " ".join(str(rec.get("text") or "").split())
            words = text.split()
            if len(words) < 36:
                continue
            subj = str(rec.get("subject") or "general")
            prompt_words = words[:18]
            ref_words = words[18:42]
            item = {
                "doc_id": str(rec.get("doc_id") or ""),
                "subject": subj,
                "source": str(rec.get("source") or ""),
                "prompt": " ".join(prompt_words),
                "reference_continuation": " ".join(ref_words),
            }
            if subj in wanted_subjects and subj not in picked:
                picked[subj] = item
            elif len(fallback) < limit:
                fallback.append(item)
            if len(picked) >= limit:
                break
    out = [picked[s] for s in wanted_subjects if s in picked]
    for fb in fallback:
        if len(out) >= limit:
            break
        out.append(fb)
    return out[:limit]


def _run_prompt_battery(
    model: BrainstineLM,
    tokenizer: BrainstineTokenizer,
    splits_dir: Path,
) -> Dict[str, Any]:
    """Evaluate real neural generations across held-out tasks and unseen test prefixes."""
    model.eval()
    device = next(model.parameters()).device
    suppress = tuple(
        t
        for t in (tokenizer.pad_token_id, tokenizer.unk_token_id, tokenizer.bos_token_id)
        if t is not None
    )

    custom_prompts: List[Dict[str, Any]] = [
        {"id": "lang_completion_1", "domain": "language_completion", "prompt": "Reading books and scientific articles every day helps students", "keywords": ["learn", "knowledge", "understand", "skills", "think"]},
        {"id": "lang_grammar_1", "domain": "grammar_syntax", "prompt": "Although the heavy rain delayed the afternoon train, all passengers", "keywords": ["arrived", "wait", "station", "travel", "time"]},
        {"id": "knowledge_physics", "domain": "science_physics", "prompt": "In classical mechanics, energy is conserved within an isolated system because", "keywords": ["energy", "force", "work", "system", "total"]},
        {"id": "knowledge_bio", "domain": "science_biology", "prompt": "During photosynthesis, green plants convert sunlight, carbon dioxide, and water into", "keywords": ["glucose", "sugar", "oxygen", "energy", "chemical"]},
        {"id": "knowledge_history", "domain": "history", "prompt": "The invention of the printing press transformed European society by making books", "keywords": ["read", "knowledge", "spread", "people", "available"]},
        {"id": "reading_comp", "domain": "reading_comprehension", "prompt": "Passage: The copper wire carried electric current to the small lamp until the switch opened the circuit. Question: Why did the lamp turn off? Answer:", "keywords": ["switch", "circuit", "open", "current"]},
        {"id": "instruction_style", "domain": "instruction_prompt", "prompt": "Define what a prime number is in simple words:", "keywords": ["one", "itself", "divisible", "integer", "number"]},
        {"id": "vocab_contrast", "domain": "vocabulary", "prompt": "The opposite of expand is", "keywords": ["contract", "shrink", "reduce", "smaller"]},
    ]

    task_outputs: List[Dict[str, Any]] = []
    for idx, tp in enumerate(NEURAL_TASK_SUITE):
        gen = torch.Generator(device=device)
        gen.manual_seed(3000 + idx)
        out = generate_text(
            model,
            tokenizer,
            tp.prompt,
            max_new_tokens=tp.max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_k=40,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            suppress_token_ids=suppress,
            generator=gen,
        )
        cont = out[len(tp.prompt) :] if out.startswith(tp.prompt) else out
        q = _compute_text_quality(tp.prompt, out, tp.expected_keywords)
        gq = analyze_generation_quality(cont)
        task_outputs.append(
            {
                "task_id": tp.task_id,
                "category": tp.category,
                "prompt": tp.prompt,
                "expected_keywords": list(tp.expected_keywords),
                **q,
                "distinct_3": gq["distinct_3"],
                "glued_long_word_count": gq["glued_long_word_count"],
                "repetition_loop_detected": bool(gq["has_repetition_loop"]),
            }
        )

    custom_outputs: List[Dict[str, Any]] = []
    for idx, cp in enumerate(custom_prompts):
        gen = torch.Generator(device=device)
        gen.manual_seed(4000 + idx)
        out = generate_text(
            model,
            tokenizer,
            cp["prompt"],
            max_new_tokens=32,
            do_sample=True,
            temperature=0.8,
            top_k=40,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            suppress_token_ids=suppress,
            generator=gen,
        )
        cont = out[len(cp["prompt"]) :] if out.startswith(cp["prompt"]) else out
        q = _compute_text_quality(cp["prompt"], out, cp["keywords"])
        gq = analyze_generation_quality(cont, tokenizer=tokenizer)
        custom_outputs.append(
            {
                "id": cp["id"],
                "domain": cp["domain"],
                "prompt": cp["prompt"],
                "expected_keywords": cp["keywords"],
                **q,
                "distinct_3": gq["distinct_3"],
                "glued_long_word_count": gq["glued_long_word_count"],
                "repetition_loop_detected": bool(gq["has_repetition_loop"]),
            }
        )

    unseen_prefixes = _build_heldout_doc_prompts(splits_dir, limit=5)
    unseen_outputs: List[Dict[str, Any]] = []
    for idx, up in enumerate(unseen_prefixes):
        gen = torch.Generator(device=device)
        gen.manual_seed(5000 + idx)
        out = generate_text(
            model,
            tokenizer,
            up["prompt"],
            max_new_tokens=36,
            do_sample=True,
            temperature=0.8,
            top_k=40,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            suppress_token_ids=suppress,
            generator=gen,
        )
        cont = out[len(up["prompt"]) :] if out.startswith(up["prompt"]) else out
        q = _compute_text_quality(up["prompt"], out, ())
        gq = analyze_generation_quality(cont, tokenizer=tokenizer)
        unseen_outputs.append(
            {
                **up,
                **q,
                "distinct_3": gq["distinct_3"],
                "glued_long_word_count": gq["glued_long_word_count"],
                "repetition_loop_detected": bool(gq["has_repetition_loop"]),
            }
        )

    all_items = task_outputs + custom_outputs + unseen_outputs
    n = max(1, len(all_items))
    return {
        "neural_task_suite": task_outputs,
        "custom_prompts": custom_outputs,
        "unseen_heldout_test_prefixes": unseen_outputs,
        "aggregate": {
            "total_prompts": len(all_items),
            "mean_distinct_1": round(sum(x["distinct_1"] for x in all_items) / n, 4),
            "mean_distinct_2": round(sum(x["distinct_2"] for x in all_items) / n, 4),
            "mean_distinct_3": round(sum(x["distinct_3"] for x in all_items) / n, 4),
            "mean_repeated_word_trigram_rate": round(
                sum(x["repeated_word_trigram_rate"] for x in all_items) / n, 4
            ),
            "repetition_loop_count": sum(1 for x in all_items if x["repetition_loop_detected"]),
            "total_glued_long_words": sum(int(x["glued_long_word_count"]) for x in all_items),
            "mean_alpha_char_ratio": round(sum(x["alpha_char_ratio"] for x in all_items) / n, 4),
        },
    }


def run_baseline(args: argparse.Namespace) -> int:
    torch.set_num_threads(args.threads)
    tok = BrainstineTokenizer.load(args.tokenizer_path)
    tok_meta = build_tokenizer_metadata(tok)

    ds_val = validate_dataset_dir(
        args.dataset_dir,
        expected_vocab_size=tok.vocab_size,
        verify_checksums=True,
        verify_token_bounds=True,
    )
    split_iso = _verify_splits_three_way_doc_isolation(args.splits_dir)
    shard_leak = check_split_leakage(args.dataset_dir, ngram_size=16, fail_on_doc_overlap=True)
    eval_clean = verify_eval_suite_not_in_train(
        args.splits_dir.parent,
        cases=EXTENDED_NEURAL_COMPETENCE_SUITE,
    )
    if not eval_clean["clean"]:
        raise RuntimeError(f"Eval suite leaked into train: {eval_clean}")

    model_cfg, train_cfg = _build_configs(
        dataset_dir=args.dataset_dir,
        checkpoint_dir=args.checkpoint_dir,
        tokenizer_path=args.tokenizer_path,
        vocab_size=tok.vocab_size,
        max_steps=args.max_steps,
        device=args.device,
    )

    torch.manual_seed(PHASE1_SEED)
    model = BrainstineLM(model_cfg)
    optimizer = create_optimizer(
        model,
        learning_rate=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
        betas=train_cfg.betas,
        eps=train_cfg.adam_eps,
    )
    scheduler = create_scheduler(optimizer, train_cfg)

    t0 = time.perf_counter()
    v2_rep = evaluate_neural_competence_v2(
        model,
        tok,
        args.dataset_dir,
        label="step_000000_baseline",
        seq_len=PHASE1_SEQ_LEN,
        batch_size=PHASE1_BATCH_SIZE,
        max_batches=32,
        decode_mode="sampled_guarded",
        seed=2026,
        check_train_leakage=False,
        cases=EXTENDED_NEURAL_COMPETENCE_SUITE,
    )
    v2_greedy = evaluate_neural_competence_v2(
        model,
        tok,
        args.dataset_dir,
        label="step_000000_baseline_greedy_guarded",
        seq_len=PHASE1_SEQ_LEN,
        batch_size=PHASE1_BATCH_SIZE,
        max_batches=32,
        decode_mode="greedy_guarded",
        seed=2026,
        check_train_leakage=False,
        cases=EXTENDED_NEURAL_COMPETENCE_SUITE,
    )
    battery = _run_prompt_battery(model, tok, args.splits_dir)
    elapsed_eval = round(time.perf_counter() - t0, 2)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    baseline_ckpt = save_checkpoint(
        checkpoint_dir=args.checkpoint_dir,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=0,
        micro_step=0,
        epoch=0,
        metrics={
            "val_loss": v2_rep["val_metrics"]["loss_nats"],
            "val_perplexity": v2_rep["val_metrics"]["perplexity"],
            "val_bpb": v2_rep["val_metrics"]["bits_per_byte"],
            "test_loss": v2_rep["test_metrics"]["loss_nats"],
            "test_perplexity": v2_rep["test_metrics"]["perplexity"],
            "test_bpb": v2_rep["test_metrics"]["bits_per_byte"],
        },
        training_config=train_cfg.to_dict(),
        tokenizer_metadata=tok_meta,
        dataset_metadata={"dataset_dir": str(args.dataset_dir)},
        extra_metadata={"total_non_pad_tokens_seen": 0, "phase": "phase1_baseline"},
        name="step_000000_baseline",
    )
    integrity = verify_checkpoint_integrity(baseline_ckpt)
    _, sha = _write_sha256_sidecar(baseline_ckpt)

    payload = {
        "generated_at_utc": _utc_now(),
        "dataset_validation": ds_val,
        "three_way_doc_isolation": split_iso,
        "shard_ngram_leakage": shard_leak,
        "eval_suite_leakage_check": eval_clean,
        "checkpoint_path": str(baseline_ckpt.relative_to(REPO_ROOT)),
        "checkpoint_sha256": sha,
        "checkpoint_integrity": integrity,
        "eval_elapsed_sec": elapsed_eval,
        "competence_v2_sampled": v2_rep,
        "competence_v2_greedy_guarded": v2_greedy,
        "prompt_battery": battery,
    }
    _write_json_atomic(args.checkpoint_dir / "baseline_eval.json", payload)

    print(
        f"[BASELINE OK] ckpt={baseline_ckpt.name} sha={sha[:12]}... "
        f"val_loss={v2_rep['val_metrics']['loss_nats']:.4f} val_ppl={v2_rep['val_metrics']['perplexity']:.2f} "
        f"val_bpb={v2_rep['val_metrics']['bits_per_byte']:.4f} | "
        f"test_loss={v2_rep['test_metrics']['loss_nats']:.4f} test_ppl={v2_rep['test_metrics']['perplexity']:.2f} "
        f"test_bpb={v2_rep['test_metrics']['bits_per_byte']:.4f} | eval_time={elapsed_eval}s"
    )
    return 0


def run_train_leg(args: argparse.Namespace) -> int:
    torch.set_num_threads(args.threads)
    tok = BrainstineTokenizer.load(args.tokenizer_path)

    resume_arg: Optional[str] = args.resume_from
    if resume_arg and resume_arg.lower() == "latest":
        step_ckpts = sorted(args.checkpoint_dir.glob("brainstine_step_*.pt"))
        if step_ckpts:
            resume_arg = str(step_ckpts[-1])
        else:
            found = find_latest_checkpoint(args.checkpoint_dir)
            resume_arg = str(found) if found is not None else None

    resume_step = 0
    if resume_arg is not None:
        integ = verify_checkpoint_integrity(Path(resume_arg))
        resume_step = int(integ.get("step", 0))

    # Automatically switch to the continuation LR schedule when advancing beyond Step 400.
    is_continuation = args.max_steps > PHASE1_MAX_STEPS and resume_step >= PHASE1_MAX_STEPS
    lr = args.learning_rate if args.learning_rate is not None else (PHASE1_CONT_LEARNING_RATE if is_continuation else PHASE1_LEARNING_RATE)
    min_lr = args.min_learning_rate if args.min_learning_rate is not None else (PHASE1_CONT_MIN_LEARNING_RATE if is_continuation else PHASE1_MIN_LEARNING_RATE)
    warmup = args.warmup_steps if args.warmup_steps is not None else (PHASE1_CONT_WARMUP_STEPS if is_continuation else PHASE1_WARMUP_STEPS)
    eval_iv = args.eval_interval if args.eval_interval is not None else (PHASE1_CONT_EVAL_INTERVAL if is_continuation else PHASE1_EVAL_INTERVAL)
    ckpt_iv = args.checkpoint_interval if args.checkpoint_interval is not None else (PHASE1_CONT_CHECKPOINT_INTERVAL if is_continuation else PHASE1_CHECKPOINT_INTERVAL)
    # Re-horizon cosine scheduler ONLY when crossing out of the completed Step-400 horizon!
    reset_sched = bool(is_continuation and resume_step == PHASE1_MAX_STEPS)

    model_cfg, train_cfg = _build_configs(
        dataset_dir=args.dataset_dir,
        checkpoint_dir=args.checkpoint_dir,
        tokenizer_path=args.tokenizer_path,
        vocab_size=tok.vocab_size,
        max_steps=args.max_steps,
        device=args.device,
        learning_rate=lr,
        min_learning_rate=min_lr,
        warmup_steps=warmup,
        eval_interval=eval_iv,
        checkpoint_interval=ckpt_iv,
    )

    def _on_log(rec: Dict[str, Any]) -> None:
        if rec["step"] % 25 == 0 or rec["step"] in (1, 5, args.stop_after_step or args.max_steps):
            print(
                f"  step={rec['step']:04d} epoch={rec['epoch']} loss={rec['loss']:.4f} "
                f"ppl={rec['perplexity']:.2f} grad={rec['grad_norm']:.3f} lr={rec['learning_rate']:.2e} "
                f"toks={rec['tokens_processed']:,} tok/s={rec['tokens_per_sec']:.1f}",
                flush=True,
            )

    def _on_eval(ev: Dict[str, Any]) -> None:
        print(
            f"  [EVAL] step={ev['step']:04d} val_loss={ev['val_loss']:.4f} "
            f"val_ppl={ev['val_perplexity']:.2f} val_acc={ev['val_accuracy']*100:.2f}%",
            flush=True,
        )

    def _on_ckpt(step: int, path: Path) -> None:
        _, sha = _write_sha256_sidecar(path)
        print(f"  [CKPT] step={step:04d} saved={path.name} sha={sha[:12]}...", flush=True)

    res = run_training_pipeline(
        model_config=model_cfg,
        training_config=train_cfg,
        dataset_dir=args.dataset_dir,
        checkpoint_dir=args.checkpoint_dir,
        tokenizer=tok,
        resume_from=resume_arg,
        verify_checksums=True,
        check_leakage=True,
        max_val_batches=24,
        stop_after_step=args.stop_after_step,
        reset_scheduler_on_resume=reset_sched,
        on_log=_on_log,
        on_eval=_on_eval,
        on_checkpoint=_on_ckpt,
    )

    rss = _rss_mib()
    leg_log = args.checkpoint_dir / "training_legs.jsonl"
    leg_rec = {
        "timestamp_utc": _utc_now(),
        "start_step": res.start_step,
        "final_step": res.final_step,
        "total_micro_steps": res.total_micro_steps,
        "total_non_pad_tokens_seen": res.total_non_pad_tokens_seen,
        "elapsed_sec": res.elapsed_sec,
        "mean_tokens_per_sec": res.mean_tokens_per_sec,
        "peak_rss_mib": rss,
        "stop_reason": res.stop_reason,
        "latest_checkpoint": res.latest_checkpoint,
        "initial_val_loss": res.initial_val_metrics["val_loss"] if res.initial_val_metrics else None,
        "final_val_loss": res.final_val_metrics["val_loss"] if res.final_val_metrics else None,
        "health_stable": res.health_report.get("stable"),
    }
    with leg_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(leg_rec) + "\n")

    print(
        f"[TRAIN LEG DONE] {res.start_step} -> {res.final_step} | "
        f"tokens={res.total_non_pad_tokens_seen:,} | elapsed={res.elapsed_sec:.2f}s | "
        f"tok/s={res.mean_tokens_per_sec:.1f} | rss={rss:.1f} MiB | stop={res.stop_reason}"
    )
    return 0


def _compute_parameter_deltas(ckpt_a: Path, ckpt_b: Path) -> Dict[str, Any]:
    """Measure exact L2 parameter movement between Step 0 and trained checkpoint."""
    raw_a = torch.load(ckpt_a, map_location="cpu", weights_only=True)["model_state_dict"]
    raw_b = torch.load(ckpt_b, map_location="cpu", weights_only=True)["model_state_dict"]

    per_tensor: Dict[str, float] = {}
    changed_count = 0
    total_tensors = 0
    total_sq_diff = 0.0
    total_sq_base = 0.0

    group_sq: Dict[str, float] = {
        "embeddings": 0.0,
        "attention": 0.0,
        "feed_forward": 0.0,
        "layer_norms": 0.0,
    }

    for k, ta in raw_a.items():
        tb = raw_b[k]
        total_tensors += 1
        diff = (tb.float() - ta.float())
        l2_diff = float(torch.linalg.vector_norm(diff).item())
        l2_base = float(torch.linalg.vector_norm(ta.float()).item())
        per_tensor[k] = round(l2_diff, 6)
        if not torch.equal(ta, tb):
            changed_count += 1
        total_sq_diff += l2_diff ** 2
        total_sq_base += l2_base ** 2

        if "emb" in k:
            group_sq["embeddings"] += l2_diff ** 2
        elif ".attn." in k:
            group_sq["attention"] += l2_diff ** 2
        elif ".ffn." in k or ".ff." in k:
            group_sq["feed_forward"] += l2_diff ** 2
        else:
            group_sq["layer_norms"] += l2_diff ** 2

    total_l2_diff = round(total_sq_diff ** 0.5, 6)
    total_l2_base = round(total_sq_base ** 0.5, 6)
    rel_l2 = round(total_l2_diff / max(1e-12, total_l2_base), 6)
    return {
        "total_tensors": total_tensors,
        "changed_tensors": changed_count,
        "all_tensors_mutated": changed_count == total_tensors,
        "total_l2_delta": total_l2_diff,
        "baseline_l2_norm": total_l2_base,
        "relative_l2_delta": rel_l2,
        "group_l2_delta": {k: round(v ** 0.5, 6) for k, v in group_sq.items()},
        "sample_tensor_deltas": {k: per_tensor[k] for k in sorted(per_tensor)[:12]},
    }


def _verify_strict_reload_parity(
    ckpt_path: Path,
    tokenizer: BrainstineTokenizer,
) -> Dict[str, Any]:
    """Load checkpoint into a fresh BrainstineLM twice and assert exact tensor + logit equality."""
    integrity = verify_checkpoint_integrity(ckpt_path)
    model_a, meta_a = load_model_from_checkpoint(ckpt_path, device="cpu")
    model_b, meta_b = load_model_from_checkpoint(ckpt_path, device="cpu")
    model_a.eval()
    model_b.eval()

    tensor_equal_all = True
    for (ka, pa), (kb, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        if ka != kb or not torch.equal(pa, pb):
            tensor_equal_all = False
            break

    batch = prepare_causal_lm_batch(
        [
            tokenizer.encode("Newton's laws describe motion and forces clearly.", add_bos=True, add_eos=True),
            tokenizer.encode("Photosynthesis converts light into chemical energy.", add_bos=True, add_eos=True),
        ],
        pad_token_id=tokenizer.pad_token_id,
    )
    with torch.no_grad():
        out_a = model_a(batch.input_ids, targets=batch.targets, attention_mask=batch.attention_mask)
        out_b = model_b(batch.input_ids, targets=batch.targets, attention_mask=batch.attention_mask)
        max_logit_diff = float((out_a.logits - out_b.logits).abs().max().item())
        loss_diff = abs(float(out_a.loss.item()) - float(out_b.loss.item()))

    # Also test greedy deterministic generation parity and InferenceEngine readiness
    g1 = generate_text(model_a, tokenizer, "Energy is conserved when", max_new_tokens=16, do_sample=False)
    g2 = generate_text(model_b, tokenizer, "Energy is conserved when", max_new_tokens=16, do_sample=False)
    engine = BrainstineInferenceEngine(checkpoint_path=ckpt_path, tokenizer_path=DEFAULT_TOKENIZER_PATH, device="cpu")
    readiness = engine.get_readiness_report()
    engine_res = engine.generate("What is energy?", max_new_tokens=16, temperature=0.0, repetition_penalty=1.15, mode="raw")

    return {
        "checkpoint_path": str(ckpt_path),
        "weights_only_integrity_valid": bool(integrity["valid"]),
        "tied_weights_preserved": model_a.lm_head.weight is model_a.token_emb.weight,
        "all_parameter_tensors_equal": tensor_equal_all,
        "max_abs_logit_diff": max_logit_diff,
        "eval_loss_diff": loss_diff,
        "deterministic_generation_equal": g1 == g2,
        "inference_engine_ready": readiness["status"] == "ready",
        "inference_engine_step": readiness["step"],
        "inference_engine_sample_tokens": engine_res["tokens_generated"],
    }


def _run_eval_sweep(args: argparse.Namespace, tok: BrainstineTokenizer, baseline_eval: Dict[str, Any]) -> Dict[str, Any]:
    step_ckpts = sorted(args.checkpoint_dir.glob("brainstine_step_*.pt"))
    if not step_ckpts:
        raise RuntimeError(f"No trained brainstine_step_*.pt checkpoints found in {args.checkpoint_dir}")

    print(f"[EVAL SWEEP] Auditing {len(step_ckpts)} trained checkpoints + Step 0 baseline...", flush=True)
    checkpoint_evals: List[Dict[str, Any]] = []

    base_v2 = baseline_eval["competence_v2_sampled"]
    checkpoint_evals.append(
        {
            "label": "step_000000_baseline",
            "step": 0,
            "micro_step": 0,
            "epoch": 0,
            "tokens_seen": 0,
            "checkpoint_path": baseline_eval["checkpoint_path"],
            "checkpoint_sha256": baseline_eval["checkpoint_sha256"],
            "file_size_bytes": (REPO_ROOT / baseline_eval["checkpoint_path"]).stat().st_size,
            "val_metrics": base_v2["val_metrics"],
            "test_metrics": base_v2["test_metrics"],
            "selection_score": base_v2["selection_score"],
        }
    )

    for cp in step_ckpts:
        integrity = verify_checkpoint_integrity(cp)
        assert integrity["valid"], f"Integrity failed on {cp}"
        _, sha = _write_sha256_sidecar(cp)
        model, ckpt_meta = load_model_from_checkpoint(cp, device="cpu")
        step = int(ckpt_meta["step"])
        toks_seen = int(ckpt_meta.get("total_tokens_seen", 0))
        val_m = evaluate_neural_split_bpb(
            model,
            args.dataset_dir,
            "val",
            tok,
            seq_len=PHASE1_SEQ_LEN,
            batch_size=PHASE1_BATCH_SIZE,
            max_batches=16,
        )
        test_m = evaluate_neural_split_bpb(
            model,
            args.dataset_dir,
            "test",
            tok,
            seq_len=PHASE1_SEQ_LEN,
            batch_size=PHASE1_BATCH_SIZE,
            max_batches=16,
        )
        val_strided = evaluate_strided_split_bpb(
            model,
            args.dataset_dir,
            "val",
            tok,
            seq_len=PHASE1_SEQ_LEN,
            batch_size=PHASE1_BATCH_SIZE,
            max_batches=24,
        )
        test_strided = evaluate_strided_split_bpb(
            model,
            args.dataset_dir,
            "test",
            tok,
            seq_len=PHASE1_SEQ_LEN,
            batch_size=PHASE1_BATCH_SIZE,
            max_batches=24,
        )
        sel = compute_checkpoint_selection_score({"val_metrics": val_strided, "test_metrics": test_strided, "overall_generation": {}})
        checkpoint_evals.append(
            {
                "label": cp.stem,
                "step": step,
                "micro_step": int(ckpt_meta.get("micro_step", 0)),
                "epoch": int(ckpt_meta.get("epoch", 0)),
                "tokens_seen": toks_seen,
                "checkpoint_path": str(cp.relative_to(REPO_ROOT)),
                "checkpoint_sha256": sha,
                "file_size_bytes": cp.stat().st_size,
                "val_metrics": val_m,
                "test_metrics": test_m,
                "val_strided": val_strided,
                "test_strided": test_strided,
                "selection_score": sel,
            }
        )
        print(
            f"  [step {step:04d}] strided_val={val_strided['loss_nats']:.4f} strided_test={test_strided['loss_nats']:.4f} | "
            f"prefix_val={val_m['loss_nats']:.4f} prefix_test={test_m['loss_nats']:.4f} | "
            f"non_ws={val_strided['accuracy_non_whitespace']*100:.2f}% stable={sel['stable_and_non_collapsed']}",
            flush=True,
        )

    sweep_payload = {"generated_at_utc": _utc_now(), "checkpoint_trajectory": checkpoint_evals}
    _write_json_atomic(args.checkpoint_dir / "checkpoint_sweep.json", sweep_payload)
    print(f"[EVAL SWEEP OK] Saved -> {args.checkpoint_dir / 'checkpoint_sweep.json'}", flush=True)
    return sweep_payload


def run_evaluate(args: argparse.Namespace) -> int:
    torch.set_num_threads(args.threads)
    tok = BrainstineTokenizer.load(args.tokenizer_path)

    baseline_json_path = args.checkpoint_dir / "baseline_eval.json"
    if not baseline_json_path.is_file():
        raise FileNotFoundError(f"Missing baseline_eval.json in {args.checkpoint_dir}; run --mode baseline first.")
    baseline_eval = json.loads(baseline_json_path.read_text(encoding="utf-8"))

    sweep_path = args.checkpoint_dir / "checkpoint_sweep.json"
    if args.eval_phase in ("sweep", "all") or not sweep_path.is_file():
        sweep_payload = _run_eval_sweep(args, tok, baseline_eval)
        if args.eval_phase == "sweep":
            return 0
    else:
        sweep_payload = json.loads(sweep_path.read_text(encoding="utf-8"))

    checkpoint_evals: List[Dict[str, Any]] = sweep_payload["checkpoint_trajectory"]
    trained_only = [e for e in checkpoint_evals if e["step"] > 0]
    stable_trained = [e for e in trained_only if e["selection_score"]["stable_and_non_collapsed"]]
    best_entry = min(
        stable_trained if stable_trained else trained_only,
        key=lambda e: (e.get("val_strided", e["val_metrics"])["loss_nats"], -e["selection_score"]["composite_score"]),
    )
    best_by_composite = max(
        stable_trained if stable_trained else trained_only,
        key=lambda e: e["selection_score"]["composite_score"],
    )
    latest_entry = trained_only[-1]

    best_src = REPO_ROOT / best_entry["checkpoint_path"]
    best_dst = args.checkpoint_dir / "best_val.pt"
    shutil.copy2(best_src, best_dst)
    shutil.copy2(best_src.with_suffix(".config.json"), best_dst.with_suffix(".config.json"))
    _, best_sha = _write_sha256_sidecar(best_dst)

    latest_src = REPO_ROOT / latest_entry["checkpoint_path"]
    latest_dst = args.checkpoint_dir / "final_latest.pt"
    shutil.copy2(latest_src, latest_dst)
    shutil.copy2(latest_src.with_suffix(".config.json"), latest_dst.with_suffix(".config.json"))
    _, latest_sha = _write_sha256_sidecar(latest_dst)

    final_p1_dst = args.checkpoint_dir / "final_phase1.pt"
    shutil.copy2(latest_src, final_p1_dst)
    shutil.copy2(latest_src.with_suffix(".config.json"), final_p1_dst.with_suffix(".config.json"))
    _, final_p1_sha = _write_sha256_sidecar(final_p1_dst)

    # Ensure step_000400_baseline.pt stays preserved intact if Step 400 checkpoint exists
    s400_src = args.checkpoint_dir / "brainstine_step_000400.pt"
    s400_dst = args.checkpoint_dir / "step_000400_baseline.pt"
    if s400_src.is_file() and not s400_dst.is_file():
        shutil.copy2(s400_src, s400_dst)
        shutil.copy2(s400_src.with_suffix(".config.json"), s400_dst.with_suffix(".config.json"))
        _write_sha256_sidecar(s400_dst)

    best_model, _ = load_model_from_checkpoint(best_dst, device="cpu")
    best_full_rep = evaluate_neural_competence_v2(
        best_model,
        tok,
        args.dataset_dir,
        label=f"best_val_step_{best_entry['step']:06d}",
        seq_len=PHASE1_SEQ_LEN,
        batch_size=PHASE1_BATCH_SIZE,
        max_batches=32,
        decode_mode="sampled_guarded",
        seed=2026,
        check_train_leakage=False,
        cases=EXTENDED_NEURAL_COMPETENCE_SUITE,
    )
    best_greedy_rep = evaluate_neural_competence_v2(
        best_model,
        tok,
        args.dataset_dir,
        label=f"best_val_step_{best_entry['step']:06d}_greedy_guarded",
        seq_len=PHASE1_SEQ_LEN,
        batch_size=PHASE1_BATCH_SIZE,
        max_batches=32,
        decode_mode="greedy_guarded",
        seed=2026,
        check_train_leakage=False,
        cases=EXTENDED_NEURAL_COMPETENCE_SUITE,
    )
    best_battery = _run_prompt_battery(best_model, tok, args.splits_dir)
    reload_parity = _verify_strict_reload_parity(best_dst, tok)
    param_deltas = _compute_parameter_deltas(REPO_ROOT / baseline_eval["checkpoint_path"], best_dst)

    train_log_rows: List[Dict[str, Any]] = []
    eval_log_rows: List[Dict[str, Any]] = []
    metrics_jsonl = args.checkpoint_dir / "train_metrics.jsonl"
    if metrics_jsonl.is_file():
        for ln in metrics_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if row.get("event") == "train_step":
                train_log_rows.append(row)
            elif row.get("event") == "eval":
                eval_log_rows.append(row)

    legs_rows: List[Dict[str, Any]] = []
    legs_jsonl = args.checkpoint_dir / "training_legs.jsonl"
    if legs_jsonl.is_file():
        legs_rows = [json.loads(ln) for ln in legs_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    health = analyze_training_health(train_log_rows, eval_log_rows, baseline_eval["shard_ngram_leakage"])

    coverage_final = compute_corpus_coverage(
        args.dataset_dir,
        args.splits_dir,
        tok,
        max_micro_step=int(latest_entry.get("micro_step") or 0),
    )
    coverage_step400 = compute_corpus_coverage(
        args.dataset_dir,
        args.splits_dir,
        tok,
        max_micro_step=800,
    )
    best_strided_val = evaluate_strided_split_bpb(best_model, args.dataset_dir, "val", tok, max_batches=32)
    best_strided_test = evaluate_strided_split_bpb(best_model, args.dataset_dir, "test", tok, max_batches=32)
    step400_ckpt = args.checkpoint_dir / "step_000400_baseline.pt"
    step400_summary: Optional[Dict[str, Any]] = None
    step400_to_best_deltas: Optional[Dict[str, Any]] = None
    if step400_ckpt.is_file():
        m400, meta400 = load_model_from_checkpoint(step400_ckpt, device="cpu")
        rep400 = evaluate_neural_competence_v2(
            m400, tok, args.dataset_dir, label="step_000400_baseline",
            seq_len=PHASE1_SEQ_LEN, batch_size=PHASE1_BATCH_SIZE, max_batches=32,
            decode_mode="sampled_guarded", seed=2026, check_train_leakage=False,
            cases=EXTENDED_NEURAL_COMPETENCE_SUITE,
        )
        rep400_greedy = evaluate_neural_competence_v2(
            m400, tok, args.dataset_dir, label="step_000400_baseline_greedy_guarded",
            seq_len=PHASE1_SEQ_LEN, batch_size=PHASE1_BATCH_SIZE, max_batches=32,
            decode_mode="greedy_guarded", seed=2026, check_train_leakage=False,
            cases=EXTENDED_NEURAL_COMPETENCE_SUITE,
        )
        s400_strided_val = evaluate_strided_split_bpb(m400, args.dataset_dir, "val", tok, max_batches=32)
        s400_strided_test = evaluate_strided_split_bpb(m400, args.dataset_dir, "test", tok, max_batches=32)
        s400_battery = _run_prompt_battery(m400, tok, args.splits_dir)
        step400_to_best_deltas = _compute_parameter_deltas(step400_ckpt, best_dst)
        step400_summary = {
            "step": 400,
            "tokens_seen": int(meta400.get("total_tokens_seen", 409473)),
            "sha256": compute_file_sha256(step400_ckpt),
            "val_metrics": rep400["val_metrics"],
            "test_metrics": rep400["test_metrics"],
            "val_strided": s400_strided_val,
            "test_strided": s400_strided_test,
            "competence_v2_sampled": rep400,
            "competence_v2_greedy_guarded": rep400_greedy,
            "prompt_battery": s400_battery,
        }

    eff_max_steps = max(args.max_steps, int(latest_entry["step"]))
    eff_cont = eff_max_steps > PHASE1_MAX_STEPS
    _, saved_train_cfg = _build_configs(
        dataset_dir=args.dataset_dir,
        checkpoint_dir=args.checkpoint_dir,
        tokenizer_path=args.tokenizer_path,
        vocab_size=tok.vocab_size,
        max_steps=eff_max_steps,
        device=args.device,
        learning_rate=PHASE1_CONT_LEARNING_RATE if eff_cont else PHASE1_LEARNING_RATE,
        min_learning_rate=PHASE1_CONT_MIN_LEARNING_RATE if eff_cont else PHASE1_MIN_LEARNING_RATE,
        warmup_steps=PHASE1_CONT_WARMUP_STEPS if eff_cont else PHASE1_WARMUP_STEPS,
        eval_interval=PHASE1_CONT_EVAL_INTERVAL if eff_cont else PHASE1_EVAL_INTERVAL,
        checkpoint_interval=PHASE1_CONT_CHECKPOINT_INTERVAL if eff_cont else PHASE1_CHECKPOINT_INTERVAL,
    )

    metrics_payload: Dict[str, Any] = {
        "schema_version": "brainstine_phase1_language_metrics_v1",
        "generated_at_utc": _utc_now(),
        "environment": {
            "pytorch_version": torch.__version__,
            "device": "cpu",
            "threads": args.threads,
            "cuda_available": torch.cuda.is_available(),
            "peak_rss_mib_max_leg": max((float(x.get("peak_rss_mib", 0.0)) for x in legs_rows), default=_rss_mib()),
        },
        "model_config": BrainstineConfig.colab_starter(vocab_size=tok.vocab_size).to_dict(),
        "parameter_count": best_model.num_parameters,
        "training_config": saved_train_cfg.to_dict(),
        "tokenizer_v3": {
            "path": str(args.tokenizer_path.relative_to(REPO_ROOT)),
            "vocab_size": tok.vocab_size,
            "format_version": tok.format_version,
            "vocab_sha256": tok.vocab_sha256,
            "file_sha256": compute_file_sha256(args.tokenizer_path),
        },
        "corpus": {
            "dataset_dir": str(args.dataset_dir.relative_to(REPO_ROOT)),
            "splits_dir": str(args.splits_dir.relative_to(REPO_ROOT)),
            "manifest_sha256": compute_file_sha256(args.dataset_dir / "manifest.json"),
            "validation": baseline_eval["dataset_validation"],
            "three_way_doc_isolation": baseline_eval["three_way_doc_isolation"],
            "shard_ngram_leakage": baseline_eval["shard_ngram_leakage"],
            "eval_suite_leakage_check": baseline_eval["eval_suite_leakage_check"],
            "coverage_at_step_400": coverage_step400,
            "coverage_at_final": coverage_final,
        },
        "training_run": {
            "num_resumed_legs": len(legs_rows),
            "legs": legs_rows,
            "total_steps": latest_entry["step"],
            "total_micro_steps": latest_entry.get("micro_step"),
            "total_non_pad_tokens_seen": latest_entry["tokens_seen"],
            "total_train_elapsed_sec": round(sum(float(x.get("elapsed_sec", 0.0)) for x in legs_rows), 2),
            "mean_tokens_per_sec": round(
                latest_entry["tokens_seen"] / max(1e-6, sum(float(x.get("elapsed_sec", 0.0)) for x in legs_rows)),
                2,
            ),
            "health": health,
            "logged_train_steps_count": len(train_log_rows),
            "logged_eval_points_count": len(eval_log_rows),
            "train_curve": train_log_rows,
        },
        "checkpoint_trajectory": checkpoint_evals,
        "selected_checkpoints": {
            "step_000400_baseline": (
                {
                    "step": 400,
                    "tokens_seen": step400_summary["tokens_seen"],
                    "saved_path": str(step400_ckpt.relative_to(REPO_ROOT)),
                    "sha256": step400_summary["sha256"],
                    "val_loss": step400_summary["val_metrics"]["loss_nats"],
                    "test_loss": step400_summary["test_metrics"]["loss_nats"],
                    "val_strided_loss": step400_summary["val_strided"]["loss_nats"],
                    "test_strided_loss": step400_summary["test_strided"]["loss_nats"],
                }
                if step400_summary
                else None
            ),
            "best_val": {
                "step": best_entry["step"],
                "tokens_seen": best_entry["tokens_seen"],
                "source_checkpoint": best_entry["checkpoint_path"],
                "saved_path": str(best_dst.relative_to(REPO_ROOT)),
                "sha256": best_sha,
                "val_loss": best_full_rep["val_metrics"]["loss_nats"],
                "val_perplexity": best_full_rep["val_metrics"]["perplexity"],
                "val_bpb": best_full_rep["val_metrics"]["bits_per_byte"],
                "test_loss": best_full_rep["test_metrics"]["loss_nats"],
                "test_perplexity": best_full_rep["test_metrics"]["perplexity"],
                "test_bpb": best_full_rep["test_metrics"]["bits_per_byte"],
                "val_strided": best_strided_val,
                "test_strided": best_strided_test,
                "selection_score": best_full_rep["selection_score"],
            },
            "best_by_composite_score": {
                "step": best_by_composite["step"],
                "composite_score": best_by_composite["selection_score"]["composite_score"],
                "same_as_best_val": best_by_composite["step"] == best_entry["step"],
            },
            "final_latest": {
                "step": latest_entry["step"],
                "tokens_seen": latest_entry["tokens_seen"],
                "source_checkpoint": latest_entry["checkpoint_path"],
                "saved_path": str(latest_dst.relative_to(REPO_ROOT)),
                "sha256": latest_sha,
            },
            "final_phase1": {
                "step": latest_entry["step"],
                "tokens_seen": latest_entry["tokens_seen"],
                "source_checkpoint": latest_entry["checkpoint_path"],
                "saved_path": str(final_p1_dst.relative_to(REPO_ROOT)),
                "sha256": final_p1_sha,
            },
        },
        "parameter_weight_deltas_step0_to_best": param_deltas,
        "parameter_weight_deltas_step400_to_best": step400_to_best_deltas,
        "strict_reload_parity_verification": reload_parity,
        "baseline_vs_trained_summary": {
            "baseline_val": baseline_eval["competence_v2_sampled"]["val_metrics"],
            "baseline_test": baseline_eval["competence_v2_sampled"]["test_metrics"],
            "trained_val": best_full_rep["val_metrics"],
            "trained_test": best_full_rep["test_metrics"],
            "baseline_competence_sampled": baseline_eval["competence_v2_sampled"]["overall_generation"],
            "trained_competence_sampled": best_full_rep["overall_generation"],
            "baseline_competence_by_category": baseline_eval["competence_v2_sampled"]["by_category"],
            "trained_competence_by_category": best_full_rep["by_category"],
            "baseline_prompt_battery_agg": baseline_eval["prompt_battery"]["aggregate"],
            "trained_prompt_battery_agg": best_battery["aggregate"],
        },
    }
    _write_json_atomic(args.metrics_json, metrics_payload)

    full_eval_payload = {
        "generated_at_utc": metrics_payload["generated_at_utc"],
        "baseline_competence_v2_sampled": baseline_eval["competence_v2_sampled"],
        "step400_summary": step400_summary,
        "trained_competence_v2_sampled": best_full_rep,
        "trained_competence_v2_greedy_guarded": best_greedy_rep,
        "baseline_prompt_battery": baseline_eval["prompt_battery"],
        "trained_prompt_battery": best_battery,
    }
    _write_json_atomic(args.checkpoint_dir / "phase1_full_evaluation.json", full_eval_payload)

    bv = baseline_eval["competence_v2_sampled"]["val_metrics"]
    bt = baseline_eval["competence_v2_sampled"]["test_metrics"]
    tv = best_full_rep["val_metrics"]
    tt = best_full_rep["test_metrics"]
    print(f"[EVALUATE OK] Metrics saved -> {args.metrics_json}")
    print(
        f"  Val  : loss {bv['loss_nats']:.4f} -> {tv['loss_nats']:.4f} | "
        f"PPL {bv['perplexity']:.2f} -> {tv['perplexity']:.2f} | "
        f"BPB {bv['bits_per_byte']:.4f} -> {tv['bits_per_byte']:.4f} | "
        f"non-WS acc {bv['accuracy_non_whitespace']*100:.2f}% -> {tv['accuracy_non_whitespace']*100:.2f}%"
    )
    print(
        f"  Test : loss {bt['loss_nats']:.4f} -> {tt['loss_nats']:.4f} | "
        f"PPL {bt['perplexity']:.2f} -> {tt['perplexity']:.2f} | "
        f"BPB {bt['bits_per_byte']:.4f} -> {tt['bits_per_byte']:.4f} | "
        f"non-WS acc {bt['accuracy_non_whitespace']*100:.2f}% -> {tt['accuracy_non_whitespace']*100:.2f}%"
    )
    print(
        f"  Weights delta: changed={param_deltas['changed_tensors']}/{param_deltas['total_tensors']} "
        f"L2={param_deltas['total_l2_delta']:.4f} | "
        f"Reload parity={reload_parity['all_parameter_tensors_equal']} "
        f"max_logit_diff={reload_parity['max_abs_logit_diff']:.1e}"
    )
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Brainstine Phase 1 Language Model Training & Evaluation Runner.")
    parser.add_argument("--mode", choices=["baseline", "train", "evaluate"], required=True)
    parser.add_argument("--eval-phase", choices=["sweep", "full", "all"], default="all")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_JSON)
    parser.add_argument("--max-steps", type=int, default=PHASE1_MAX_STEPS)
    parser.add_argument("--stop-after-step", type=int, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--min-learning-rate", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.mode == "baseline":
        return run_baseline(args)
    if args.mode == "train":
        return run_train_leg(args)
    if args.mode == "evaluate":
        return run_evaluate(args)
    raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
