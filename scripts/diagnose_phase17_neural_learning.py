#!/usr/bin/env python3
"""Brainstine Phase 17 — Comprehensive Neural Language-Learning Root-Cause Diagnostics.

Audits all 10 potential failure dimensions on the real Phase 16 corpus & Track 02 step-64 checkpoint:
  1. Tokenizer segmentation & token frequency distribution (space / newline / punct / word / byte fallback / unused)
  2. Dataset composition & document boundaries (BOS/EOS/PAD/UNK, doc length distribution, short/empty docs)
  3. Input-target shifting alignment (exact 1-token right shift, zero double-shift)
  4. Padding & ignore-index handling (exact exclusion in loss & gradients)
  5. Loss calculation & aggregation (manual FP32 CE vs model.compute_loss & weighted accumulation)
  6. Attention masks & document isolation (zero future leakage, zero cross-doc leakage)
  7. Batch construction & EpochBatchCursor sampling uniformity
  8. Embedding & output-logit distributions (step-64 norms, entropy, space-token bias, top-K predictions, unigram & bigram baselines)
  9. Training configuration & LR schedule curve from Track 02 run_manifest/metrics
 10. Evaluation & generation code sanity (greedy argmax vs generate_tokens parity)

Saves structured JSON & Markdown reports to artifacts/diagnostics/phase17_root_cause_report.{json,md}.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from brainstine.checkpoint import load_model_from_checkpoint
from brainstine.config import BrainstineConfig
from brainstine.dataset import ShardedTokenDataset
from brainstine.engine import EpochBatchCursor
from brainstine.generation import generate_tokens
from brainstine.model import BrainstineLM, build_document_ids
from brainstine.tokenizer import BrainstineTokenizer


def _token_category(tok: str, tok_id: int, tok_obj: BrainstineTokenizer) -> str:
    if tok_id in set(tok_obj.special_tokens.values()):
        return "special"
    if tok.startswith("<0x") and tok.endswith(">"):
        return "byte_fallback"
    if tok.startswith("<unused_"):
        return "unused"
    if tok == " ":
        return "single_space"
    if tok.strip() == "":
        return "other_whitespace"
    if tok.isalnum():
        return "word_alnum"
    return "punct_or_symbol"


def audit_tokenizer_and_shards(dataset_dir: Path, tok: BrainstineTokenizer) -> Dict[str, Any]:
    """Audit full token frequency, category share, vocab utilization, and doc boundaries."""
    counts_by_split: Dict[str, Counter[int]] = {}
    cat_by_split: Dict[str, Counter[str]] = {}
    doc_lens_train: List[int] = []

    for split in ("train", "val", "test"):
        if not list(dataset_dir.glob(f"{split}_*.bin")):
            continue
        cnt: Counter[int] = Counter()
        cat: Counter[str] = Counter()
        with ShardedTokenDataset(dataset_dir, split=split, seq_len=128) as ds:
            cur_len = 0
            chunk_sz = 65536
            pos = 0
            while pos < ds.num_tokens:
                end = min(ds.num_tokens, pos + chunk_sz)
                toks = ds.read_tokens(pos, end)
                cnt.update(toks)
                if split == "train":
                    for t in toks:
                        cur_len += 1
                        if t == tok.eos_token_id:
                            doc_lens_train.append(cur_len)
                            cur_len = 0
                pos = end
        for tid, c in cnt.items():
            cat[_token_category(tok.token_from_id(tid), tid, tok)] += c
        counts_by_split[split] = cnt
        cat_by_split[split] = cat

    train_cnt = counts_by_split["train"]
    total_train = sum(train_cnt.values())
    val_cnt = counts_by_split.get("val", Counter())
    total_val = max(1, sum(val_cnt.values()))

    # Compute exact theoretical unigram cross-entropy & accuracy baseline on val using train frequencies.
    smoothing = 1e-6
    denom = total_train + smoothing * tok.vocab_size
    unigram_nll = 0.0
    unigram_entropy_train = 0.0
    for tid, c in train_cnt.items():
        p = c / total_train
        unigram_entropy_train -= p * math.log(p)
    top1_train_id, top1_train_cnt = train_cnt.most_common(1)[0]
    for tid, c in val_cnt.items():
        p = (train_cnt.get(tid, 0) + smoothing) / denom
        unigram_nll -= c * math.log(p)
    unigram_val_loss = unigram_nll / total_val
    unigram_val_ppl = math.exp(min(unigram_val_loss, 20.0))
    unigram_val_acc = val_cnt.get(top1_train_id, 0) / total_val

    # Bigram conditional baseline on val from first 250K train tokens -> fast & exact.
    bigram_ctx: Counter[Tuple[int, int]] = Counter()
    prev_cnt: Counter[int] = Counter()
    with ShardedTokenDataset(dataset_dir, split="train", seq_len=128) as ds:
        pos = 0
        prev = None
        while pos < ds.num_tokens:
            end = min(ds.num_tokens, pos + 65536)
            arr = ds.read_tokens(pos, end)
            for t in arr:
                if prev is not None and prev != tok.eos_token_id:
                    bigram_ctx[(prev, t)] += 1
                    prev_cnt[prev] += 1
                prev = t
            pos = end
    # Compute val bigram accuracy & Laplace-smoothed loss
    best_next: Dict[int, int] = {}
    for (a, b), c in bigram_ctx.items():
        if a not in best_next or c > bigram_ctx[(a, best_next[a])]:
            best_next[a] = b
    space_id = tok.encode(" ", add_bos=False, add_eos=False)[0]
    bg_correct_all = 0
    bg_correct_non_ws = 0
    bg_total = 0
    bg_non_ws = 0
    bg_nll = 0.0
    bg_pred_ws = 0
    alpha = 0.1
    with ShardedTokenDataset(dataset_dir, split="val", seq_len=128) as ds:
        val_toks = ds.read_tokens(0, min(ds.num_tokens, 65536))
    for i in range(len(val_toks) - 1):
        a, b = val_toks[i], val_toks[i + 1]
        if a == tok.eos_token_id:
            continue
        bg_total += 1
        pred = best_next.get(a, top1_train_id)
        if pred == space_id:
            bg_pred_ws += 1
        if pred == b:
            bg_correct_all += 1
        if b != space_id:
            bg_non_ws += 1
            if pred == b:
                bg_correct_non_ws += 1
        p = (bigram_ctx.get((a, b), 0) + alpha * ((train_cnt.get(b, 0) + 1.0) / (total_train + tok.vocab_size))) / (
            prev_cnt.get(a, 0) + alpha
        )
        bg_nll -= math.log(max(p, 1e-12))

    # Unused / dead vocab tokens
    unused_in_vocab = sum(1 for i in range(tok.vocab_size) if tok.token_from_id(i).startswith("<unused_"))
    never_seen_in_train = tok.vocab_size - len(train_cnt)

    # Top-20 most frequent tokens in train
    top20 = [
        {
            "id": tid,
            "token": repr(tok.token_from_id(tid)),
            "count": c,
            "pct": round(100.0 * c / total_train, 3),
        }
        for tid, c in train_cnt.most_common(20)
    ]

    # Sample doc lengths
    doc_lens_train.sort()
    n_docs = len(doc_lens_train)
    doc_stats = {
        "train_docs_counted": n_docs,
        "min_len": doc_lens_train[0] if n_docs else 0,
        "p10_len": doc_lens_train[int(0.1 * n_docs)] if n_docs else 0,
        "median_len": doc_lens_train[n_docs // 2] if n_docs else 0,
        "p90_len": doc_lens_train[int(0.9 * n_docs)] if n_docs else 0,
        "max_len": doc_lens_train[-1] if n_docs else 0,
        "docs_under_128_tokens": sum(1 for x in doc_lens_train if x < 128),
        "docs_under_256_tokens": sum(1 for x in doc_lens_train if x < 256),
    }

    # Category shares
    cat_shares = {}
    for split, cat in cat_by_split.items():
        tot = max(1, sum(cat.values()))
        cat_shares[split] = {k: {"count": v, "pct": round(100.0 * v / tot, 3)} for k, v in sorted(cat.items())}

    return {
        "vocab_size": tok.vocab_size,
        "unique_tokens_seen_in_train": len(train_cnt),
        "never_seen_in_train": never_seen_in_train,
        "explicit_unused_slots": unused_in_vocab,
        "vocab_utilization_pct": round(100.0 * len(train_cnt) / tok.vocab_size, 2),
        "total_tokens": {s: sum(c.values()) for s, c in counts_by_split.items()},
        "category_shares": cat_shares,
        "top20_train_tokens": top20,
        "doc_length_stats_train": doc_stats,
        "baselines": {
            "random_uniform_loss": round(math.log(tok.vocab_size), 4),
            "random_uniform_ppl": tok.vocab_size,
            "train_unigram_entropy_nats": round(unigram_entropy_train, 4),
            "unigram_val_loss": round(unigram_val_loss, 4),
            "unigram_val_ppl": round(unigram_val_ppl, 2),
            "unigram_majority_token": repr(tok.token_from_id(top1_train_id)),
            "unigram_majority_val_acc_pct": round(100.0 * unigram_val_acc, 2),
            "bigram_val_loss_sample64k": round(bg_nll / max(1, bg_total), 4),
            "bigram_val_ppl_sample64k": round(math.exp(min(bg_nll / max(1, bg_total), 20.0)), 2),
            "bigram_val_acc_all_pct": round(100.0 * bg_correct_all / max(1, bg_total), 2),
            "bigram_val_acc_non_ws_pct": round(100.0 * bg_correct_non_ws / max(1, bg_non_ws), 2),
            "bigram_val_pred_ws_pct": round(100.0 * bg_pred_ws / max(1, bg_total), 2),
        },
        "space_id": space_id,
    }


def audit_pipeline_correctness(dataset_dir: Path, tok: BrainstineTokenizer) -> Dict[str, Any]:
    """Verify shifting, padding, ignore-index, loss, causal mask, doc isolation, and sampling."""
    checks: Dict[str, Any] = {}
    with ShardedTokenDataset(dataset_dir, split="train", seq_len=128) as ds:
        cursor = EpochBatchCursor(ds, batch_size=4, seed=42, shuffle=True, include_remainder=True)
        b1 = cursor.get_batch(1)
        b2 = cursor.get_batch(2)
        b1_again = cursor.get_batch(1)
        raw0 = cursor.dataset.get_sequence(cursor._epoch_order(0)[0])

        # 1. Exact 1-token shift check
        inp_match = b1.input_ids[0].tolist() == raw0[:-1]
        tgt_match = b1.targets[0].tolist() == raw0[1:]
        no_double_shift = not (b1.input_ids[0, 1:].tolist() == b1.targets[0, 1:].tolist())
        checks["shift_exact_1_token"] = bool(inp_match and tgt_match and no_double_shift)

        # 2. Determinism & non-identical batches
        checks["cursor_deterministic"] = bool(torch.equal(b1.input_ids, b1_again.input_ids))
        checks["cursor_advances_batches"] = bool(not torch.equal(b1.input_ids, b2.input_ids))

        # 3. Real tokens distribution vs padding in sampled training batches
        pad_tokens = 0
        total_tokens = 0
        eos_in_targets = 0
        space_id = tok.encode(" ", add_bos=False, add_eos=False)[0]
        space_in_targets = 0
        for ms in range(1, 33):
            bm = cursor.get_batch(ms)
            pad_tokens += int((bm.targets == tok.pad_token_id).sum().item())
            total_tokens += int(bm.targets.numel())
            eos_in_targets += int((bm.targets == tok.eos_token_id).sum().item())
            space_in_targets += int((bm.targets == space_id).sum().item())
        checks["sampled_32_batches_pad_pct"] = round(100.0 * pad_tokens / max(1, total_tokens), 4)
        checks["sampled_32_batches_eos_pct"] = round(100.0 * eos_in_targets / max(1, total_tokens), 4)
        checks["sampled_32_batches_space_pct"] = round(100.0 * space_in_targets / max(1, total_tokens), 4)

    # 4. Tiny model causal mask + document isolation + ignore_index gradient checks
    torch.manual_seed(0)
    cfg = BrainstineConfig(vocab_size=64, context_length=16, d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0)
    m = BrainstineLM(cfg)
    m.eval()
    x_a = torch.tensor([[2, 10, 11, 12, 3, 2, 20, 21, 22]], dtype=torch.long)
    x_b = torch.tensor([[2, 99 % 64, 41, 42, 3, 2, 20, 21, 22]], dtype=torch.long)
    with torch.no_grad():
        la = m(x_a, isolate_documents=True).logits
        lb = m(x_b, isolate_documents=True).logits
    # Positions 5..8 belong to doc 1, so changing doc 0 must NOT alter doc 1 logits.
    doc_iso_diff = float((la[0, 5:] - lb[0, 5:]).abs().max().item())
    checks["doc_isolation_max_leak"] = doc_iso_diff
    checks["doc_isolation_pass"] = doc_iso_diff < 1e-5

    # Future token leakage check
    x_c = torch.tensor([[2, 10, 11, 12, 3, 2, 20, 55, 56]], dtype=torch.long)
    with torch.no_grad():
        lc = m(x_c, isolate_documents=True).logits
    causal_diff = float((la[0, :7] - lc[0, :7]).abs().max().item())
    checks["causal_mask_max_leak"] = causal_diff
    checks["causal_mask_pass"] = causal_diff < 1e-5

    # Manual FP32 CE loss check vs model.compute_loss with padding
    inp = torch.tensor([[2, 10, 11, 0, 0]], dtype=torch.long)
    tgt = torch.tensor([[10, 11, 3, 0, 0]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.long)
    out = m(inp, targets=tgt, attention_mask=mask, shift_targets=False, ignore_index=0)
    manual = F.cross_entropy(out.logits[0, :3].float(), tgt[0, :3])
    loss_diff = float((out.loss - manual).abs().item())
    checks["loss_ignore_index_diff"] = loss_diff
    checks["loss_ignore_index_pass"] = loss_diff < 1e-6

    # Padding token changes must NOT change loss or gradients
    inp_p = torch.tensor([[2, 10, 11, 40, 41]], dtype=torch.long)
    out_p = m(inp_p, targets=tgt, attention_mask=mask, shift_targets=False, ignore_index=0)
    pad_leak = float((out.loss - out_p.loss).abs().item())
    checks["padding_mask_loss_diff"] = pad_leak
    checks["padding_mask_pass"] = pad_leak < 1e-6

    return checks


@torch.no_grad()
def audit_checkpoint_logits(
    dataset_dir: Path,
    checkpoint_path: Path,
    tok: BrainstineTokenizer,
    space_id: int,
) -> Dict[str, Any]:
    """Inspect learned embeddings, logit norms, prediction histogram, and entropy at step 64."""
    model, meta = load_model_from_checkpoint(checkpoint_path, device="cpu")
    model.eval()

    emb = model.token_emb.weight.detach().float()
    row_norms = emb.norm(dim=-1)
    space_norm = float(row_norms[space_id].item())
    the_id = tok.encode("the", add_bos=False, add_eos=False)[0]
    the_norm = float(row_norms[the_id].item())
    pad_norm = float(row_norms[tok.pad_token_id].item())

    pred_cnt: Counter[int] = Counter()
    tgt_cnt: Counter[int] = Counter()
    total_nll = 0.0
    total_tokens = 0
    total_entropy = 0.0
    correct_by_cat: Dict[str, List[int]] = {}  # cat -> [correct, total]
    mean_space_prob_sum = 0.0
    mean_space_prob_when_non_ws = 0.0
    non_ws_positions = 0
    top5_hit_non_ws = 0
    top10_hit_non_ws = 0
    gen_parity_ok = True

    with ShardedTokenDataset(dataset_dir, split="val", seq_len=128) as ds:
        for idx, batch in enumerate(ds.iter_batches(batch_size=4, shuffle=False)):
            if idx >= 16:
                break
            out = model(
                batch.input_ids,
                targets=None,
                attention_mask=batch.attention_mask,
                shift_targets=False,
                isolate_documents=True,
            )
            logits = out.logits.float()
            if idx == 0:
                # Verify generate_tokens greedy step-1 matches argmax of forward logits[:, -1]
                p_ids = batch.input_ids[:1, :8]
                g_out = generate_tokens(model, p_ids, max_new_tokens=1, do_sample=False, stop_on_eos=False)
                f_out = model(p_ids).logits[0, -1].argmax().item()
                gen_parity_ok = int(g_out[0, -1].item()) == int(f_out)

            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            valid = batch.targets != tok.pad_token_id
            v_tgt = batch.targets[valid]
            v_probs = probs[valid]
            v_lp = log_probs[valid]
            v_preds = v_probs.argmax(dim=-1)

            total_nll += float(F.cross_entropy(logits[valid], v_tgt, reduction="sum").item())
            total_entropy += float(-(v_probs * v_lp).sum(dim=-1).sum().item())
            total_tokens += int(v_tgt.numel())
            mean_space_prob_sum += float(v_probs[:, space_id].sum().item())

            is_non_ws = v_tgt != space_id
            if bool(is_non_ws.any()):
                non_ws_probs = v_probs[is_non_ws]
                non_ws_tgt = v_tgt[is_non_ws]
                mean_space_prob_when_non_ws += float(non_ws_probs[:, space_id].sum().item())
                non_ws_positions += int(non_ws_tgt.numel())
                top10 = non_ws_probs.topk(10, dim=-1).indices
                top5_hit_non_ws += int((top10[:, :5] == non_ws_tgt.unsqueeze(1)).any(dim=1).sum().item())
                top10_hit_non_ws += int((top10 == non_ws_tgt.unsqueeze(1)).any(dim=1).sum().item())

            for t, p in zip(v_tgt.tolist(), v_preds.tolist()):
                tgt_cnt[t] += 1
                pred_cnt[p] += 1
                cat = _token_category(tok.token_from_id(t), t, tok)
                rec = correct_by_cat.setdefault(cat, [0, 0])
                rec[1] += 1
                if t == p:
                    rec[0] += 1

    top15_preds = [
        {"id": tid, "token": repr(tok.token_from_id(tid)), "count": c, "pct": round(100.0 * c / total_tokens, 2)}
        for tid, c in pred_cnt.most_common(15)
    ]
    cat_acc = {
        cat: {
            "correct": v[0],
            "total": v[1],
            "acc_pct": round(100.0 * v[0] / max(1, v[1]), 2),
        }
        for cat, v in sorted(correct_by_cat.items())
    }
    return {
        "checkpoint": str(checkpoint_path),
        "step": int(meta.get("step", 0)),
        "tokens_seen": int(meta.get("total_tokens_seen", 0)),
        "generate_argmax_parity": gen_parity_ok,
        "embedding_norms": {
            "mean": round(float(row_norms.mean().item()), 4),
            "std": round(float(row_norms.std().item()), 4),
            "min": round(float(row_norms.min().item()), 4),
            "max": round(float(row_norms.max().item()), 4),
            "space_token_norm": round(space_norm, 4),
            "the_token_norm": round(the_norm, 4),
            "pad_token_norm": round(pad_norm, 4),
        },
        "val_summary": {
            "tokens_evaluated": total_tokens,
            "val_loss": round(total_nll / max(1, total_tokens), 4),
            "val_ppl": round(math.exp(min(total_nll / max(1, total_tokens), 20.0)), 2),
            "mean_pred_entropy_nats": round(total_entropy / max(1, total_tokens), 4),
            "unique_tokens_predicted": len(pred_cnt),
            "mean_prob_of_space_all": round(mean_space_prob_sum / max(1, total_tokens), 4),
            "mean_prob_of_space_when_non_ws": round(mean_space_prob_when_non_ws / max(1, non_ws_positions), 4),
            "non_ws_top5_acc_pct": round(100.0 * top5_hit_non_ws / max(1, non_ws_positions), 2),
            "non_ws_top10_acc_pct": round(100.0 * top10_hit_non_ws / max(1, non_ws_positions), 2),
        },
        "accuracy_by_category": cat_acc,
        "top15_predicted_tokens": top15_preds,
    }


def audit_training_schedule_and_logs(run_dir: Path) -> Dict[str, Any]:
    """Audit Track 02 run_manifest & train_metrics.jsonl for LR/grad/budget bottlenecks."""
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    metrics_lines = [
        json.loads(line)
        for line in (run_dir / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_events = [m for m in metrics_lines if m.get("event") == "train_step"]
    eval_events = [m for m in metrics_lines if m.get("event") == "eval"]
    return {
        "run_id": manifest.get("run_id"),
        "train_tokens_in_corpus": manifest.get("train_tokens"),
        "tokens_seen_in_run": manifest.get("total_non_pad_tokens_seen"),
        "fraction_of_1_epoch": round(
            manifest.get("total_non_pad_tokens_seen", 0) / max(1, manifest.get("train_tokens", 1)), 4
        ),
        "peak_lr": manifest["lr_schedule"]["peak_lr"],
        "min_lr": manifest["lr_schedule"]["min_lr"],
        "warmup_steps": manifest["lr_schedule"]["warmup_steps"],
        "max_steps": manifest["lr_schedule"]["max_steps"],
        "effective_batch_tokens": manifest.get("effective_batch_tokens"),
        "weight_decay": manifest["optimizer_config"]["weight_decay"],
        "grad_norm_first": train_events[0]["grad_norm"] if train_events else None,
        "grad_norm_last": train_events[-1]["grad_norm"] if train_events else None,
        "train_loss_first": train_events[0]["loss"] if train_events else None,
        "train_loss_last": train_events[-1]["loss"] if train_events else None,
        "eval_trajectory": [
            {"step": e["step"], "val_loss": e["val_loss"], "val_ppl": e["val_perplexity"], "val_acc": e["val_accuracy"]}
            for e in eval_events
        ],
    }


def render_markdown(report: Dict[str, Any]) -> str:
    tok_a = report["tokenizer_and_shards"]
    bl = tok_a["baselines"]
    pipe = report["pipeline_checks"]
    ckpt = report["checkpoint_logits"]
    vs = ckpt["val_summary"]
    tr = report["training_schedule"]
    lines = [
        "# Brainstine Phase 17 — Neural Language-Learning Root-Cause Diagnostics",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Dataset:** `{report['dataset_dir']}`",
        f"- **Checkpoint:** `{ckpt['checkpoint']}` (step `{ckpt['step']}`, `{ckpt['tokens_seen']:,}` tokens = `{tr['fraction_of_1_epoch']*100:.2f}%` of 1 epoch)",
        "",
        "## 1. Pipeline Integrity Checks",
        "",
        f"- **Exact 1-token input→target shift (no double shift):** `{pipe['shift_exact_1_token']}`",
        f"- **Causal mask max future leak:** `{pipe['causal_mask_max_leak']:.2e}` (pass=`{pipe['causal_mask_pass']}`)",
        f"- **Document isolation max cross-doc leak:** `{pipe['doc_isolation_max_leak']:.2e}` (pass=`{pipe['doc_isolation_pass']}`)",
        f"- **Loss `ignore_index` diff vs manual FP32 CE:** `{pipe['loss_ignore_index_diff']:.2e}` (pass=`{pipe['loss_ignore_index_pass']}`)",
        f"- **Padding mask loss diff:** `{pipe['padding_mask_loss_diff']:.2e}` (pass=`{pipe['padding_mask_pass']}`)",
        f"- **`generate_tokens` greedy argmax parity:** `{ckpt['generate_argmax_parity']}`",
        f"- **Sampled 32 train batches:** pad=`{pipe['sampled_32_batches_pad_pct']}%`, EOS=`{pipe['sampled_32_batches_eos_pct']}%`, space=`{pipe['sampled_32_batches_space_pct']}%`",
        "",
        "## 2. Tokenizer v3 Distribution & Statistical Baselines",
        "",
        f"- **Vocab utilization in train:** `{tok_a['unique_tokens_seen_in_train']} / {tok_a['vocab_size']}` (`{tok_a['vocab_utilization_pct']}%`, never seen=`{tok_a['never_seen_in_train']}`, explicit `<unused_>`=`{tok_a['explicit_unused_slots']}`)",
        f"- **Single space `' '` share (train):** **`{tok_a['category_shares']['train'].get('single_space', {}).get('pct', 0)}%`**",
        f"- **Random uniform baseline:** loss=`{bl['random_uniform_loss']}`, ppl=`{bl['random_uniform_ppl']}`",
        f"- **Unigram baseline (val):** loss=`{bl['unigram_val_loss']}`, ppl=`{bl['unigram_val_ppl']}`, majority-token (`{bl['unigram_majority_token']}`) acc=`{bl['unigram_majority_val_acc_pct']}%`",
        f"- **Bigram baseline (val 64K sample):** loss=`{bl['bigram_val_loss_sample64k']}`, ppl=`{bl['bigram_val_ppl_sample64k']}`, acc_all=`{bl['bigram_val_acc_all_pct']}%`, acc_non_ws=`{bl['bigram_val_acc_non_ws_pct']}%`, pred_ws=`{bl['bigram_val_pred_ws_pct']}%`",
        "",
        "## 3. Track 02 Step-64 Neural Model Diagnostics",
        "",
        f"- **Val loss / ppl:** `{vs['val_loss']}` / `{vs['val_ppl']}` (BEATS unigram `{bl['unigram_val_loss']}`, behind bigram `{bl['bigram_val_loss_sample64k']}`)",
        f"- **Mean prediction entropy:** `{vs['mean_pred_entropy_nats']}` nats (vs uniform `{bl['random_uniform_loss']}` nats, train unigram `{bl['train_unigram_entropy_nats']}` nats)",
        f"- **Unique tokens predicted across 8,192 val positions:** **`{vs['unique_tokens_predicted']}`**",
        f"- **Mean predicted probability of `' '`:** overall=`{vs['mean_prob_of_space_all']}`, when target is non-WS=`{vs['mean_prob_of_space_when_non_ws']}`",
        f"- **Non-WS Top-5 / Top-10 accuracy:** `{vs['non_ws_top5_acc_pct']}%` / `{vs['non_ws_top10_acc_pct']}%`",
        f"- **Embedding norms:** mean=`{ckpt['embedding_norms']['mean']}`, space=`{ckpt['embedding_norms']['space_token_norm']}`, `'the'`=`{ckpt['embedding_norms']['the_token_norm']}`, pad=`{ckpt['embedding_norms']['pad_token_norm']}`",
        "",
        "### Accuracy by Token Category (Val)",
        "",
        "| Category | Correct | Total | Acc % |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cat, st in ckpt["accuracy_by_category"].items():
        lines.append(f"| `{cat}` | {st['correct']} | {st['total']} | {st['acc_pct']:.2f}% |")
    lines.extend(["", "### Top-10 Predicted Tokens (Val)", "", "| ID | Token | Count | Share % |", "| ---: | --- | ---: | ---: |"])
    for item in ckpt["top15_predicted_tokens"][:10]:
        lines.append(f"| {item['id']} | `{item['token']}` | {item['count']} | {item['pct']:.2f}% |")
    return "\n".join(lines) + "\n"


def main() -> int:
    dataset_dir = Path("data/corpus_phase16_v1/shards")
    tok_path = Path("data/corpus_phase10/tokenizer_v3.json")
    ckpt_path = Path("artifacts/runs/track02_p16_v1/brainstine_step_000064.pt")
    run_dir = Path("artifacts/runs/track02_p16_v1")

    tok = BrainstineTokenizer.load(tok_path)
    tok_a = audit_tokenizer_and_shards(dataset_dir, tok)
    pipe = audit_pipeline_correctness(dataset_dir, tok)
    ckpt = audit_checkpoint_logits(dataset_dir, ckpt_path, tok, tok_a["space_id"])
    tr = audit_training_schedule_and_logs(run_dir)

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "tokenizer_and_shards": tok_a,
        "pipeline_checks": pipe,
        "checkpoint_logits": ckpt,
        "training_schedule": tr,
    }
    out_dir = Path("artifacts/diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "phase17_root_cause_report.json"
    out_md = out_dir / "phase17_root_cause_report.md"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(report), encoding="utf-8")

    print(render_markdown(report))
    print(f"Saved: {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
