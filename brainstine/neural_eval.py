"""Brainstine Phase 17 — Strictly Neural-Only Language-Learning Evaluation Suite.

Evaluates ONLY ``BrainstineLM`` neural model weights across 7 core language tasks:
  1. coherent_sentence_generation
  2. paragraph_generation
  3. basic_factual_qa
  4. context_understanding
  5. instruction_following
  6. basic_mathematics
  7. basic_science_explanations

ZERO deterministic/symbolic modules (no AST solver, no document analyzer, no router).
Supports ANY Brainstine tokenizer with ``encode``, ``decode``, ``token_from_id``,
``pad_token_id``, ``unk_token_id``, ``bos_token_id``, ``eos_token_id`` so v3 and v4
models can be compared apples-to-apples using **bits-per-byte (BPB)** and surface quality.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn.functional as F

from .dataset import ShardedTokenDataset
from .generation import generate_text
from .model import BrainstineLM


@dataclass(frozen=True)
class NeuralTaskPrompt:
    """Single prompt for strictly neural-weight language evaluation."""

    task_id: str
    category: str
    prompt: str
    expected_keywords: Tuple[str, ...]
    max_new_tokens: int


NEURAL_TASK_SUITE: Tuple[NeuralTaskPrompt, ...] = (
    # 1. Coherent sentence generation
    NeuralTaskPrompt(
        "sent_01",
        "coherent_sentence_generation",
        "The Earth orbits the Sun once every",
        ("year", "365", "days", "solar", "orbit"),
        24,
    ),
    NeuralTaskPrompt(
        "sent_02",
        "coherent_sentence_generation",
        "Water freezes at zero degrees Celsius and boils at",
        ("100", "hundred", "celsius", "degrees"),
        24,
    ),
    # 2. Paragraph generation
    NeuralTaskPrompt(
        "para_01",
        "paragraph_generation",
        "Explain briefly why ecosystems depend on energy from the Sun:",
        ("plant", "sun", "energy", "photosynthesis", "food", "light"),
        64,
    ),
    # 3. Basic factual QA
    NeuralTaskPrompt(
        "qa_01",
        "basic_factual_qa",
        "Question: What gas do plants absorb during photosynthesis? Answer:",
        ("carbon", "dioxide", "co2"),
        20,
    ),
    NeuralTaskPrompt(
        "qa_02",
        "basic_factual_qa",
        "Question: What is the chemical symbol for water? Answer:",
        ("h2o", "hydrogen", "oxygen"),
        20,
    ),
    # 4. Context understanding
    NeuralTaskPrompt(
        "ctx_01",
        "context_understanding",
        "Context: Alice placed her blue notebook on the wooden desk before leaving the room. Question: Where is the blue notebook? Answer:",
        ("desk", "wooden"),
        20,
    ),
    # 5. Instruction following
    NeuralTaskPrompt(
        "instr_01",
        "instruction_following",
        "Write one short sentence defining gravity:",
        ("force", "mass", "attract", "pull", "object", "planet"),
        28,
    ),
    # 6. Basic mathematics
    NeuralTaskPrompt(
        "math_01",
        "basic_mathematics",
        "Question: What is 7 plus 5? Answer:",
        ("12", "twelve"),
        12,
    ),
    # 7. Basic science explanations
    NeuralTaskPrompt(
        "sci_01",
        "basic_science_explanations",
        "In physics, acceleration is defined as the rate of change of",
        ("velocity", "speed", "time"),
        24,
    ),
)

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")


def _detect_pure_space_ids(tokenizer: Any) -> Set[int]:
    ids: Set[int] = set()
    for s in (" ", "  "):
        enc = tokenizer.encode(s, add_bos=False, add_eos=False)
        if len(enc) == 1:
            ids.add(int(enc[0]))
    return ids


def _compute_text_quality(prompt: str, output: str, expected_keywords: Sequence[str]) -> Dict[str, Any]:
    cont = output[len(prompt) :] if output.startswith(prompt) else output
    cont_stripped = cont.strip()
    words = [w.lower() for w in _WORD_RE.findall(cont_stripped)]
    n_words = len(words)
    unique_words = len(set(words))
    distinct1 = unique_words / max(1, n_words)
    bigrams = [tuple(words[i : i + 2]) for i in range(max(0, n_words - 1))]
    distinct2 = len(set(bigrams)) / max(1, len(bigrams)) if bigrams else 0.0
    trigrams = [tuple(words[i : i + 3]) for i in range(max(0, n_words - 2))]
    rep3 = 0.0
    if trigrams:
        cnt = Counter(trigrams)
        rep3 = sum(c - 1 for c in cnt.values() if c > 1) / len(trigrams)
    alpha_chars = sum(1 for ch in cont_stripped if ch.isalpha())
    alpha_ratio = alpha_chars / max(1, len(cont_stripped))
    ws_ratio = sum(1 for ch in cont if ch.isspace()) / max(1, len(cont))
    cont_low = cont_stripped.lower()
    kw_hits = [kw for kw in expected_keywords if kw.lower() in cont_low]
    kw_rate = len(kw_hits) / max(1, len(expected_keywords))
    return {
        "continuation": cont,
        "continuation_chars": len(cont_stripped),
        "continuation_words": n_words,
        "distinct_1": round(distinct1, 4),
        "distinct_2": round(distinct2, 4),
        "repeated_word_trigram_rate": round(rep3, 4),
        "alpha_char_ratio": round(alpha_ratio, 4),
        "whitespace_char_ratio": round(ws_ratio, 4),
        "keyword_hits": kw_hits,
        "keyword_hit_rate": round(kw_rate, 4),
    }


@torch.no_grad()
def evaluate_neural_split_bpb(
    model: BrainstineLM,
    dataset_dir: Union[str, Path],
    split: str,
    tokenizer: Any,
    *,
    seq_len: int = 128,
    batch_size: int = 4,
    max_batches: int = 16,
) -> Dict[str, Any]:
    """Compute loss, perplexity, exact UTF-8 bits-per-byte (BPB), raw & non-WS accuracy."""
    model.eval()
    device = next(model.parameters()).device
    pad_id = model.config.pad_token_id
    pure_space_ids = _detect_pure_space_ids(tokenizer)
    eff_seq_len = min(seq_len, model.config.context_length)

    total_nll_nats = 0.0
    total_non_pad = 0
    total_correct = 0
    total_non_ws = 0
    total_non_ws_correct = 0
    total_ws = 0
    total_pred_ws = 0
    total_utf8_bytes = 0
    pred_unique: Set[int] = set()
    entropy_sum = 0.0

    with ShardedTokenDataset(
        dataset_dir,
        split=split,
        seq_len=eff_seq_len,
        expected_vocab_size=model.config.vocab_size,
        pad_token_id=pad_id,
    ) as ds:
        for idx, batch in enumerate(ds.iter_batches(batch_size=batch_size, shuffle=False)):
            if idx >= max_batches:
                break
            inp = batch.input_ids.to(device)
            tgt = batch.targets.to(device)
            mask = batch.attention_mask.to(device) if batch.attention_mask is not None else None
            out = model(
                inp,
                targets=None,
                attention_mask=mask,
                shift_targets=False,
                isolate_documents=True,
            )
            logits = out.logits.float()
            valid = tgt != pad_id
            if not bool(valid.any().item()):
                continue
            v_logits = logits[valid]
            v_tgt = tgt[valid]
            lp = F.log_softmax(v_logits, dim=-1)
            probs = lp.exp()
            entropy_sum += float(-(probs * lp).sum().item())
            total_nll_nats += float(F.cross_entropy(v_logits, v_tgt, reduction="sum").item())
            preds = v_logits.argmax(dim=-1)
            correct = preds == v_tgt
            pred_unique.update(preds.tolist())

            is_ws = torch.zeros_like(v_tgt, dtype=torch.bool)
            is_pred_ws = torch.zeros_like(preds, dtype=torch.bool)
            for sid in pure_space_ids:
                is_ws = is_ws | (v_tgt == sid)
                is_pred_ws = is_pred_ws | (preds == sid)
            is_non_ws = ~is_ws

            total_non_pad += int(v_tgt.numel())
            total_correct += int(correct.sum().item())
            total_ws += int(is_ws.sum().item())
            total_pred_ws += int(is_pred_ws.sum().item())
            total_non_ws += int(is_non_ws.sum().item())
            total_non_ws_correct += int((correct & is_non_ws).sum().item())

            # Measure exact UTF-8 byte count of decoded target tokens for cross-tokenizer BPB.
            decoded_chunk = tokenizer.decode(v_tgt.tolist(), skip_special_tokens=True)
            total_utf8_bytes += max(1, len(decoded_chunk.encode("utf-8")))

    mean_loss = total_nll_nats / max(1, total_non_pad)
    bpb = (total_nll_nats / math.log(2.0)) / max(1, total_utf8_bytes)
    return {
        "split": split,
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
        "true_pure_space_fraction": round(total_ws / max(1, total_non_pad), 6),
        "pred_pure_space_fraction": round(total_pred_ws / max(1, total_non_pad), 6),
    }


@torch.no_grad()
def evaluate_neural_7tasks(
    model: BrainstineLM,
    tokenizer: Any,
    *,
    dataset_dir: Union[str, Path],
    label: str,
    seq_len: int = 128,
    batch_size: int = 4,
    max_batches: int = 16,
    decode_mode: str = "sampled_guarded",
    seed: int = 1234,
) -> Dict[str, Any]:
    """Run strictly neural-only evaluation across val/test splits and all 7 language tasks."""
    val_metrics = evaluate_neural_split_bpb(
        model, dataset_dir, "val", tokenizer, seq_len=seq_len, batch_size=batch_size, max_batches=max_batches
    )
    test_metrics: Optional[Dict[str, Any]] = None
    if list(Path(dataset_dir).glob("test_*.bin")):
        test_metrics = evaluate_neural_split_bpb(
            model, dataset_dir, "test", tokenizer, seq_len=seq_len, batch_size=batch_size, max_batches=max_batches
        )

    device = next(model.parameters()).device
    suppress = tuple(
        t for t in (tokenizer.pad_token_id, tokenizer.unk_token_id, tokenizer.bos_token_id) if t is not None
    )
    results: List[Dict[str, Any]] = []
    for idx, task in enumerate(NEURAL_TASK_SUITE):
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + idx)
        if decode_mode == "greedy_raw":
            out = generate_text(
                model,
                tokenizer,
                task.prompt,
                max_new_tokens=task.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
            )
        elif decode_mode == "greedy_guarded":
            out = generate_text(
                model,
                tokenizer,
                task.prompt,
                max_new_tokens=task.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
                suppress_token_ids=suppress,
            )
        else:
            out = generate_text(
                model,
                tokenizer,
                task.prompt,
                max_new_tokens=task.max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_k=40,
                repetition_penalty=1.1,
                no_repeat_ngram_size=3,
                suppress_token_ids=suppress,
                generator=gen,
            )
        q = _compute_text_quality(task.prompt, out, task.expected_keywords)
        results.append(
            {
                "task_id": task.task_id,
                "category": task.category,
                "prompt": task.prompt,
                "expected_keywords": list(task.expected_keywords),
                **q,
            }
        )

    n = max(1, len(results))
    summary = {
        "mean_distinct_1": round(sum(r["distinct_1"] for r in results) / n, 4),
        "mean_distinct_2": round(sum(r["distinct_2"] for r in results) / n, 4),
        "mean_repeated_word_trigram_rate": round(sum(r["repeated_word_trigram_rate"] for r in results) / n, 4),
        "mean_keyword_hit_rate": round(sum(r["keyword_hit_rate"] for r in results) / n, 4),
        "mean_whitespace_char_ratio": round(sum(r["whitespace_char_ratio"] for r in results) / n, 4),
        "mean_alpha_char_ratio": round(sum(r["alpha_char_ratio"] for r in results) / n, 4),
    }

    return {
        "schema_version": 1,
        "layer": "neural_lm_weights_only_no_symbolic_modules",
        "label": label,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "decode_mode": decode_mode,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "generation_summary": summary,
        "tasks": results,
    }
