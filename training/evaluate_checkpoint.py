#!/usr/bin/env python3
"""Held-Out Test Split & Neural-Only Generation Probe Evaluator.

Evaluates a verified Stage A or Stage B LIGHTNING (formerly Brainstine) checkpoint strictly using its
own neural weights (zero KB retrieval, zero hybrid fallback, zero external APIs).
Computes:
- Held-out test loss & perplexity on test/manifest.json
- Optional held-out validation loss & perplexity on val/manifest.json
- Deterministic neural-only greedy generation probes (distinct-1, distinct-2,
  3-gram repetition rate, non-empty output rate)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brainstine.phase8_2_model import (  # noqa: E402
    count_unique_parameters,
    load_full_checkpoint,
    sha256_file,
    verify_sha256_sidecar,
)
from brainstine.phase8_2_tokenizer import assert_model_tokenizer_compatible  # noqa: E402
from brainstine.phase8_2_trainer import (  # noqa: E402
    ShardStreamDataset,
    evaluate_loss_on_batches,
    resolve_device_and_precision,
)
from training.final_pretraining import load_model_and_tokenizer_from_config  # noqa: E402

DEFAULT_NEURAL_PROBES: Tuple[str, ...] = (
    "Photosynthesis is the biological process by which",
    "The speed of light in a vacuum is",
    "In computer science, a hash table stores",
    "Gravity is a fundamental interaction that",
    "The capital of France is",
    "Water boils at standard atmospheric pressure at",
)


def _extract_prompt_ids(tokenizer: Any, prompt: str) -> List[int]:
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(prompt, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(prompt)
    else:
        raise TypeError(f"Unsupported tokenizer without encode(): {type(tokenizer).__name__}")
    return [int(i) for i in ids]


def _decode_ids(tokenizer: Any, ids: Sequence[int]) -> str:
    if hasattr(tokenizer, "decode"):
        try:
            return str(tokenizer.decode(list(ids), skip_special_tokens=True))
        except TypeError:
            return str(tokenizer.decode(list(ids)))
    raise TypeError(f"Unsupported tokenizer without decode(): {type(tokenizer).__name__}")


def _repetition_and_diversity_stats(text: str) -> Dict[str, Any]:
    tokens = text.strip().split()
    n = len(tokens)
    if n == 0:
        return {
            "word_count": 0,
            "non_empty": False,
            "distinct_1": 0.0,
            "distinct_2": 0.0,
            "trigram_repetition_rate": 0.0,
        }
    distinct_1 = len(set(tokens)) / float(n)
    if n >= 2:
        bigrams = [(tokens[i], tokens[i + 1]) for i in range(n - 1)]
        distinct_2 = len(set(bigrams)) / float(len(bigrams))
    else:
        distinct_2 = 1.0
    if n >= 3:
        trigrams = [(tokens[i], tokens[i + 1], tokens[i + 2]) for i in range(n - 2)]
        trigram_rep = 1.0 - (len(set(trigrams)) / float(len(trigrams)))
    else:
        trigram_rep = 0.0
    return {
        "word_count": n,
        "non_empty": True,
        "distinct_1": round(distinct_1, 4),
        "distinct_2": round(distinct_2, 4),
        "trigram_repetition_rate": round(trigram_rep, 4),
    }


@torch.no_grad()
def _greedy_generate(
    model: torch.nn.Module,
    prompt_ids: List[int],
    *,
    max_new_tokens: int,
    context_length: int,
    device: str,
    autocast_dtype: Optional[torch.dtype] = None,
    eos_token_id: Optional[int] = None,
) -> List[int]:
    if not prompt_ids:
        return []
    generated: List[int] = []
    cur = list(prompt_ids)
    for _ in range(max_new_tokens):
        window = cur[-context_length:]
        x = torch.tensor([window], dtype=torch.long, device=device)
        if autocast_dtype is not None:
            with torch.autocast(device_type=torch.device(device).type, dtype=autocast_dtype):
                out = model(x, targets=None, isolate_documents=True)
        else:
            out = model(x, targets=None, isolate_documents=True)
        logits = out.logits if hasattr(out, "logits") else out[0]
        next_id = int(torch.argmax(logits[0, -1, :]).item())
        if eos_token_id is not None and next_id == eos_token_id:
            break
        cur.append(next_id)
        generated.append(next_id)
    return generated


def evaluate_checkpoint_on_test(
    *,
    model_config_path: Union[str, Path],
    checkpoint_path: Union[str, Path],
    test_manifest_override: Optional[Union[str, Path]] = None,
    val_manifest_override: Optional[Union[str, Path]] = None,
    output_json: Optional[Union[str, Path]] = None,
    seq_len: Optional[int] = None,
    batch_size: int = 2,
    eval_batches: int = 8,
    max_new_tokens: int = 32,
    probes: Sequence[str] = DEFAULT_NEURAL_PROBES,
    device: str = "auto",
    mixed_precision: str = "auto",
    require_sidecar: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    spec, arch_cfg, tokenizer, _ = load_model_and_tokenizer_from_config(model_config_path)
    family = spec["model_family"]
    model_id = spec["model_id"]

    ckpt_p = Path(checkpoint_path)
    if not ckpt_p.is_absolute():
        ckpt_p = REPO_ROOT / ckpt_p
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"CHECKPOINT_MISSING: {ckpt_p}")

    sidecar = verify_sha256_sidecar(ckpt_p)
    if require_sidecar and not sidecar["ok"]:
        raise ValueError(f"CHECKPOINT_CORRUPT: SHA-256 sidecar verification failed for {ckpt_p}: {sidecar}")

    dev, prec = resolve_device_and_precision(device, mixed_precision)
    autocast_dtype: Optional[torch.dtype] = (
        torch.bfloat16 if prec == "bf16" else (torch.float16 if prec == "fp16" else None)
    )

    model, meta = load_full_checkpoint(
        ckpt_p,
        expected_family=family,
        expected_config=arch_cfg,
        expected_tokenizer_sha256=tokenizer.vocab_sha256,
        restore_rng=False,
        device=dev,
        require_optimizer_state=False,
    )
    assert_model_tokenizer_compatible(model, tokenizer)
    model.eval()

    eff_seq_len = int(seq_len or min(arch_cfg.context_length, 512))
    shards_dir = REPO_ROOT / spec["shards_dir"]
    test_manifest = Path(test_manifest_override) if test_manifest_override else (shards_dir / "test/manifest.json")
    val_manifest = Path(val_manifest_override) if val_manifest_override else (shards_dir / "val/manifest.json")
    if not test_manifest.is_absolute():
        test_manifest = REPO_ROOT / test_manifest
    if not val_manifest.is_absolute():
        val_manifest = REPO_ROOT / val_manifest

    test_ds = ShardStreamDataset(test_manifest, seq_len=eff_seq_len, seed=seed + 2, vocab_size=tokenizer.vocab_size)
    test_batches = test_ds.deterministic_eval_batches(batch_size, eval_batches, device=dev)
    test_tok_sha = test_ds.manifest.get("tokenizer_vocab_sha256")
    if test_tok_sha and test_tok_sha != tokenizer.vocab_sha256:
        raise ValueError(
            f"TOKENIZER_SHARD_MISMATCH: test manifest vocab_sha256={test_tok_sha} != tokenizer={tokenizer.vocab_sha256}"
        )
    test_metrics = evaluate_loss_on_batches(
        model, test_batches, isolate_documents=True, autocast_dtype=autocast_dtype
    )

    val_metrics: Optional[Dict[str, float]] = None
    if val_manifest.is_file():
        val_ds = ShardStreamDataset(val_manifest, seq_len=eff_seq_len, seed=seed + 1, vocab_size=tokenizer.vocab_size)
        val_batches = val_ds.deterministic_eval_batches(batch_size, eval_batches, device=dev)
        val_metrics = evaluate_loss_on_batches(
            model, val_batches, isolate_documents=True, autocast_dtype=autocast_dtype
        )

    model.eval()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    probe_results: List[Dict[str, Any]] = []
    for prompt in probes:
        prompt_ids = _extract_prompt_ids(tokenizer, prompt)
        gen_ids = _greedy_generate(
            model,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            context_length=arch_cfg.context_length,
            device=dev,
            autocast_dtype=autocast_dtype,
            eos_token_id=eos_id,
        )
        completion = _decode_ids(tokenizer, gen_ids)
        stats = _repetition_and_diversity_stats(completion)
        probe_results.append({
            "prompt": prompt,
            "generated_token_count": len(gen_ids),
            "completion": completion,
            **stats,
        })

    n_probes = max(1, len(probe_results))
    summary = {
        "schema_version": "brainstine_checkpoint_test_eval_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_mode": "neural_only_no_kb_no_fallback",
        "kb_retrieval_used": False,
        "hybrid_gate_used": False,
        "external_ai_apis_used": False,
        "model_id": model_id,
        "model_family": family,
        "num_parameters": count_unique_parameters(model, trainable_only=False),
        "tokenizer_id": spec["tokenizer_id"],
        "tokenizer_vocab_sha256": tokenizer.vocab_sha256,
        "checkpoint_path": str(ckpt_p),
        "checkpoint_sha256": sha256_file(ckpt_p),
        "sidecar_verified": bool(sidecar["ok"]),
        "checkpoint_global_step": int(meta.get("global_step", 0)),
        "checkpoint_tokens_seen": int(meta.get("tokens_seen", 0)),
        "checkpoint_best_val_loss": meta.get("best_val_loss"),
        "device": dev,
        "precision": prec,
        "seq_len": eff_seq_len,
        "batch_size": batch_size,
        "eval_batches": eval_batches,
        "test_manifest_sha256": test_ds.manifest_sha256,
        "test_metrics": test_metrics,
        "val_metrics": val_metrics,
        "neural_generation_summary": {
            "num_probes": len(probe_results),
            "non_empty_rate": round(sum(1 for r in probe_results if r["non_empty"]) / float(n_probes), 4),
            "mean_distinct_1": round(sum(r["distinct_1"] for r in probe_results) / float(n_probes), 4),
            "mean_distinct_2": round(sum(r["distinct_2"] for r in probe_results) / float(n_probes), 4),
            "mean_trigram_repetition_rate": round(
                sum(r["trigram_repetition_rate"] for r in probe_results) / float(n_probes), 4
            ),
        },
        "probes": probe_results,
    }

    out_path = Path(output_json) if output_json else ckpt_p.with_name(f"{ckpt_p.stem}_test_eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a LIGHTNING checkpoint on held-out test shards (neural-only).")
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-manifest", default=None)
    parser.add_argument("--val-manifest", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mixed-precision", default="auto")
    parser.add_argument("--skip-sidecar", action="store_true")
    args = parser.parse_args()

    res = evaluate_checkpoint_on_test(
        model_config_path=args.model_config,
        checkpoint_path=args.checkpoint,
        test_manifest_override=args.test_manifest,
        val_manifest_override=args.val_manifest,
        output_json=args.output_json,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        eval_batches=args.eval_batches,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        mixed_precision=args.mixed_precision,
        require_sidecar=not args.skip_sidecar,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
