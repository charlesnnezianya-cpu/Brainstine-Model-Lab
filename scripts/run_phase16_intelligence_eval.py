#!/usr/bin/env python3
"""Run reproducible Phase 16 10-domain intelligence & neural LM evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from brainstine.intelligence_bench import (
    render_intelligence_report_markdown,
    run_full_intelligence_evaluation,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Brainstine Phase 16 — 10-Domain Intelligence & Neural LM Evaluation"
    )
    parser.add_argument(
        "--dataset-dir",
        default="data/corpus_phase16_v1/shards",
        help="Immutable shard snapshot directory.",
    )
    parser.add_argument(
        "--tokenizer-path",
        default="data/corpus_phase10/tokenizer_v3.json",
        help="Path to BrainstineTokenizer v3 JSON.",
    )
    parser.add_argument(
        "--checkpoint",
        default="artifacts/runs/track02_p16_v1/brainstine_step_000064.pt",
        help="Optional BrainstineLM checkpoint path.",
    )
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument(
        "--out-json",
        default="artifacts/evals/phase16_intelligence_baseline.json",
    )
    parser.add_argument(
        "--out-md",
        default="artifacts/evals/phase16_intelligence_baseline.md",
    )
    args = parser.parse_args()

    ckpt: Optional[str] = args.checkpoint if args.checkpoint and Path(args.checkpoint).is_file() else None
    report = run_full_intelligence_evaluation(
        dataset_dir=args.dataset_dir,
        tokenizer_path=args.tokenizer_path,
        checkpoint_path=ckpt,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        max_new_tokens=args.max_new_tokens,
    )
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_intelligence_report_markdown(report), encoding="utf-8")

    sym = report["symbolic_10domain_benchmark"]
    print(f"Symbolic 10-domain probes: {sym['passed_probes']}/{sym['total_probes']} passed ({sym['overall_accuracy']*100:.1f}%)")
    for p in sym["probes"]:
        status = "PASS" if p["passed"] else "FAIL"
        print(f"  [{status}] {p['probe_id']} ({p['domain']}): actual={p['actual']} err={p['error']}")

    neu = report["neural_lm_evaluation"]
    if neu.get("evaluated"):
        v = neu["val_metrics"]
        print(
            f"Neural LM val (step {neu['checkpoint_step']}): loss={v['loss']:.4f} ppl={v['perplexity']:.2f} "
            f"acc_all={v['accuracy_all_tokens']*100:.2f}% acc_non_ws={v['accuracy_non_whitespace']*100:.2f}% "
            f"true_ws={v['whitespace_token_fraction']*100:.1f}% pred_ws={v['predicted_whitespace_fraction']*100:.1f}%"
        )
        t = neu.get("test_metrics")
        if t:
            print(
                f"Neural LM test (step {neu['checkpoint_step']}): loss={t['loss']:.4f} ppl={t['perplexity']:.2f} "
                f"acc_all={t['accuracy_all_tokens']*100:.2f}% acc_non_ws={t['accuracy_non_whitespace']*100:.2f}% "
                f"true_ws={t['whitespace_token_fraction']*100:.1f}% pred_ws={t['predicted_whitespace_fraction']*100:.1f}%"
            )
        for mode, st in neu["decoding_ablation"]["summary"].items():
            print(
                f"  decode[{mode}]: rep3={st['mean_repeated_trigram_rate']:.4f} "
                f"uniq={st['mean_unique_token_ratio']:.4f} ws={st['mean_whitespace_token_fraction']*100:.1f}% "
                f"ws_only={st['whitespace_only_rate']*100:.1f}%"
            )
    else:
        print(f"Neural LM not evaluated: {neu.get('reason')}")
    print(f"Saved: {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
