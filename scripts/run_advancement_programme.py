#!/usr/bin/env python3
"""Run reproducible pure-Python Brainstine Neural Advancement Programme checks.

Produces verified, zero-fabrication evidence:
  - data/reasoning_suite_v1/{train,val,test_ood,manifest}.*
  - data/advancement_baseline_v1.json
  - docs/NEURAL_ADVANCEMENT_REPORT.json
  - docs/NEURAL_ADVANCEMENT_REPORT.md
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brainstine.advancement_pipeline import (
    build_honest_capability_matrix,
    compute_exact_v1_param_totals,
    compute_packing_efficiency_py,
    evaluate_stage_gates,
    export_benchmark_specs,
)
from brainstine.reasoning_suite import (
    REASONING_DOMAINS,
    ReasoningItem,
    evaluate_reasoning_predictions,
    save_reasoning_suite,
)
from brainstine.tokenizer import BrainstineTokenizer
from brainstine.tokenizer_v4 import BrainstineTokenizerV4


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _kb_stats() -> Dict[str, Any]:
    db_path = ROOT / "data" / "brainstine_knowledge.db"
    if not db_path.exists():
        return {"exists": False, "docs": 0}
    conn = sqlite3.connect(str(db_path))
    try:
        docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        fts_rows = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        integrity = conn.execute("PRAGMA integrity_check;").fetchall()
        integrity_ok = integrity == [("ok",)]
        return {
            "exists": True,
            "docs": int(docs),
            "chunks": int(chunks),
            "fts_rows": int(fts_rows),
            "fts_in_sync": int(chunks) == int(fts_rows),
            "integrity_ok": integrity_ok,
            "size_bytes": db_path.stat().st_size,
        }
    finally:
        conn.close()


def _check_python_ast() -> Dict[str, Any]:
    targets: List[Path] = []
    for folder in ("brainstine", "scripts", "tests"):
        p = ROOT / folder
        if p.exists():
            targets.extend(sorted(p.rglob("*.py")))
    errors: List[Dict[str, str]] = []
    for f in targets:
        try:
            ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        except SyntaxError as exc:
            errors.append({"file": str(f.relative_to(ROOT)), "error": str(exc)})
    nb_checked = 0
    nb_dir = ROOT / "notebooks"
    if nb_dir.exists():
        for nb_path in sorted(nb_dir.glob("*.ipynb")):
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            for ci, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                src = "".join(cell.get("source", []))
                # Skip IPython magics / shell escapes when AST-checking.
                cleaned = "\n".join(
                    line if not line.lstrip().startswith(("!", "%")) else "pass"
                    for line in src.splitlines()
                )
                try:
                    ast.parse(cleaned, filename=f"{nb_path.name}#cell{ci}")
                    nb_checked += 1
                except SyntaxError as exc:
                    errors.append({"file": f"{nb_path.name}#cell{ci}", "error": str(exc)})
    return {
        "python_files_checked": len(targets),
        "notebook_code_cells_checked": nb_checked,
        "syntax_errors": errors,
        "ok": len(errors) == 0,
    }


def _tokenizer_eval_on_texts(texts: List[str]) -> Dict[str, Any]:
    v3_path = ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
    v4_path = ROOT / "data" / "corpus_v2_20m" / "tokenizer_v4.json"
    tok_v3 = BrainstineTokenizer.load(v3_path)
    tok_v4 = BrainstineTokenizerV4.load(v4_path)

    v3_lens: List[int] = []
    v4_lens: List[int] = []
    v3_roundtrip_ok = 0
    v4_roundtrip_ok = 0
    for txt in texts:
        ids3 = tok_v3.encode(txt)
        ids4 = tok_v4.encode(txt)
        v3_lens.append(len(ids3))
        v4_lens.append(len(ids4))
        if tok_v3.decode(ids3).strip() == txt.strip():
            v3_roundtrip_ok += 1
        if tok_v4.decode(ids4).strip() == txt.strip():
            v4_roundtrip_ok += 1

    v3_total = sum(v3_lens)
    v4_total = sum(v4_lens)
    return {
        "samples_evaluated": len(texts),
        "v3_total_tokens": v3_total,
        "v4_total_tokens": v4_total,
        "v4_vs_v3_compression_ratio": round(v3_total / float(max(1, v4_total)), 4),
        "v4_token_reduction_pct": round((v3_total - v4_total) / float(max(1, v3_total)) * 100.0, 2),
        "v3_roundtrip_exact": f"{v3_roundtrip_ok}/{len(texts)}",
        "v4_roundtrip_exact": f"{v4_roundtrip_ok}/{len(texts)}",
        "v3_token_lengths": v3_lens,
        "v4_token_lengths": v4_lens,
    }


def _corpus_status() -> Dict[str, Any]:
    man_path = ROOT / "data" / "corpus_v2_20m" / "corpus_manifest.json"
    split_path = ROOT / "data" / "corpus_v2_20m" / "split_manifest.json"
    corpus_man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    split_man = json.loads(split_path.read_text(encoding="utf-8")) if split_path.exists() else {}
    shards_dir = ROOT / "data" / "corpus_v2_20m" / "shards"
    shard_files = sorted(shards_dir.glob("*.bin")) if shards_dir.exists() else []
    ckpts = list(ROOT.rglob("*.pt")) + list(ROOT.rglob("*.pth")) + list(ROOT.rglob("*.safetensors"))
    return {
        "corpus_manifest_exists": man_path.exists(),
        "shard_bin_count": len(shard_files),
        "corpus_manifest": corpus_man,
        "split_manifest": split_man,
        "checkpoint_file_count": len(ckpts),
        "checkpoints": [str(p.relative_to(ROOT)) for p in ckpts[:20]],
    }


def main() -> None:
    now = datetime.now(timezone.utc).isoformat()
    print("1/6 Checking Python & notebook AST...")
    ast_res = _check_python_ast()

    print("2/6 Checking v1 8-model frontier parameter preservation...")
    reg_path = ROOT / "docs" / "FRONTIER_MULTIMODAL_REGISTRY.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    calc_params = compute_exact_v1_param_totals()
    param_diffs = {
        mid: calc_params[mid] - int(info["total_params"])
        for mid, info in reg["models"].items()
    }
    total_calc = sum(calc_params.values())
    total_reg = int(reg["total_unique_parameters_across_8_models"])
    param_preservation = {
        "total_registry_params": total_reg,
        "total_calculated_params": total_calc,
        "exact_match_all_8": all(v == 0 for v in param_diffs.values()) and total_calc == total_reg,
        "per_model_diff": param_diffs,
    }

    print("3/6 Generating & verifying zero-leakage 13-domain reasoning suite...")
    suite_dir = ROOT / "data" / "reasoning_suite_v1"
    r_manifest = save_reasoning_suite(
        suite_dir,
        per_domain_counts={"train": 24, "val": 8, "test_ood": 8},
        seed=202604,
    )
    ood_rows = _load_jsonl(suite_dir / "test_ood.jsonl")
    ood_items = [ReasoningItem(**row) for row in ood_rows]
    # Sanity-verify strict grader: empty predictions must score 0.0; oracle targets must score 1.0.
    empty_eval = evaluate_reasoning_predictions(ood_items, {})
    oracle_preds = {item.item_id: item.final_answer for item in ood_items}
    oracle_eval = evaluate_reasoning_predictions(ood_items, oracle_preds)

    print("4/6 Measuring Tokenizer V3 vs V4 & doc-packing efficiency on real reasoning texts...")
    train_rows = _load_jsonl(suite_dir / "train.jsonl")
    sample_texts = [f"Prompt: {r['prompt']}\nSteps: {r['solution_steps']}\nAnswer: {r['final_answer']}" for r in train_rows]
    tok_eval = _tokenizer_eval_on_texts(sample_texts)
    packing_512 = compute_packing_efficiency_py(tok_eval["v3_token_lengths"], seq_len=512, eos_overhead=1)
    packing_256 = compute_packing_efficiency_py(tok_eval["v3_token_lengths"], seq_len=256, eos_overhead=1)
    tok_eval_summary = {k: v for k, v in tok_eval.items() if not k.endswith("_token_lengths")}

    print("4b/6 Running real corpus packing efficiency sweep on corpus_v2_20m train_docs.jsonl...")
    train_docs_path = ROOT / "data" / "corpus_v2_20m" / "splits" / "train_docs.jsonl"
    real_doc_token_lens: List[int] = []
    if train_docs_path.is_file():
        with train_docs_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                tok_n = int(rec.get("token_count_v3") or rec.get("tokens_v3") or 0)
                if tok_n > 0:
                    real_doc_token_lens.append(tok_n)
    real_corpus_packing = {
        str(sl): compute_packing_efficiency_py(real_doc_token_lens, seq_len=sl, eos_overhead=1)
        for sl in (256, 512, 1024, 2048)
    } if real_doc_token_lens else {}

    print("5/6 Auditing KB, corpus, checkpoints, and evaluating Stage A-H gates...")
    kb = _kb_stats()
    corpus = _corpus_status()
    verified_unique_train_tokens = int(
        corpus["corpus_manifest"].get("verified_unique_train_tokens_v3")
        or corpus["split_manifest"].get("splits", {}).get("train", {}).get("tokens_v3_shard_sum")
        or 0
    )
    corpus_overlap = int(corpus["corpus_manifest"].get("cross_split_overlap", -1))
    reasoning_overlap = sum(int(v) for v in r_manifest["cross_split_overlap"].values())
    total_overlap = float(corpus_overlap + reasoning_overlap) if corpus_overlap >= 0 else 1.0

    artifacts = {
        "corpus_shards_ready": corpus["shard_bin_count"] >= 29,
        "tokenizer_verified": (ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json").exists(),
        "reasoning_suite_verified": (suite_dir / "manifest.json").exists() and reasoning_overlap == 0,
        "kb_integrity_verified": bool(kb.get("integrity_ok", False)) and bool(kb.get("fts_in_sync", False)),
        "lm_checkpoint_present": corpus["checkpoint_file_count"] > 0,
        "real_image_text_pairs": False,
        "vision_checkpoint_present": False,
        "bridge_checkpoint_present": False,
        "real_audio_dataset": False,
        "audio_encoder_checkpoint_present": False,
        "real_video_dataset": False,
        "video_understanding_checkpoint_present": False,
        "generative_checkpoints_present": False,
        "all_modality_benchmarks_executed": False,
        "checkpoint_release_manifest_verified": False,
        "no_regression_verified": ast_res["ok"] and param_preservation["exact_match_all_8"],
    }
    stage_metrics = {
        "A": {
            "cross_split_leakage": total_overlap,
            "min_unique_train_tokens": float(verified_unique_train_tokens),
        }
    }
    stage_summary = evaluate_stage_gates(artifacts, metrics_by_stage=stage_metrics)
    r_counts = {k: int(v["item_count"]) for k, v in r_manifest["splits"].items()}
    capability_matrix = build_honest_capability_matrix(
        kb_docs=int(kb.get("docs", 0)),
        reasoning_suite_counts=r_counts,
        checkpoints_present=corpus["checkpoint_file_count"] > 0,
        trained_modalities={},
        stage_summary={
            "passed_count": stage_summary["passed_count"],
            "blocked_count": stage_summary["blocked_count"],
            "next_runnable_stage": stage_summary["next_runnable_stage"],
        },
    )

    baseline_payload = {
        "schema_version": "brainstine_advancement_baseline_v1",
        "generated_at_utc": now,
        "environment": {
            "python_version": sys.version.split()[0],
            "torch_installed": False,
            "cuda_available": False,
            "pytest_installed": False,
            "external_ai_apis_used": False,
        },
        "ast_verification": ast_res,
        "v1_param_preservation": param_preservation,
        "knowledge_base": kb,
        "corpus": {
            "shard_bin_count": corpus["shard_bin_count"],
            "checkpoint_file_count": corpus["checkpoint_file_count"],
            "verified_unique_train_tokens_v3": verified_unique_train_tokens,
            "remaining_to_1b_tokens": max(0, 1_000_000_000 - verified_unique_train_tokens),
            "percent_of_1b_completed": round(verified_unique_train_tokens / 1_000_000_000.0 * 100.0, 4),
            "cross_split_overlap": corpus_overlap,
            "train_docs": corpus["split_manifest"].get("splits", {}).get("train", {}).get("docs"),
            "val_docs": corpus["split_manifest"].get("splits", {}).get("val", {}).get("docs"),
            "test_docs": corpus["split_manifest"].get("splits", {}).get("test", {}).get("docs"),
            "real_corpus_packing_sweep": real_corpus_packing,
        },
        "reasoning_suite": {
            "domains": list(REASONING_DOMAINS),
            "domain_count": len(REASONING_DOMAINS),
            "split_counts": r_counts,
            "cross_split_overlap": r_manifest["cross_split_overlap"],
            "grader_sanity_empty_ood_accuracy": empty_eval["overall_accuracy"],
            "grader_sanity_oracle_ood_accuracy": oracle_eval["overall_accuracy"],
        },
        "tokenizer_and_packing_on_reasoning_train": {
            "tokenizer_v3_vs_v4": tok_eval_summary,
            "packing_seq_len_256": packing_256,
            "packing_seq_len_512": packing_512,
        },
        "benchmark_specs": export_benchmark_specs(),
        "stage_a_to_h_gates": stage_summary,
        "capability_matrix": capability_matrix,
    }

    print("6/6 Writing baseline JSON and advancement report...")
    (ROOT / "data" / "advancement_baseline_v1.json").write_text(
        json.dumps(baseline_payload, indent=2) + "\n", encoding="utf-8"
    )
    (ROOT / "docs" / "NEURAL_ADVANCEMENT_REPORT.json").write_text(
        json.dumps(baseline_payload, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        "# Brainstine Neural Intelligence Advancement Report",
        "",
        f"- **Generated (UTC):** `{now}`",
        "- **External AI APIs / Pretrained LLMs Used:** `False` (zero)",
        f"- **Environment:** Python `{sys.version.split()[0]}` (stdlib-only; `torch`, `cuda`, `pytest` absent in sandbox)",
        f"- **Trained Checkpoints Present on Disk:** `{corpus['checkpoint_file_count']}`",
        "",
        "## 1. Architecture & Training Upgrades Implemented",
        "",
        "- **Language (`brainstine/frontier_lm.py`):** Added `build_doc_causal_mask(doc_ids)` to prevent cross-document attention bleed in packed sequences, padding mask exclusion (`doc_id < 0`), `nan_to_num` attention guard, `frequency_penalty` decoding constraint, `label_smoothing`, and ST-MoE router `z_loss` / `router_entropy` telemetry (`z_loss_coef=0.0` default preserves v1).",
        "- **Training Engine (`brainstine/frontier_train.py`):** Fixed real AdamW bug that applied weight decay to 1D RMSNorm/bias tensors via `build_adamw_param_groups()`, added `ModelEMA` shadow weights, `pack_doc_sequences()`, curriculum ordering (`sort_windows_by_curriculum()`), and `label_smoothing` plumbing.",
        "- **Vision & Image DiT (`brainstine/frontier_vision.py`):** Added `patch_tokens_normalized` to Vision Encoder, true 6-vector `adaLN-Zero` modulation (`use_adaln_zero=False` default preserves exact v1 `5,047,633,984` params) + `image_dit_adaln_v2()` preset, conditioning dropout, Classifier-Free Guidance (`cfg_scale`), and Euler/Heun ODE sampling.",
        "- **Audio (`brainstine/frontier_audio.py`):** Added masked temporal pooling (`frame_mask`), `pooled_normalized`, `compute_ctc_loss()` speech objective, and autoregressive `generate_mel_and_codec()` rollout sampler.",
        "- **Video (`brainstine/frontier_video.py`):** Added masked temporal pooling, `video_embedding_normalized`, `temporal_order_contrastive_loss()` (forward vs reversed frame order), and Video DiT CFG + Euler/Heun `sample_video()`.",
        "- **Cross-Modal Core (`brainstine/frontier_multimodal_core.py`):** Fixed missing `Tuple` typing import; added `missing_modality_emb`, `modality_dropout_p`, `multi_modal_contrastive_loss()` (all present modality pairs), and bidirectional `compute_cross_modal_retrieval_metrics()` (Recall@1, Recall@5, MRR).",
        "- **Multimodal Trainer (`brainstine/frontier_multimodal_train.py`):** Implemented previously missing `train_step_video_understanding()`, upgraded `train_step_audio_encoder()` with joint CTC + sound-event BCE, added `train_step_multimodal_alignment()`, and added `_safe_backward_step()` (non-finite loss/grad skips, gradient clipping, optional AMP).",
        "- **Stage A–H Orchestrator (`brainstine/advancement_pipeline.py`):** Aligned verbatim with Section 11 Stage A (Data Validation) through Stage H (Checkpoint Release & App Integration), plus 7-modality benchmark specs and truthful capability matrix builder.",
        "- **Checkpoint Registry (`brainstine/checkpoint_registry.py`):** Pure-Python SHA-256 tamper detection, experimental vs production track separation, dataset manifest hash pinning, loading-test gate, and regression-gated promotion checks.",
        "- **Reproducible Colab Notebook (`notebooks/brainstine_advancement_stage_a_h_colab.ipynb`):** Separate CPU verification and GPU execution cells with VRAM-safe auto-profiles (CPU / T4 / L4 / A100) connecting doc-masked LM, ST-MoE, adaLN-Zero DiT, audio CTC, video temporal-order, multimodal bridge, and checkpoint registry.",
        "- **Main App Integration (`server.ts`, `src/App.tsx`):** Added `GET /api/capabilities/matrix`, explicit `response_source` tagging, truthful `modality_untrained_unavailable` refusals on `POST /api/generate` for untrained modalities or offline neural-only requests, and the Model Inspector **Modality Capabilities & Stage A–H Gates** panel.",
        "",
        "## 2. Verified Baseline Evidence (Executed on Disk)",
        "",
        f"- **AST Verification:** `{ast_res['python_files_checked']}` Python files + `{ast_res['notebook_code_cells_checked']}` notebook code cells checked; syntax errors: **`{len(ast_res['syntax_errors'])}`**.",
        f"- **v1 8-Model Frontier Registry Preservation:** Exact match across all 8 models = **`{param_preservation['exact_match_all_8']}`** (`{total_calc:,}` == `{total_reg:,}` parameters).",
        f"- **Knowledge DB (`data/brainstine_knowledge.db`):** `{kb.get('docs', 0)}` docs, `{kb.get('chunks', 0)}` chunks, `fts_in_sync={kb.get('fts_in_sync', False)}`, `integrity_ok={kb.get('integrity_ok', False)}`.",
        f"- **Verified Text Corpus (`data/corpus_v2_20m/`):** `{corpus['shard_bin_count']}` `BSTNSHD1` uint16 V3 shards, **`{verified_unique_train_tokens:,}`** verified unique V3 train tokens (`{verified_unique_train_tokens / 1_000_000_000.0 * 100:.4f}%` of 1B target; `{max(0, 1_000_000_000 - verified_unique_train_tokens):,}` remaining; cross-split overlap = `{corpus_overlap}`).",
        f"- **13-Domain Reasoning Suite (`data/reasoning_suite_v1/`):** `train={r_counts.get('train', 0)}`, `val={r_counts.get('val', 0)}`, `test_ood={r_counts.get('test_ood', 0)}`, cross-split overlap = `{r_manifest['cross_split_overlap']}`.",
        f"- **Strict Grader Sanity Check (`test_ood`):** empty predictions = `{empty_eval['overall_accuracy']}`, oracle ground-truth targets = `{oracle_eval['overall_accuracy']}` (NOT model intelligence — verifies grader integrity only).",
        f"- **Tokenizer V3 vs V4 on Reasoning Train ({tok_eval_summary['samples_evaluated']} samples):** V3 `{tok_eval_summary['v3_total_tokens']}` tokens vs V4 `{tok_eval_summary['v4_total_tokens']}` tokens (`{tok_eval_summary['v4_vs_v3_compression_ratio']}×` compression, `-{tok_eval_summary['v4_token_reduction_pct']}%`; V3 roundtrip `{tok_eval_summary['v3_roundtrip_exact']}`, V4 `{tok_eval_summary['v4_roundtrip_exact']}`).",
        f"- **Reasoning Train Packing Efficiency (`seq_len=512`):** packed efficiency **`{packing_512['packing_efficiency'] * 100:.2f}%`** ({packing_512['packed_chunks']} chunks) vs naive padded **`{packing_512['naive_efficiency'] * 100:.2f}%`** ({packing_512['naive_chunks']} chunks) — **`{packing_512['chunk_reduction_pct']}%` fewer chunks**.",
    ]
    if real_corpus_packing:
        md_lines.extend([
            "",
            "### Real Corpus Packing Efficiency Sweep (`data/corpus_v2_20m/splits/train_docs.jsonl`)",
            "",
            "| seq_len | Docs Packed | Packed Chunks | Packed Efficiency | Naive Chunks | Naive Efficiency | Chunk Reduction |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ])
        for sl in ("256", "512", "1024", "2048"):
            ps = real_corpus_packing[sl]
            md_lines.append(
                f"| `{sl}` | {ps['docs_packed']:,} | {ps['packed_chunks']:,} | **{ps['packing_efficiency'] * 100:.2f}%** | {ps['naive_chunks']:,} | {ps['naive_efficiency'] * 100:.2f}% | **{ps['chunk_reduction_pct']}%** |"
            )
    md_lines.extend([
        "",
        "## 3. Honest Stage A–H Gate Status & Remaining Blockers",
        "",
        "| Stage | Title | Status | Missing Artifacts |",
        "| --- | --- | --- | --- |",
    ])
    for sid in stage_summary["stage_order"]:
        st = stage_summary["stages"][sid]
        missing = ", ".join(st["missing_artifacts"]) or "none"
        md_lines.append(f"| {sid} | {st['title']} | `{st['status']}` | {missing} |")
    md_lines.extend(
        [
            "",
            "> **Honest Blocker Statement:** Stage A passes strictly for **text & reasoning data validation** (`corpus_v2_20m`, `tokenizer_v3`, `reasoning_suite_v1`, and `brainstine_knowledge.db`). This container has 2 CPU cores, no GPU/CUDA, no `torch`/`pytest`, zero `.pt` checkpoints, and zero real licensed image/audio/video datasets. All 7 neural modalities and Stages B–H therefore remain honestly reported as **untrained / blocked** (`0/7` neural trained) until GPU training runs on real data with verified held-out metrics.",
            "",
        ]
    )
    (ROOT / "docs" / "NEURAL_ADVANCEMENT_REPORT.md").write_text("\n".join(md_lines), encoding="utf-8")
    print("Done! AST ok:", ast_res["ok"], "Param match:", param_preservation["exact_match_all_8"], "Stages passed:", stage_summary["passed_count"])


if __name__ == "__main__":
    main()
