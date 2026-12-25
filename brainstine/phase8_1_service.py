"""Brainstine Model Lab — Phase 8.1 Real Python Inference, Evaluation & Retrieval Service.

Invoked by ``server.ts`` to serve genuine neural inference, real capability
evaluation, honest health checks, and persistent BM25 document retrieval.

Strictly enforces:
- Zero fake/hardcoded fallback text when a checkpoint is missing or incompatible.
- Zero commercial/external LLM API dependencies.
- Explicit labeling of whether the loaded checkpoint is an authentic historical
  continuation or a fresh Phase 8.1 remediation experiment.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TOKENIZER_PATH = REPO_ROOT / "data" / "corpus_phase10" / "tokenizer_v3.json"
DEFAULT_RETRIEVAL_INDEX = REPO_ROOT / "data" / "phase8_1" / "retrieval_index" / "bm25_index.json"
DEFAULT_EVAL_JSONL = REPO_ROOT / "data" / "corpus_phase6_curriculum" / "eval_splits" / "test_by_capability.jsonl"
DEFAULT_EXP_CHECKPOINT = REPO_ROOT / "checkpoints" / "phase8_1_lm" / "brainstine_p8_1_exp_latest.pt"
HISTORICAL_PHASE7_CHECKPOINT = REPO_ROOT / "checkpoints" / "phase7_lm" / "brainstine_step_002650.pt"
HISTORICAL_PHASE6_CHECKPOINT = REPO_ROOT / "checkpoints" / "phase6_lm" / "brainstine_step_002500.pt"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_checkpoint(requested: Optional[str]) -> Optional[Path]:
    if requested:
        p = Path(requested)
        return p if p.is_absolute() else (REPO_ROOT / p)
    for candidate in (DEFAULT_EXP_CHECKPOINT, HISTORICAL_PHASE7_CHECKPOINT, HISTORICAL_PHASE6_CHECKPOINT):
        if candidate.is_file():
            return candidate
    return None


def _emit(payload: Dict[str, Any], exit_code: int = 0) -> None:
    print(json.dumps(payload), flush=True)
    sys.exit(exit_code)


def _load_real_model(ckpt_path: Optional[Path], tok_path: Path):
    import torch
    from brainstine.checkpoint import (
        build_tokenizer_metadata,
        load_checkpoint,
        validate_checkpoint_compatibility,
        verify_checkpoint_integrity,
    )
    from brainstine.config import BrainstineConfig
    from brainstine.model import BrainstineLM
    from brainstine.tokenizer import BrainstineTokenizer

    if ckpt_path is None:
        return None, None, None, {
            "error_code": "CHECKPOINT_MISSING",
            "error": (
                "No verified BrainstineLM checkpoint file (.pt) exists on disk. "
                "Authentic Phase 1-7 checkpoints are excluded by .gitignore and were not restored. "
                "Run Phase 8.1 remediation training or restore an authentic checkpoint before inference."
            ),
        }
    if not ckpt_path.is_file():
        return None, None, None, {
            "error_code": "CHECKPOINT_NOT_FOUND",
            "error": f"Requested checkpoint not found: {ckpt_path}",
        }
    if not tok_path.is_file():
        return None, None, None, {
            "error_code": "TOKENIZER_MISSING",
            "error": f"Tokenizer not found: {tok_path}",
        }

    integrity = verify_checkpoint_integrity(ckpt_path)
    if not integrity.get("valid"):
        return None, None, None, {
            "error_code": "CHECKPOINT_CORRUPT",
            "error": f"Checkpoint integrity check failed for {ckpt_path}",
            "integrity": integrity,
        }

    tok = BrainstineTokenizer.load(tok_path)
    raw = load_checkpoint(ckpt_path, map_location="cpu")
    cfg = BrainstineConfig.from_dict(raw["model_config"])
    model = BrainstineLM(cfg)
    validate_checkpoint_compatibility(
        raw,
        model=model,
        expected_tokenizer_metadata=build_tokenizer_metadata(tok),
    )
    model.load_state_dict(raw["model_state_dict"])
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    meta = {
        "checkpoint_path": str(ckpt_path.relative_to(REPO_ROOT)) if ckpt_path.is_relative_to(REPO_ROOT) else str(ckpt_path),
        "checkpoint_bytes": ckpt_path.stat().st_size,
        "checkpoint_sha256": _sha256_file(ckpt_path),
        "step": int(raw.get("step", 0)),
        "parameter_count": int(model.num_parameters),
        "tensor_count": len(raw.get("model_state_dict", {})),
        "model_config": cfg.to_dict(),
        "tokenizer_path": str(tok_path.relative_to(REPO_ROOT)) if tok_path.is_relative_to(REPO_ROOT) else str(tok_path),
        "tokenizer_vocab_size": tok.vocab_size,
        "tokenizer_vocab_sha256": tok.vocab_sha256,
        "has_optimizer_state": bool(integrity.get("has_optimizer_state")),
        "has_scheduler_state": bool(integrity.get("has_scheduler_state")),
        "run_mode": str(raw.get("extra_metadata", {}).get("run_mode", "unknown")),
        "is_authentic_phase7_continuation": bool(raw.get("extra_metadata", {}).get("is_authentic_phase7_continuation", False)),
        "device": device,
        "cuda_available": bool(torch.cuda.is_available()),
        "external_llm_api_used": False,
    }
    return model, tok, meta, None


def cmd_health(args: argparse.Namespace) -> None:
    ckpt_path = _resolve_checkpoint(args.checkpoint)
    tok_path = Path(args.tokenizer) if args.tokenizer else DEFAULT_TOKENIZER_PATH
    idx_path = Path(args.index) if args.index else DEFAULT_RETRIEVAL_INDEX

    retrieval_info: Dict[str, Any] = {"index_exists": idx_path.is_file(), "path": str(idx_path)}
    if idx_path.is_file():
        try:
            from brainstine.phase8_1_retrieval import PersistentBM25Index
            idx = PersistentBM25Index.load(idx_path, verify_sha256=True)
            retrieval_info.update({
                "index_valid": True,
                "passages_indexed": len(idx.passages),
                "vocabulary_terms": len(idx.postings),
                "unique_documents_indexed": idx.metadata.get("unique_documents_indexed", 0),
                "sha256": _sha256_file(idx_path),
            })
        except Exception as exc:
            retrieval_info.update({"index_valid": False, "error": str(exc)})

    try:
        import torch
        cuda_ok = bool(torch.cuda.is_available())
        torch_ver = torch.__version__
    except Exception as exc:
        _emit({
            "ok": False,
            "status": "degraded_torch_unavailable",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "error": str(exc),
            "retrieval": retrieval_info,
        }, exit_code=1)
        return

    _, _, meta, err = _load_real_model(ckpt_path, tok_path)
    if err:
        _emit({
            "ok": False,
            "status": "model_unavailable",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "torch_version": torch_ver,
            "cuda_available": cuda_ok,
            "historical_phase7_present": HISTORICAL_PHASE7_CHECKPOINT.is_file(),
            "historical_phase6_present": HISTORICAL_PHASE6_CHECKPOINT.is_file(),
            "retrieval": retrieval_info,
            **err,
        }, exit_code=0)
        return

    _emit({
        "ok": True,
        "status": "healthy_real_model_loaded",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch_ver,
        "model": meta,
        "historical_phase7_present": HISTORICAL_PHASE7_CHECKPOINT.is_file(),
        "historical_phase6_present": HISTORICAL_PHASE6_CHECKPOINT.is_file(),
        "retrieval": retrieval_info,
    }, exit_code=0)


def cmd_generate(args: argparse.Namespace) -> None:
    prompt = args.prompt.strip()
    if not prompt:
        _emit({"ok": False, "error_code": "INVALID_PROMPT", "error": "Prompt must be non-empty."}, exit_code=2)
        return
    max_new_tokens = max(1, min(int(args.max_new_tokens), 128))
    temperature = max(0.0, min(float(args.temperature), 2.0))
    ckpt_path = _resolve_checkpoint(args.checkpoint)
    tok_path = Path(args.tokenizer) if args.tokenizer else DEFAULT_TOKENIZER_PATH

    try:
        model, tok, meta, err = _load_real_model(ckpt_path, tok_path)
    except Exception as exc:
        _emit({"ok": False, "error_code": "MODEL_LOAD_FAILED", "error": str(exc)}, exit_code=1)
        return

    if err or model is None or tok is None or meta is None:
        _emit({"ok": False, **(err or {"error": "Model unavailable"})}, exit_code=1)
        return

    import torch
    from brainstine.generation import generate_text
    if args.seed is not None:
        torch.manual_seed(int(args.seed))
    t0 = time.perf_counter()
    prompt_ids = tok.encode(prompt, add_bos=True, add_eos=False)
    full_text = generate_text(
        model,
        tok,
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=args.top_k if args.top_k and args.top_k > 0 else None,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    continuation = full_text[len(prompt):] if full_text.startswith(prompt) else full_text
    full_ids = tok.encode(full_text, add_bos=True, add_eos=False)
    gen_tokens = max(0, len(full_ids) - len(prompt_ids))

    _emit({
        "ok": True,
        "schema_version": "phase8_1_real_inference_v1",
        "prompt": prompt,
        "generated_continuation": continuation,
        "generated_text": full_text,
        "prompt_tokens": len(prompt_ids),
        "tokens_generated": gen_tokens,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "latency_ms": round(elapsed_ms, 2),
        "inference_source": "real_pytorch_brainstine_lm_forward",
        "external_llm_api_used": False,
        "knowledge_source": "model_parameter_generation_only",
        "model": meta,
    }, exit_code=0)


def cmd_evaluate(args: argparse.Namespace) -> None:
    ckpt_path = _resolve_checkpoint(args.checkpoint)
    tok_path = Path(args.tokenizer) if args.tokenizer else DEFAULT_TOKENIZER_PATH
    eval_path = Path(args.eval_jsonl) if args.eval_jsonl else DEFAULT_EVAL_JSONL

    if not eval_path.is_file():
        _emit({"ok": False, "error_code": "EVAL_SPLIT_MISSING", "error": f"Eval split not found: {eval_path}"}, exit_code=1)
        return

    try:
        model, tok, meta, err = _load_real_model(ckpt_path, tok_path)
    except Exception as exc:
        _emit({"ok": False, "error_code": "MODEL_LOAD_FAILED", "error": str(exc)}, exit_code=1)
        return

    if err or model is None or tok is None or meta is None:
        _emit({"ok": False, **(err or {"error": "Model unavailable"})}, exit_code=1)
        return

    from brainstine.phase6_curriculum import evaluate_phase6_capabilities
    t0 = time.perf_counter()
    report = evaluate_phase6_capabilities(
        model,
        tok,
        eval_path,
        label=f"phase8_1_real_eval_step_{meta['step']}",
        generate_samples=int(args.generate_samples),
    )
    elapsed_s = time.perf_counter() - t0
    _emit({
        "ok": True,
        "schema_version": "phase8_1_real_evaluation_v1",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "eval_split_path": str(eval_path.relative_to(REPO_ROOT)) if eval_path.is_relative_to(REPO_ROOT) else str(eval_path),
        "eval_split_sha256": _sha256_file(eval_path),
        "elapsed_seconds": round(elapsed_s, 3),
        "chance_baseline_4choice_mcq": 0.25,
        "scoring_method": "Exact model completion NLL (mean/sum/PMI) + greedy generation 3-gram repetition check",
        "model": meta,
        "evaluation": report,
    }, exit_code=0)


def cmd_retrieve(args: argparse.Namespace) -> None:
    query = args.query.strip()
    if not query:
        _emit({"ok": False, "error_code": "INVALID_QUERY", "error": "Query must be non-empty."}, exit_code=2)
        return
    idx_path = Path(args.index) if args.index else DEFAULT_RETRIEVAL_INDEX
    from brainstine.phase8_1_retrieval import PersistentBM25Index
    try:
        idx = PersistentBM25Index.load(idx_path, verify_sha256=True)
        res = idx.search(
            query,
            top_k=max(1, min(int(args.top_k), 15)),
            distinct_docs=bool(args.distinct_docs),
        )
    except FileNotFoundError as exc:
        _emit({"ok": False, "error_code": "INDEX_MISSING", "error": str(exc)}, exit_code=1)
        return
    except Exception as exc:
        _emit({"ok": False, "error_code": "RETRIEVAL_FAILED", "error": str(exc)}, exit_code=1)
        return

    _emit({
        "ok": True,
        "schema_version": "phase8_1_real_retrieval_v1",
        "index_path": str(idx_path.relative_to(REPO_ROOT)) if idx_path.is_relative_to(REPO_ROOT) else str(idx_path),
        "index_sha256": _sha256_file(idx_path),
        "index_metadata": {
            "unique_documents_indexed": idx.metadata.get("unique_documents_indexed", 0),
            "passages_indexed": len(idx.passages),
            "vocabulary_terms": len(idx.postings),
        },
        **res,
    }, exit_code=0)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Brainstine Phase 8.1 Real Inference/Eval/Retrieval Service")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_health = sub.add_parser("health")
    p_health.add_argument("--checkpoint", default=None)
    p_health.add_argument("--tokenizer", default=None)
    p_health.add_argument("--index", default=None)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--max-new-tokens", type=int, default=32)
    p_gen.add_argument("--temperature", type=float, default=0.7)
    p_gen.add_argument("--top-k", type=int, default=40)
    p_gen.add_argument("--seed", type=int, default=None)
    p_gen.add_argument("--checkpoint", default=None)
    p_gen.add_argument("--tokenizer", default=None)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--checkpoint", default=None)
    p_eval.add_argument("--tokenizer", default=None)
    p_eval.add_argument("--eval-jsonl", default=None)
    p_eval.add_argument("--generate-samples", type=int, default=5)

    p_ret = sub.add_parser("retrieve")
    p_ret.add_argument("--query", required=True)
    p_ret.add_argument("--top-k", type=int, default=5)
    p_ret.add_argument("--distinct-docs", action="store_true")
    p_ret.add_argument("--index", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "health":
        cmd_health(args)
    elif args.cmd == "generate":
        cmd_generate(args)
    elif args.cmd == "evaluate":
        cmd_evaluate(args)
    elif args.cmd == "retrieve":
        cmd_retrieve(args)


if __name__ == "__main__":
    main()
