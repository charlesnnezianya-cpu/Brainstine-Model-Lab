"""Production inference engine and HTTP REST deployment server for Brainstine Model Lab.

Provides:
1. `BrainstineInferenceEngine`: Thread-safe, single-load inference engine with checkpoint integrity validation, configuration matching, and configurable text generation.
2. `BrainstineDeploymentServer`: Robust HTTP REST server (`http.server`) with /health, /readiness, /v1/models, /v1/generate, and /v1/chat endpoints.
3. Resource limits, input validation, structured JSON logging (without recording private prompt text), and CPU/GPU device support.
"""

from __future__ import annotations

from datetime import datetime, timezone
import http.server
import json
import logging
import socketserver
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .checkpoint import (
    load_model_from_checkpoint,
    validate_checkpoint_compatibility,
    verify_checkpoint_integrity,
)
from .config import BrainstineConfig
from .generation import GenerationConfig, generate_text, generate_tokens
from .instruction import (
    ConversationExample,
    ConversationTurn,
    format_conversation_inference_prompt,
)
from .instruction_trainer import generate_instruction_reply
from .model import BrainstineLM
from .tokenizer import BrainstineTokenizer, MIN_BYTE_FALLBACK_VOCAB_SIZE

logger = logging.getLogger("brainstine.deployment")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('{"time": "%(asctime)s", "level": "%(levelname)s", "message": "%(message)s"}'))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class InferenceEngineError(ValueError):
    """Raised when inference request or model loading fails."""


class BrainstineInferenceEngine:
    """Thread-safe single-load inference engine for deployed Brainstine models."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        tokenizer_path: Optional[Union[str, Path]] = None,
        device: Union[str, torch.device] = "cpu",
        max_prompt_chars: int = 8192,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.max_prompt_chars = int(max_prompt_chars)
        self.device = torch.device(device)
        self._lock = threading.Lock()
        self.load_time_utc = datetime.now(timezone.utc).isoformat()
        self.request_count = 0

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {self.checkpoint_path}")

        # 1. Verify integrity & compatibility
        self.integrity_report = verify_checkpoint_integrity(self.checkpoint_path)
        
        # 2. Load model once
        logger.info(f"Loading Brainstine model from checkpoint {self.checkpoint_path} onto device {self.device}...")
        self.model, self.checkpoint_dict = load_model_from_checkpoint(
            self.checkpoint_path,
            device=self.device,
        )
        self.model.eval()
        self.config = self.model.config

        # 3. Load tokenizer
        self.tokenizer = self._resolve_tokenizer(tokenizer_path)
        self.is_ready = True
        logger.info(
            f"Brainstine inference engine ready. Parameters: {self.model.num_parameters:,}, "
            f"Vocab: {self.tokenizer.vocab_size}, Step: {self.integrity_report.get('step', 0)}"
        )

    def _resolve_tokenizer(self, tokenizer_path: Optional[Union[str, Path]]) -> BrainstineTokenizer:
        target_vocab_size = self.config.vocab_size
        saved_tok_meta = self.checkpoint_dict.get("tokenizer_metadata") or {}
        expected_sha = saved_tok_meta.get("vocab_sha256")
        expected_sha_str = str(expected_sha).strip() if expected_sha else None

        if tokenizer_path is not None:
            explicit = Path(tokenizer_path)
            if not explicit.is_file():
                raise InferenceEngineError(f"Tokenizer file not found: {explicit}")
            tok = BrainstineTokenizer.load(explicit)
            if tok.vocab_size != target_vocab_size:
                raise InferenceEngineError(
                    f"Tokenizer vocab_size ({tok.vocab_size}) does not match checkpoint config ({target_vocab_size})."
                )
            if expected_sha_str and getattr(tok, "vocab_sha256", None) != expected_sha_str:
                raise InferenceEngineError(
                    f"Tokenizer vocab_sha256 ({getattr(tok, 'vocab_sha256', None)}) does not match checkpoint metadata ({expected_sha_str})."
                )
            return tok

        candidates = [
            self.checkpoint_path.parent / "tokenizer.json",
            self.checkpoint_path.parent / "tokenizer_v3.json",
            Path("data/corpus_phase10/tokenizer_v3.json"),
            Path("artifacts/checkpoints/tokenizer.json"),
            Path("artifacts/checkpoints/real_sft/tokenizer.json"),
        ]
        for cand in candidates:
            if cand.is_file():
                try:
                    tok = BrainstineTokenizer.load(cand)
                    if tok.vocab_size != target_vocab_size:
                        continue
                    if expected_sha_str and getattr(tok, "vocab_sha256", None) != expected_sha_str:
                        continue
                    return tok
                except Exception:
                    pass

        if expected_sha_str:
            raise InferenceEngineError(
                f"Checkpoint requires tokenizer with vocab_sha256={expected_sha_str}, "
                "but no matching tokenizer file was found. Pass tokenizer_path explicitly."
            )

        # Legacy unhashed test/pilot checkpoints only: recover tokenizer from CC0 corpus if present.
        pretrain_path = Path("data/pretraining/brainstine_general_cc0.jsonl")
        sft_path = Path("data/instruction/brainstine_sft_train_cc0.jsonl")
        texts: List[str] = []
        if pretrain_path.is_file():
            try:
                from .data_pipeline import iter_jsonl_records
                texts.extend(str(r.get("text", "")) for r in iter_jsonl_records(pretrain_path) if r.get("text"))
            except Exception:
                pass
        if sft_path.is_file():
            try:
                for line in sft_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        ex = json.loads(line)
                        for m in ex.get("messages", []):
                            if m.get("content"):
                                texts.append(m["content"])
            except Exception:
                pass

        if texts:
            tok = BrainstineTokenizer.train(
                texts,
                vocab_size=target_vocab_size,
                min_pair_freq=1,
                byte_fallback=(target_vocab_size >= MIN_BYTE_FALLBACK_VOCAB_SIZE),
            )
            try:
                save_path = self.checkpoint_path.parent / "tokenizer.json"
                tok.save(save_path)
            except Exception:
                pass
            return tok

        return BrainstineTokenizer(
            vocab_size=target_vocab_size,
            byte_fallback=(target_vocab_size >= MIN_BYTE_FALLBACK_VOCAB_SIZE),
        )

    def get_readiness_report(self) -> Dict[str, Any]:
        """Return operational readiness and checkpoint metadata report."""
        saved_tok_meta = self.checkpoint_dict.get("tokenizer_metadata") or {}
        return {
            "status": "ready" if self.is_ready else "uninitialized",
            "model_loaded": self.is_ready,
            "checkpoint_path": str(self.checkpoint_path),
            "device": str(self.device),
            "parameter_count": self.model.num_parameters,
            "vocab_size": self.tokenizer.vocab_size,
            "tokenizer_format_version": getattr(self.tokenizer, "format_version", None),
            "tokenizer_vocab_sha256": getattr(self.tokenizer, "vocab_sha256", None),
            "checkpoint_tokenizer_sha256": saved_tok_meta.get("vocab_sha256"),
            "max_context_length": self.config.context_length,
            "format_version": self.integrity_report.get("format_version", 2),
            "step": self.integrity_report.get("step", 0),
            "epoch": self.integrity_report.get("epoch", 0),
            "total_tokens_seen": self.integrity_report.get("total_tokens_seen", 0),
            "load_time_utc": self.load_time_utc,
            "request_count": self.request_count,
        }

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: Optional[float] = 0.9,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        no_repeat_ngram_size: Optional[int] = None,
        suppress_token_ids: Optional[Sequence[int]] = None,
        mode: str = "instruction",
    ) -> Dict[str, Any]:
        """Generate text completion ('raw') or instruction reply ('instruction') thread-safely."""
        if not isinstance(prompt, str):
            raise InferenceEngineError("Prompt must be a string.")
        if not prompt.strip():
            raise InferenceEngineError("Prompt cannot be empty or whitespace-only.")
        if len(prompt) > self.max_prompt_chars:
            raise InferenceEngineError(
                f"Prompt length ({len(prompt)}) exceeds maximum allowed limit ({self.max_prompt_chars})."
            )
        if max_new_tokens < 1 or max_new_tokens > self.config.context_length:
            raise InferenceEngineError(
                f"max_new_tokens must be between 1 and {self.config.context_length}, got {max_new_tokens}."
            )
        if temperature < 0.0:
            raise InferenceEngineError("Temperature must be >= 0.0.")
        if mode not in ("instruction", "raw"):
            raise InferenceEngineError(f"Unsupported generation mode {mode!r}; expected 'instruction' or 'raw'.")

        with self._lock:
            self.request_count += 1
            t0 = time.perf_counter()
            try:
                if mode == "raw":
                    prompt_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
                    max_prompt_len = max(1, self.config.context_length - 1)
                    if len(prompt_ids) > max_prompt_len:
                        prompt_ids = [self.tokenizer.bos_token_id] + prompt_ids[-(max_prompt_len - 1) :]
                    input_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=self.device)
                    suppress = (
                        tuple(int(t) for t in suppress_token_ids)
                        if suppress_token_ids is not None
                        else tuple(
                            t
                            for t in (
                                self.tokenizer.pad_token_id,
                                self.tokenizer.unk_token_id,
                                self.tokenizer.bos_token_id,
                            )
                            if t is not None
                        )
                    )
                    exempt_ws = (
                        self.tokenizer.whitespace_structure_token_ids()
                        if hasattr(self.tokenizer, "whitespace_structure_token_ids")
                        else None
                    )
                    out_ids = generate_tokens(
                        model=self.model,
                        input_ids=input_tensor,
                        max_new_tokens=int(max_new_tokens),
                        temperature=float(temperature),
                        top_k=int(top_k) if top_k is not None else None,
                        top_p=float(top_p) if top_p is not None else None,
                        repetition_penalty=float(repetition_penalty),
                        frequency_penalty=float(frequency_penalty),
                        presence_penalty=float(presence_penalty),
                        exempt_repetition_token_ids=exempt_ws,
                        no_repeat_ngram_size=int(no_repeat_ngram_size) if no_repeat_ngram_size else None,
                        suppress_token_ids=suppress,
                        do_sample=(temperature > 0.0),
                        eos_token_id=self.tokenizer.eos_token_id,
                        stop_on_eos=True,
                    )
                    new_ids = out_ids.tolist()[len(prompt_ids) :]
                    stopped_on_eos = bool(new_ids and new_ids[-1] == self.tokenizer.eos_token_id)
                    raw_cont = self.tokenizer.decode(new_ids, skip_special_tokens=False)
                    completion_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
                    reply_info = {
                        "prompt_text": prompt,
                        "prompt_tokens": len(prompt_ids),
                        "generated_token_ids": new_ids,
                        "raw_continuation": raw_cont,
                        "reply": completion_text,
                        "stopped_on_eos": stopped_on_eos,
                        "stopped_on_turn_marker": False,
                    }
                else:
                    messages = []
                    if system_prompt:
                        messages.append({"role": "system", "content": system_prompt})
                    messages.append({"role": "user", "content": prompt})

                    reply_info = generate_instruction_reply(
                        model=self.model,
                        tokenizer=self.tokenizer,
                        messages=messages,
                        max_new_tokens=int(max_new_tokens),
                        temperature=float(temperature),
                        top_k=int(top_k) if top_k is not None else None,
                        top_p=float(top_p) if top_p is not None else None,
                        repetition_penalty=float(repetition_penalty),
                        frequency_penalty=float(frequency_penalty),
                        presence_penalty=float(presence_penalty),
                        no_repeat_ngram_size=int(no_repeat_ngram_size) if no_repeat_ngram_size else None,
                        suppress_token_ids=suppress_token_ids,
                        do_sample=(temperature > 0.0),
                    )

                completion_text = reply_info["reply"]
                generated_token_ids = reply_info.get("generated_token_ids", [])
                tokens_generated = len(generated_token_ids)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                logger.info(
                    f"Generated request #{self.request_count} ({mode}): tokens_generated={tokens_generated}, "
                    f"latency_ms={latency_ms}"
                )

                return {
                    "status": "success",
                    "mode": mode,
                    "prompt": prompt,
                    "system_prompt": system_prompt,
                    "formatted_prompt": reply_info.get("prompt_text", prompt),
                    "text": completion_text,
                    "reply": completion_text,
                    "raw_continuation": reply_info.get("raw_continuation", ""),
                    "tokens_input": reply_info.get("prompt_tokens", 0),
                    "tokens_generated": tokens_generated,
                    "generated_token_ids": generated_token_ids,
                    "total_tokens": reply_info.get("prompt_tokens", 0) + tokens_generated,
                    "stopped_on_eos": reply_info.get("stopped_on_eos", False),
                    "stopped_on_turn_marker": reply_info.get("stopped_on_turn_marker", False),
                    "latency_ms": latency_ms,
                    "generation_config": {
                        "mode": mode,
                        "max_new_tokens": max_new_tokens,
                        "temperature": temperature,
                        "top_k": top_k,
                        "top_p": top_p,
                        "repetition_penalty": repetition_penalty,
                        "frequency_penalty": frequency_penalty,
                        "presence_penalty": presence_penalty,
                        "no_repeat_ngram_size": no_repeat_ngram_size,
                    },
                }
            except Exception as exc:
                logger.error(f"Inference generation failed: {exc}")
                raise InferenceEngineError(f"Generation failed: {exc}") from exc


class BrainstineAPIHandler(http.server.BaseHTTPRequestHandler):
    """HTTP request handler for Brainstine REST deployment server."""

    engine: Optional[BrainstineInferenceEngine] = None
    knowledge_engine: Optional[Any] = None

    def log_message(self, format: str, *args: Any) -> None:
        """Override to use structured operational logging without exposing private prompts."""
        logger.info(f"HTTP {self.command} {self.path} - status={args[1] if len(args) > 1 else 'unknown'}")

    def _send_json(self, status_code: int, data: Dict[str, Any]) -> None:
        payload = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length <= 0:
            self._send_json(400, {"error": "Missing or empty request body."})
            return None
        if content_length > 2097152:  # 2MB limit
            self._send_json(413, {"error": "Request body exceeds maximum allowed size (2MB)."})
            return None
        try:
            body_bytes = self.rfile.read(content_length)
            body = json.loads(body_bytes.decode("utf-8"))
            if not isinstance(body, dict):
                self._send_json(400, {"error": "Request JSON body must be an object."})
                return None
            return body
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON payload: {exc}"})
            return None

    def do_GET(self) -> None:
        parsed_path = self.path.split("?")[0]
        if parsed_path == "/health":
            self._send_json(200, {
                "status": "healthy",
                "service": "brainstine-model-lab",
                "version": "0.6.0",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            })
        elif parsed_path == "/readiness":
            if self.engine is None or not self.engine.is_ready:
                self._send_json(503, {
                    "status": "uninitialized",
                    "model_loaded": False,
                    "error": "Inference engine is not initialized or model checkpoint is missing.",
                })
            else:
                report = self.engine.get_readiness_report()
                report["knowledge_engine_attached"] = self.knowledge_engine is not None
                self._send_json(200, report)
        elif parsed_path in ("/v1/models", "/v1/model/info"):
            if self.engine is None or not self.engine.is_ready:
                self._send_json(503, {"error": "Model not loaded."})
            else:
                self._send_json(200, {
                    "model_name": "brainstine-decoder-lm",
                    "version": "0.6.0",
                    "parameter_count": self.engine.model.num_parameters,
                    "config": self.engine.config.to_dict(),
                    "tokenizer_metadata": {
                        "vocab_size": self.engine.tokenizer.vocab_size,
                        "byte_fallback": self.engine.tokenizer.byte_fallback,
                    },
                    "checkpoint_report": self.engine.integrity_report,
                })
        elif parsed_path == "/v1/knowledge/health":
            if self.knowledge_engine is None:
                self._send_json(503, {"ok": False, "error": "Knowledge engine is not attached."})
            else:
                rep = self.knowledge_engine.db.check_integrity()
                self._send_json(200 if rep["ok"] else 500, rep)
        elif parsed_path == "/v1/knowledge/stats":
            if self.knowledge_engine is None:
                self._send_json(503, {"error": "Knowledge engine is not attached."})
            else:
                self._send_json(200, self.knowledge_engine.db.get_stats())
        elif parsed_path == "/v1/knowledge/documents":
            if self.knowledge_engine is None:
                self._send_json(503, {"error": "Knowledge engine is not attached."})
            else:
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                subject = qs.get("subject", [None])[0]
                category_id = qs.get("category_id", [None])[0]
                source_name = qs.get("source_name", [None])[0]
                limit = int(qs.get("limit", [100])[0])
                docs = self.knowledge_engine.db.list_documents(
                    subject=subject, category_id=category_id, source_name=source_name, limit=limit
                )
                self._send_json(200, {
                    "count": len(docs),
                    "documents": [d.to_dict(include_text=False) for d in docs],
                })
        elif parsed_path == "/v1/knowledge/categories":
            if self.knowledge_engine is None:
                self._send_json(503, {"error": "Knowledge engine is not attached."})
            else:
                cats = self.knowledge_engine.db.list_categories(include_counts=True)
                self._send_json(200, {"count": len(cats), "categories": cats})
        elif parsed_path == "/v1/knowledge/coverage":
            if self.knowledge_engine is None:
                self._send_json(503, {"error": "Knowledge engine is not attached."})
            else:
                self._send_json(200, self.knowledge_engine.db.get_knowledge_coverage_report())
        elif parsed_path == "/v1/knowledge/entities":
            if self.knowledge_engine is None:
                self._send_json(503, {"error": "Knowledge engine is not attached."})
            else:
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                name = qs.get("name", [None])[0]
                limit = int(qs.get("limit", [30])[0])
                if name:
                    self._send_json(200, self.knowledge_engine.db.get_entity_graph(name, limit=limit))
                else:
                    ents = self.knowledge_engine.db.get_entities(entity_type=qs.get("type", [None])[0], limit=limit)
                    self._send_json(200, {"count": len(ents), "entities": ents})
        elif parsed_path == "/v1/knowledge/related":
            if self.knowledge_engine is None:
                self._send_json(503, {"error": "Knowledge engine is not attached."})
            else:
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                topic = (qs.get("topic", [""])[0] or "").strip()
                if not topic:
                    self._send_json(400, {"error": "Missing 'topic' query parameter."})
                else:
                    limit = int(qs.get("limit", [10])[0])
                    rel = self.knowledge_engine.db.get_related_topics(topic, limit=limit)
                    self._send_json(200, {"topic": topic, "related_topics": rel})
        elif parsed_path == "/v1/visual/models":
            from .visual_capabilities import LOCAL_OPEN_SOURCE_VISUAL_MODELS
            self._send_json(200, {"models": list(LOCAL_OPEN_SOURCE_VISUAL_MODELS)})
        else:
            self._send_json(404, {"error": f"Endpoint not found: {parsed_path!r}"})

    def do_DELETE(self) -> None:
        parsed_path = self.path.split("?")[0]
        if parsed_path.startswith("/v1/knowledge/documents/"):
            if self.knowledge_engine is None:
                self._send_json(503, {"error": "Knowledge engine is not attached."})
                return
            doc_id = parsed_path[len("/v1/knowledge/documents/"):].strip()
            if not doc_id:
                self._send_json(400, {"error": "Missing doc_id."})
                return
            deleted = self.knowledge_engine.db.delete_document(doc_id)
            self._send_json(200 if deleted else 404, {"doc_id": doc_id, "deleted": deleted})
        else:
            self._send_json(404, {"error": f"Endpoint not found: {parsed_path!r}"})

    def do_POST(self) -> None:
        parsed_path = self.path.split("?")[0]

        # General-purpose task routing & visual planning (no external APIs)
        if parsed_path in ("/v1/route", "/v1/visual/plan"):
            body = self._read_json_body()
            if body is None:
                return
            try:
                if parsed_path == "/v1/route":
                    from .task_router import route_request
                    req_text = str(body.get("request") or body.get("prompt") or "").strip()
                    if not req_text:
                        self._send_json(400, {"error": "Missing or empty 'request'."})
                        return
                    dec = route_request(req_text, has_context=bool(body.get("has_context", False)))
                    self._send_json(200, dec.to_dict())
                else:
                    from .visual_capabilities import prepare_visual_instruction
                    req_text = str(body.get("request") or body.get("prompt") or "").strip()
                    if not req_text:
                        self._send_json(400, {"error": "Missing or empty 'request'."})
                        return
                    plan = prepare_visual_instruction(
                        req_text,
                        modality=str(body.get("modality", "image")),
                        operation=str(body.get("operation", "generation")),
                        knowledge_engine=self.knowledge_engine,
                    )
                    self._send_json(200, plan.to_dict())
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        # Internal Knowledge Engine endpoints (independent of external APIs)
        if parsed_path in ("/v1/knowledge/search", "/v1/knowledge/ask", "/v1/knowledge/ingest"):
            if self.knowledge_engine is None:
                self._send_json(503, {"error": "Knowledge engine is not attached."})
                return
            body = self._read_json_body()
            if body is None:
                return
            try:
                if parsed_path == "/v1/knowledge/search":
                    from .task_router import route_request
                    query = str(body.get("query", "")).strip()
                    if not query:
                        self._send_json(400, {"error": "Missing or empty 'query'."})
                        return
                    dec = route_request(query)
                    explicit_cat = body.get("category_id")
                    explicit_cats = body.get("category_ids")
                    explicit_subj = body.get("subject")
                    hits = self.knowledge_engine.retrieve(
                        query,
                        top_k=int(body.get("top_k", 5)),
                        subject=explicit_subj,
                        category_id=explicit_cat,
                        category_ids=explicit_cats,
                        preferred_categories=None if (explicit_cat or explicit_cats or explicit_subj) else dec.target_categories,
                        preferred_subjects=None if (explicit_cat or explicit_cats or explicit_subj) else dec.preferred_subjects,
                        source_name=body.get("source_name"),
                        doc_ids=body.get("doc_ids"),
                        use_tfidf=bool(body.get("use_tfidf", True)),
                        include_neighbors=bool(body.get("include_neighbors", False)),
                    )
                    self._send_json(200, {
                        "query": query,
                        "result_count": len(hits),
                        "routing": dec.to_dict(),
                        "results": [h.to_dict() for h in hits],
                    })
                elif parsed_path == "/v1/knowledge/ask":
                    from .task_router import route_request
                    question = str(body.get("question") or body.get("prompt") or "").strip()
                    if not question:
                        self._send_json(400, {"error": "Missing or empty 'question'."})
                        return
                    dec = route_request(question)
                    explicit_cat = body.get("category_id")
                    explicit_cats = body.get("category_ids")
                    explicit_subj = body.get("subject")
                    ans = self.knowledge_engine.answer(
                        question,
                        top_k=int(body.get("top_k", max(4, dec.retrieval_top_k))),
                        subject=explicit_subj,
                        category_id=explicit_cat,
                        category_ids=explicit_cats,
                        preferred_categories=None if (explicit_cat or explicit_cats or explicit_subj) else dec.target_categories,
                        preferred_subjects=None if (explicit_cat or explicit_cats or explicit_subj) else dec.preferred_subjects,
                        source_name=body.get("source_name"),
                        doc_ids=body.get("doc_ids"),
                        use_tfidf=bool(body.get("use_tfidf", True)),
                        use_model=bool(body.get("use_model", True)),
                        include_neighbors=bool(body.get("include_neighbors", False)),
                    )
                    payload = ans.to_dict()
                    payload["routing"] = dec.to_dict()
                    self._send_json(200, payload)
                else:
                    text = str(body.get("text", ""))
                    source_name = str(body.get("source_name", "user_upload")).strip()
                    lic = str(body.get("license", "")).strip()
                    attribution = str(body.get("attribution", "")).strip()
                    doc, status = self.knowledge_engine.db.add_document(
                        text,
                        title=str(body.get("title", "")),
                        source_name=source_name,
                        license=lic,
                        attribution=attribution,
                        source_url=str(body.get("source_url", "file://api-ingest")),
                        subject=body.get("subject"),
                        category_id=body.get("category_id"),
                        topic=body.get("topic"),
                        author_publisher=str(body.get("author_publisher", "")),
                        publication_date=str(body.get("publication_date", "")),
                        skip_duplicates=bool(body.get("skip_duplicates", True)),
                    )
                    self._send_json(201 if status == "added" else 200, {
                        "status": status,
                        "document": doc.to_dict(include_text=False) if doc else None,
                    })
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if parsed_path not in ("/v1/generate", "/generate", "/v1/chat", "/chat"):
            self._send_json(404, {"error": f"Endpoint not found: {parsed_path!r}"})
            return

        if self.engine is None or not self.engine.is_ready:
            self._send_json(503, {"error": "Inference engine is not ready or model is not loaded."})
            return

        body = self._read_json_body()
        if body is None:
            return

        prompt = body.get("prompt")
        messages = body.get("messages")

        if not prompt and messages and isinstance(messages, list):
            # Extract last user message or format chat messages
            user_texts = [m.get("content", "") for m in messages if isinstance(m, dict) and m.get("role") == "user"]
            if user_texts:
                prompt = user_texts[-1]

        if not prompt or not isinstance(prompt, str) or not prompt.strip():
            self._send_json(400, {"error": "Missing or invalid 'prompt' (or 'messages') in request body."})
            return

        system_prompt = body.get("system_prompt")
        max_new_tokens = int(body.get("max_new_tokens", 64))
        temperature = float(body.get("temperature", 0.7))
        top_k = int(body.get("top_k", 40))
        top_p = float(body.get("top_p", 0.9)) if body.get("top_p") is not None else 0.9
        repetition_penalty = float(body.get("repetition_penalty", 1.0))
        frequency_penalty = float(body.get("frequency_penalty", 0.0))
        presence_penalty = float(body.get("presence_penalty", 0.0))
        no_repeat_ngram_size = int(body["no_repeat_ngram_size"]) if body.get("no_repeat_ngram_size") is not None else None
        mode = str(body.get("mode", "instruction"))

        try:
            result = self.engine.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                mode=mode,
            )
            if parsed_path in ("/v1/chat", "/chat"):
                result["reply"] = result["text"]
            self._send_json(200, result)
        except InferenceEngineError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            logger.error(f"Internal server error during generation: {exc}")
            self._send_json(500, {"error": f"Internal server error: {exc}"})


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """Thread-safe multi-threaded HTTP server for concurrent Brainstine inference requests."""
    daemon_threads = True
    allow_reuse_address = True


BrainstineDeploymentServer = ThreadingHTTPServer


def run_deployment_server(
    checkpoint_path: Union[str, Path],
    tokenizer_path: Optional[Union[str, Path]] = None,
    host: str = "127.0.0.1",
    port: int = 3000,
    device: Union[str, torch.device] = "cpu",
    knowledge_db_path: Optional[Union[str, Path]] = None,
) -> ThreadingHTTPServer:
    """Initialize the inference engine (and local Knowledge Engine) and start the REST server."""
    from .knowledge import KnowledgeEngine, resolve_knowledge_db_path

    engine = BrainstineInferenceEngine(
        checkpoint_path=checkpoint_path,
        tokenizer_path=tokenizer_path,
        device=device,
    )
    resolved_kb_path = resolve_knowledge_db_path(knowledge_db_path)
    knowledge_engine = KnowledgeEngine(db_path=resolved_kb_path)
    knowledge_engine.attach_model(engine.model, engine.tokenizer)

    BrainstineAPIHandler.engine = engine
    BrainstineAPIHandler.knowledge_engine = knowledge_engine

    server = ThreadingHTTPServer((host, port), BrainstineAPIHandler)
    logger.info(
        f"Brainstine deployment server listening on http://{host}:{port} "
        f"(device={device}, knowledge_db={resolved_kb_path})"
    )
    return server
