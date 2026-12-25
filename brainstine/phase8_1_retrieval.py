"""Brainstine Model Lab — Phase 8.1 Persistent BM25 Document Retrieval Engine.

Replaces the Phase 8 hardcoded 3-document keyword-overlap demo with a real,
disk-persisted BM25 inverted index built from actual approved JSONL corpora.

Design invariants:
- Document boundaries are strictly preserved (never merges unrelated documents).
- Every indexed passage stores full provenance: doc_id, chunk_id, source,
  license, source_file, text_sha256, and char offsets.
- Saved indexes include a SHA-256 checksum for integrity verification on reload.
- Retrieved evidence is explicitly tagged as ``external_retrieved_knowledge``
  (distinct from ``model_parameter_knowledge``).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
    "will", "with", "what", "which", "who", "where", "when", "why", "how",
    "does", "do", "did", "can", "could", "should", "would", "this", "these",
    "those", "their", "there", "then", "than", "into", "about", "after", "before",
})


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenize_for_bm25(text: str, *, remove_stopwords: bool = True) -> List[str]:
    """Lowercase alphanumeric tokenization with optional stopword removal."""
    toks = TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        filtered = [t for t in toks if len(t) > 1 and t not in STOPWORDS]
        if filtered:
            return filtered
    return [t for t in toks if len(t) > 0]


@dataclass
class PassageRecord:
    """Single bounded passage belonging to exactly one source document."""

    passage_id: str
    doc_id: str
    chunk_index: int
    title: str
    source: str
    license: str
    source_file: str
    doc_sha256: str
    char_start: int
    char_end: int
    text: str
    token_count: int


def segment_document_into_passages(
    doc_id: str,
    text: str,
    *,
    title: str,
    source: str,
    license_name: str,
    source_file: str,
    max_words: int = 120,
    overlap_words: int = 20,
) -> List[PassageRecord]:
    """Split one document into overlapping word windows without crossing doc boundaries."""
    cleaned = " ".join(text.split())
    if not cleaned or len(cleaned) < 25:
        return []
    doc_sha = _sha256_text(cleaned)
    words = cleaned.split(" ")
    step = max(1, max_words - overlap_words)
    passages: List[PassageRecord] = []

    char_cursor = 0
    word_offsets: List[int] = []
    for w in words:
        word_offsets.append(char_cursor)
        char_cursor += len(w) + 1

    chunk_idx = 0
    for start in range(0, len(words), step):
        end = min(len(words), start + max_words)
        chunk_words = words[start:end]
        if len(chunk_words) < 6 and chunk_idx > 0:
            break
        chunk_text = " ".join(chunk_words)
        c_start = word_offsets[start]
        c_end = c_start + len(chunk_text)
        passages.append(
            PassageRecord(
                passage_id=f"{doc_id}::p{chunk_idx:03d}",
                doc_id=doc_id,
                chunk_index=chunk_idx,
                title=title or doc_id,
                source=source or "unknown",
                license=license_name or "unspecified",
                source_file=source_file,
                doc_sha256=doc_sha,
                char_start=c_start,
                char_end=c_end,
                text=chunk_text,
                token_count=len(chunk_words),
            )
        )
        chunk_idx += 1
        if end >= len(words):
            break
    return passages


def iter_jsonl_docs(path: Path, max_docs: Optional[int] = None) -> Iterable[Dict[str, Any]]:
    """Yield parsed JSON objects from a JSONL file safely."""
    count = 0
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            text = str(obj.get("text") or obj.get("content") or "").strip()
            if len(text) < 25:
                continue
            yield obj
            count += 1
            if max_docs is not None and count >= max_docs:
                return


class PersistentBM25Index:
    """Self-contained BM25 inverted index with JSON persistence and SHA-256 sidecar."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.passages: List[PassageRecord] = []
        self.doc_lengths: List[int] = []
        self.avgdl: float = 0.0
        self.postings: Dict[str, List[Tuple[int, int]]] = {}
        self.seen_doc_hashes: set[str] = set()
        self.metadata: Dict[str, Any] = {}

    def build_from_jsonl_sources(
        self,
        sources: Sequence[Dict[str, Any]],
        *,
        repo_root: Path,
        max_words_per_passage: int = 120,
        overlap_words: int = 20,
        max_passages_total: int = 6000,
    ) -> Dict[str, Any]:
        """Ingest approved JSONL files, deduplicate by content SHA-256, and index passages."""
        self.passages.clear()
        self.doc_lengths.clear()
        self.postings.clear()
        self.seen_doc_hashes.clear()

        source_stats: List[Dict[str, Any]] = []
        duplicates_skipped = 0
        docs_ingested = 0

        for src in sources:
            rel_path = str(src["path"])
            max_docs = src.get("max_docs")
            abs_path = repo_root / rel_path
            if not abs_path.is_file():
                source_stats.append({
                    "path": rel_path,
                    "exists": False,
                    "docs_ingested": 0,
                    "passages_added": 0,
                })
                continue

            src_docs = 0
            src_passages = 0
            src_dups = 0
            for idx, rec in enumerate(iter_jsonl_docs(abs_path, max_docs=max_docs)):
                if len(self.passages) >= max_passages_total:
                    break
                text = str(rec.get("text") or rec.get("content") or "").strip()
                norm_sha = _sha256_text(" ".join(text.lower().split()))
                if norm_sha in self.seen_doc_hashes:
                    duplicates_skipped += 1
                    src_dups += 1
                    continue
                self.seen_doc_hashes.add(norm_sha)

                doc_id = str(rec.get("doc_id") or rec.get("id") or f"{abs_path.stem}_{idx:05d}")
                title = str(rec.get("title") or rec.get("subject") or doc_id)
                source_name = str(rec.get("source") or src.get("source_label") or abs_path.stem)
                license_name = str(rec.get("license") or src.get("default_license") or "unknown")

                chunks = segment_document_into_passages(
                    doc_id=doc_id,
                    text=text,
                    title=title,
                    source=source_name,
                    license_name=license_name,
                    source_file=rel_path,
                    max_words=max_words_per_passage,
                    overlap_words=overlap_words,
                )
                remaining = max_passages_total - len(self.passages)
                chunks = chunks[:remaining]
                for p in chunks:
                    self._add_passage(p)
                    src_passages += 1
                if chunks:
                    docs_ingested += 1
                    src_docs += 1

            source_stats.append({
                "path": rel_path,
                "exists": True,
                "file_sha256": _sha256_file(abs_path),
                "docs_ingested": src_docs,
                "duplicates_skipped": src_dups,
                "passages_added": src_passages,
            })

        n = len(self.passages)
        self.avgdl = (sum(self.doc_lengths) / n) if n > 0 else 0.0
        self.metadata = {
            "schema_version": "phase8_1_bm25_index_v1",
            "built_at_utc": datetime.now(timezone.utc).isoformat(),
            "k1": self.k1,
            "b": self.b,
            "unique_documents_indexed": docs_ingested,
            "duplicates_skipped": duplicates_skipped,
            "passages_indexed": n,
            "vocabulary_terms": len(self.postings),
            "avg_passage_bm25_tokens": round(self.avgdl, 2),
            "sources": source_stats,
        }
        return self.metadata

    def _add_passage(self, passage: PassageRecord) -> None:
        p_idx = len(self.passages)
        self.passages.append(passage)
        tokens = tokenize_for_bm25(f"{passage.title} {passage.text}")
        self.doc_lengths.append(len(tokens))
        tf = Counter(tokens)
        for term, freq in tf.items():
            self.postings.setdefault(term, []).append((p_idx, freq))

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_score: float = 0.01,
        distinct_docs: bool = False,
    ) -> Dict[str, Any]:
        """Rank indexed passages using exact Okapi BM25 scoring."""
        q_clean = query.strip()
        if not q_clean:
            raise ValueError("Query must be non-empty.")
        q_terms = tokenize_for_bm25(q_clean)
        n_docs = len(self.passages)
        if n_docs == 0 or not q_terms:
            return {
                "query": q_clean,
                "query_terms": q_terms,
                "hits": [],
                "sufficient_evidence": False,
                "grounding_mode": "insufficient_evidence",
                "knowledge_source": "external_retrieval_index_bm25",
            }

        scores: Dict[int, float] = {}
        term_hits: Dict[int, List[str]] = {}
        for term in set(q_terms):
            plist = self.postings.get(term)
            if not plist:
                continue
            df = len(plist)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for p_idx, freq in plist:
                dl = self.doc_lengths[p_idx]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-9)))
                contrib = idf * ((freq * (self.k1 + 1.0)) / max(denom, 1e-9))
                scores[p_idx] = scores.get(p_idx, 0.0) + contrib
                term_hits.setdefault(p_idx, []).append(term)

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        hits: List[Dict[str, Any]] = []
        seen_docs: set[str] = set()
        for p_idx, sc in ranked:
            if sc < min_score:
                continue
            p = self.passages[p_idx]
            if distinct_docs and p.doc_id in seen_docs:
                continue
            seen_docs.add(p.doc_id)
            hits.append({
                "rank": len(hits) + 1,
                "score": round(sc, 4),
                "matched_terms": sorted(term_hits.get(p_idx, [])),
                "passage_id": p.passage_id,
                "doc_id": p.doc_id,
                "chunk_index": p.chunk_index,
                "title": p.title,
                "source": p.source,
                "license": p.license,
                "source_file": p.source_file,
                "doc_sha256": p.doc_sha256,
                "snippet": p.text[:480],
                "grounding_tag": "external_retrieved_document",
            })
            if len(hits) >= top_k:
                break

        sufficient = bool(hits) and hits[0]["score"] >= max(min_score, 1.5)
        return {
            "query": q_clean,
            "query_terms": q_terms,
            "total_passages_searched": n_docs,
            "hits": hits,
            "top_score": hits[0]["score"] if hits else 0.0,
            "sufficient_evidence": sufficient,
            "grounding_mode": "retrieved_external_document" if sufficient else "insufficient_evidence",
            "knowledge_source": "external_retrieval_index_bm25",
            "note": (
                "Retrieved passages come from external indexed CC0/open-license documents, "
                "NOT from neural model parameters."
            ),
        }

    def save(self, index_path: Path) -> Dict[str, Any]:
        """Persist index JSON and SHA-256 sidecar atomically."""
        index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": self.metadata,
            "k1": self.k1,
            "b": self.b,
            "avgdl": self.avgdl,
            "doc_lengths": self.doc_lengths,
            "passages": [asdict(p) for p in self.passages],
            "postings": {k: v for k, v in self.postings.items()},
        }
        tmp = index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        tmp.replace(index_path)
        sha = _sha256_file(index_path)
        index_path.with_name(index_path.name + ".sha256").write_text(
            f"{sha}  {index_path.name}\n", encoding="utf-8"
        )
        return {
            "index_path": str(index_path),
            "bytes": index_path.stat().st_size,
            "sha256": sha,
            "passages_indexed": len(self.passages),
            "vocabulary_terms": len(self.postings),
        }

    @classmethod
    def load(cls, index_path: Path, *, verify_sha256: bool = True) -> "PersistentBM25Index":
        """Load persisted index and verify SHA-256 sidecar when present."""
        if not index_path.is_file():
            raise FileNotFoundError(f"Retrieval index not found: {index_path}")
        sidecar = index_path.with_name(index_path.name + ".sha256")
        if verify_sha256 and sidecar.is_file():
            expected = sidecar.read_text(encoding="utf-8").strip().split()[0]
            actual = _sha256_file(index_path)
            if actual != expected:
                raise ValueError(
                    f"Retrieval index SHA-256 mismatch on {index_path}: {actual} != {expected}"
                )
        raw = json.loads(index_path.read_text(encoding="utf-8"))
        idx = cls(k1=float(raw.get("k1", 1.5)), b=float(raw.get("b", 0.75)))
        idx.metadata = dict(raw.get("metadata", {}))
        idx.avgdl = float(raw.get("avgdl", 0.0))
        idx.doc_lengths = [int(x) for x in raw.get("doc_lengths", [])]
        idx.passages = [PassageRecord(**p) for p in raw.get("passages", [])]
        idx.postings = {
            str(k): [(int(pi), int(tf)) for pi, tf in v]
            for k, v in raw.get("postings", {}).items()
        }
        return idx
