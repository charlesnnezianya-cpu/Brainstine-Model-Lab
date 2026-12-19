"""Command-line interface for Brainstine's self-contained Internal Knowledge Engine.

Usage:
    python3 -m brainstine.knowledge_cli --help
    brainstine-knowledge --help
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from .knowledge import (
    ALLOWED_LICENSES,
    KnowledgeDatabase,
    KnowledgeEngine,
    KnowledgeRetriever,
    evaluate_retrieval,
    incremental_ingest_file,
    ingest_directory,
    ingest_file,
    resolve_knowledge_db_path,
)
from .task_router import construct_grounded_response, route_request
from .visual_capabilities import LOCAL_OPEN_SOURCE_VISUAL_MODELS, prepare_visual_instruction


def _cmd_init(args: argparse.Namespace) -> int:
    db_path = resolve_knowledge_db_path(args.db)
    with KnowledgeDatabase(db_path) as db:
        print(json.dumps({"status": "initialized", "stats": db.get_stats(), "integrity": db.check_integrity()}, indent=2))
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    target = Path(args.input)
    with KnowledgeDatabase(args.db) as db:
        if target.is_dir():
            report = ingest_directory(
                db,
                target,
                source_name=args.source_name,
                license=args.license,
                attribution=args.attribution,
                subject=args.subject,
                recursive=not args.no_recursive,
                skip_duplicates=not args.strict_duplicates,
                txt_mode=args.txt_mode,
            )
        else:
            ingest_fn = incremental_ingest_file if args.incremental else ingest_file
            report = ingest_fn(
                db,
                target,
                source_name=args.source_name,
                license=args.license,
                attribution=args.attribution,
                source_url=args.url,
                subject=args.subject,
                topic=args.topic,
                language=args.language,
                version=args.version,
                file_format=args.format,
                text_field=args.text_field,
                title_field=args.title_field,
                subject_field=args.subject_field,
                topic_field=args.topic_field,
                txt_mode=args.txt_mode,
                target_chunk_chars=args.chunk_size,
                overlap_chunk_chars=args.chunk_overlap,
                skip_duplicates=not args.strict_duplicates,
            )
        print(json.dumps(report, indent=2))
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    with KnowledgeDatabase(args.db) as db:
        retriever = KnowledgeRetriever(db)
        results = retriever.search(
            args.query,
            top_k=args.top_k,
            subject=args.subject,
            category_id=args.category,
            source_name=args.source_name,
            doc_ids=args.doc_id if args.doc_id else None,
            use_tfidf=not args.no_tfidf,
            include_neighbors=args.neighbors,
        )
        print(
            json.dumps(
                {
                    "query": args.query,
                    "use_tfidf": not args.no_tfidf,
                    "result_count": len(results),
                    "results": [r.to_dict() for r in results],
                },
                indent=2,
            )
        )
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    decision = route_request(args.question)
    with KnowledgeDatabase(args.db) as db:
        engine = KnowledgeEngine(db=db)
        if decision.task_type in ("image_generation", "image_understanding", "video_generation", "video_understanding"):
            mod = "video" if decision.task_type.startswith("video_") else "image"
            op = "understanding" if decision.task_type.endswith("_understanding") else "generation"
            plan = prepare_visual_instruction(args.question, modality=mod, operation=op, knowledge_engine=engine)
            print(json.dumps({"routing": decision.to_dict(), "visual_plan": plan.to_dict()}, indent=2))
            return 0
        ans = engine.answer(
            args.question,
            top_k=args.top_k or decision.retrieval_top_k,
            subject=args.subject,
            category_id=args.category,
            preferred_categories=None if (args.category or args.subject) else decision.target_categories,
            preferred_subjects=None if (args.category or args.subject) else decision.preferred_subjects,
            source_name=args.source_name,
            doc_ids=args.doc_id if args.doc_id else None,
            use_tfidf=not args.no_tfidf,
            use_model=False,
            include_neighbors=args.neighbors,
        )
        payload = ans.to_dict()
        payload["routing"] = decision.to_dict()
        if decision.task_type in ("mathematical", "comparison") or ans.evidence_status != "insufficient":
            payload["task_formatted_answer"] = construct_grounded_response(
                decision,
                ans.retrieved_evidence,
                ans.conflicts,
                ans.evidence_status,
                related_topics=ans.related_topics,
            )
        print(json.dumps(payload, indent=2))
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    with KnowledgeDatabase(args.db) as db:
        docs = db.list_documents(
            subject=args.subject,
            category_id=args.category,
            source_name=args.source_name,
            limit=args.limit,
            offset=args.offset,
        )
        print(
            json.dumps(
                {
                    "count": len(docs),
                    "documents": [d.to_dict(include_text=args.include_text) for d in docs],
                },
                indent=2,
            )
        )
    return 0


def _cmd_get(args: argparse.Namespace) -> int:
    with KnowledgeDatabase(args.db) as db:
        doc = db.get_document(args.doc_id)
        if doc is None:
            print(json.dumps({"error": f"Document {args.doc_id!r} not found."}), file=sys.stderr)
            return 1
        payload = doc.to_dict(include_text=True)
        if args.chunks:
            payload["chunks"] = [c.to_dict() for c in db.get_document_chunks(args.doc_id)]
        print(json.dumps(payload, indent=2))
    return 0


def _cmd_delete(args: argparse.Namespace) -> int:
    with KnowledgeDatabase(args.db) as db:
        deleted = db.delete_document(args.doc_id)
        print(json.dumps({"doc_id": args.doc_id, "deleted": deleted}, indent=2))
        return 0 if deleted else 1


def _cmd_stats(args: argparse.Namespace) -> int:
    with KnowledgeDatabase(args.db) as db:
        print(json.dumps(db.get_stats(), indent=2))
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    with KnowledgeDatabase(args.db) as db:
        report = db.check_integrity()
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1


def _cmd_rebuild_fts(args: argparse.Namespace) -> int:
    with KnowledgeDatabase(args.db) as db:
        rows = db.rebuild_fts_index()
        print(json.dumps({"rebuilt_fts_rows": rows, "integrity": db.check_integrity()}, indent=2))
    return 0


def _cmd_backup(args: argparse.Namespace) -> int:
    with KnowledgeDatabase(args.db) as db:
        manifest = db.backup(args.output)
        print(json.dumps(manifest, indent=2))
    return 0


def _cmd_restore(args: argparse.Namespace) -> int:
    report = KnowledgeDatabase.restore(
        backup_path=args.backup,
        dest_path=resolve_knowledge_db_path(args.db),
        verify_manifest=not args.skip_manifest,
    )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    labelled = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    if not isinstance(labelled, list):
        raise ValueError("Labelled queries JSON must be a list of query objects.")
    with KnowledgeDatabase(args.db) as db:
        retriever = KnowledgeRetriever(db)
        bm25_only = evaluate_retrieval(retriever, labelled, k=args.k, use_tfidf=False)
        bm25_tfidf = evaluate_retrieval(retriever, labelled, k=args.k, use_tfidf=True)
        print(json.dumps({"bm25_only": bm25_only, "bm25_plus_tfidf": bm25_tfidf}, indent=2))
    return 0


def _cmd_categories(args: argparse.Namespace) -> int:
    with KnowledgeDatabase(args.db) as db:
        cats = db.list_categories(include_counts=True)
        print(json.dumps({"count": len(cats), "categories": cats}, indent=2))
    return 0


def _cmd_add_category(args: argparse.Namespace) -> int:
    kws = [k.strip() for k in (args.keywords or "").split(",") if k.strip()]
    with KnowledgeDatabase(args.db) as db:
        cat = db.register_category(
            args.category_id,
            args.display_name,
            description=args.description,
            parent_category=args.parent,
            keywords=kws,
        )
        print(json.dumps({"status": "registered", "category": cat}, indent=2))
    return 0


def _cmd_entities(args: argparse.Namespace) -> int:
    with KnowledgeDatabase(args.db) as db:
        if args.name:
            print(json.dumps(db.get_entity_graph(args.name, limit=args.limit), indent=2))
        else:
            ents = db.get_entities(entity_type=args.entity_type, limit=args.limit)
            print(json.dumps({"count": len(ents), "entities": ents}, indent=2))
    return 0


def _cmd_related(args: argparse.Namespace) -> int:
    with KnowledgeDatabase(args.db) as db:
        rel = db.get_related_topics(args.topic, limit=args.limit)
        print(json.dumps({"topic": args.topic, "related_topics": rel}, indent=2))
    return 0


def _cmd_coverage(args: argparse.Namespace) -> int:
    expected = [t.strip() for t in args.expect_topic] if args.expect_topic else None
    with KnowledgeDatabase(args.db) as db:
        rep = db.get_knowledge_coverage_report(expected_topics=expected)
        print(json.dumps(rep, indent=2))
    return 0


def _cmd_route(args: argparse.Namespace) -> int:
    decision = route_request(args.request, has_context=args.has_context)
    print(json.dumps(decision.to_dict(), indent=2))
    return 0


def _cmd_visual_plan(args: argparse.Namespace) -> int:
    if args.list_models:
        print(json.dumps({"models": list(LOCAL_OPEN_SOURCE_VISUAL_MODELS)}, indent=2))
        return 0
    with KnowledgeDatabase(args.db) as db:
        engine = KnowledgeEngine(db=db)
        plan = prepare_visual_instruction(
            args.request,
            modality=args.modality,
            operation=args.operation,
            knowledge_engine=engine,
        )
        print(json.dumps(plan.to_dict(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brainstine-knowledge",
        description="Brainstine Internal Knowledge Engine — local SQLite FTS5/BM25 + TF-IDF CLI.",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Path to SQLite knowledge database (overrides BRAINSTINE_KNOWLEDGE_DB env var).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize and verify the SQLite knowledge database.")
    p_init.set_defaults(func=_cmd_init)

    p_ing = sub.add_parser("ingest", help="Import TXT, MD, JSON, JSONL, CSV, PDF file or directory.")
    p_ing.add_argument("--input", required=True, help="File or directory path to ingest.")
    p_ing.add_argument("--source-name", required=True, help="Short provenance identifier.")
    p_ing.add_argument("--license", required=True, help=f"Allowed: {', '.join(ALLOWED_LICENSES)}")
    p_ing.add_argument("--attribution", required=True, help="Required attribution notice.")
    p_ing.add_argument("--url", default=None, help="Source URL or file:// URI.")
    p_ing.add_argument("--subject", default=None, help="Explicit subject label (auto-classified if omitted).")
    p_ing.add_argument("--topic", default=None, help="Explicit topic label.")
    p_ing.add_argument("--language", default="en")
    p_ing.add_argument("--version", default="1.0")
    p_ing.add_argument("--format", default=None, help="Override inferred file format.")
    p_ing.add_argument("--text-field", default="text")
    p_ing.add_argument("--title-field", default="title")
    p_ing.add_argument("--subject-field", default="subject")
    p_ing.add_argument("--topic-field", default="topic")
    p_ing.add_argument("--txt-mode", default="document", choices=("document", "paragraphs", "lines"))
    p_ing.add_argument("--chunk-size", type=int, default=750)
    p_ing.add_argument("--chunk-overlap", type=int, default=120)
    p_ing.add_argument("--no-recursive", action="store_true")
    p_ing.add_argument("--incremental", action="store_true", help="Skip unchanged files by SHA-256 hash.")
    p_ing.add_argument("--strict-duplicates", action="store_true", help="Fail instead of skipping duplicates.")
    p_ing.set_defaults(func=_cmd_ingest)

    p_sch = sub.add_parser("search", help="Search the internal knowledge database using FTS5 BM25 + TF-IDF.")
    p_sch.add_argument("--query", required=True)
    p_sch.add_argument("--top-k", type=int, default=5)
    p_sch.add_argument("--subject", default=None)
    p_sch.add_argument("--category", default=None, help="Filter by canonical category_id.")
    p_sch.add_argument("--source-name", default=None)
    p_sch.add_argument("--doc-id", action="append", default=None, help="Restrict search to specific document ID(s).")
    p_sch.add_argument("--no-tfidf", action="store_true", help="Disable TF-IDF reranking (BM25 only).")
    p_sch.add_argument("--neighbors", action="store_true", help="Include neighboring chunk context.")
    p_sch.set_defaults(func=_cmd_search)

    p_ask = sub.add_parser("ask", help="Retrieve evidence and construct an honest grounded answer.")
    p_ask.add_argument("--question", required=True)
    p_ask.add_argument("--top-k", type=int, default=4)
    p_ask.add_argument("--subject", default=None)
    p_ask.add_argument("--category", default=None, help="Filter by canonical category_id.")
    p_ask.add_argument("--source-name", default=None)
    p_ask.add_argument("--doc-id", action="append", default=None, help="Restrict answer strictly to document ID(s).")
    p_ask.add_argument("--no-tfidf", action="store_true")
    p_ask.add_argument("--neighbors", action="store_true")
    p_ask.set_defaults(func=_cmd_ask)

    p_lst = sub.add_parser("list", help="List stored documents with metadata.")
    p_lst.add_argument("--subject", default=None)
    p_lst.add_argument("--category", default=None)
    p_lst.add_argument("--source-name", default=None)
    p_lst.add_argument("--limit", type=int, default=100)
    p_lst.add_argument("--offset", type=int, default=0)
    p_lst.add_argument("--include-text", action="store_true")
    p_lst.set_defaults(func=_cmd_list)

    p_get = sub.add_parser("get", help="Fetch a stored document by doc_id.")
    p_get.add_argument("doc_id")
    p_get.add_argument("--chunks", action="store_true")
    p_get.set_defaults(func=_cmd_get)

    p_del = sub.add_parser("delete", help="Delete a document and its indexed chunks.")
    p_del.add_argument("doc_id")
    p_del.set_defaults(func=_cmd_delete)

    p_st = sub.add_parser("stats", help="Show knowledge database statistics.")
    p_st.set_defaults(func=_cmd_stats)

    p_chk = sub.add_parser("check", help="Run SQLite integrity, foreign key, and FTS5 parity checks.")
    p_chk.set_defaults(func=_cmd_check)

    p_reb = sub.add_parser("rebuild-fts", help="Rebuild and optimize the FTS5 index from chunks.")
    p_reb.set_defaults(func=_cmd_rebuild_fts)

    p_bak = sub.add_parser("backup", help="Create a verified online SQLite backup with SHA-256 manifest.")
    p_bak.add_argument("--output", required=True)
    p_bak.set_defaults(func=_cmd_backup)

    p_res = sub.add_parser("restore", help="Verify and atomically restore a SQLite backup.")
    p_res.add_argument("--backup", required=True)
    p_res.add_argument("--skip-manifest", action="store_true")
    p_res.set_defaults(func=_cmd_restore)

    p_ev = sub.add_parser("eval", help="Measure BM25 vs BM25+TF-IDF Precision@K, Recall@K, and MRR.")
    p_ev.add_argument("--queries", required=True, help="Path to labelled queries JSON file.")
    p_ev.add_argument("--k", type=int, default=3)
    p_ev.set_defaults(func=_cmd_eval)

    p_cat = sub.add_parser("categories", help="List all registered extensible knowledge categories.")
    p_cat.set_defaults(func=_cmd_categories)

    p_acat = sub.add_parser("add-category", help="Dynamically register a new knowledge category.")
    p_acat.add_argument("--category-id", required=True)
    p_acat.add_argument("--display-name", required=True)
    p_acat.add_argument("--description", default="")
    p_acat.add_argument("--parent", default=None)
    p_acat.add_argument("--keywords", default="")
    p_acat.set_defaults(func=_cmd_add_category)

    p_ent = sub.add_parser("entities", help="List locally extracted entities or inspect an entity graph.")
    p_ent.add_argument("--name", default=None, help="Inspect documents & topics linked to a specific entity.")
    p_ent.add_argument("--entity-type", default=None)
    p_ent.add_argument("--limit", type=int, default=30)
    p_ent.set_defaults(func=_cmd_entities)

    p_rel = sub.add_parser("related", help="Discover related topics from the local concept graph.")
    p_rel.add_argument("--topic", required=True)
    p_rel.add_argument("--limit", type=int, default=10)
    p_rel.set_defaults(func=_cmd_related)

    p_cov = sub.add_parser("coverage", help="Report category coverage, missing topics, quality, freshness, and duplicates.")
    p_cov.add_argument("--expect-topic", action="append", default=None, help="Check whether a topic is covered.")
    p_cov.set_defaults(func=_cmd_coverage)

    p_rt = sub.add_parser("route", help="Classify a user request with Brainstine's internal task router.")
    p_rt.add_argument("--request", required=True)
    p_rt.add_argument("--has-context", action="store_true")
    p_rt.set_defaults(func=_cmd_route)

    p_vis = sub.add_parser("visual-plan", help="Prepare an image/video instruction plan (does not run generation).")
    p_vis.add_argument("--request", default="")
    p_vis.add_argument("--modality", default="image", choices=("image", "video"))
    p_vis.add_argument("--operation", default="generation", choices=("generation", "understanding"))
    p_vis.add_argument("--list-models", action="store_true")
    p_vis.set_defaults(func=_cmd_visual_plan)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
