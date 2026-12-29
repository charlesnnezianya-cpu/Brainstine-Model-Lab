"""Command-line interface for Brainstine Phase 3 dataset preparation.

Usage:
    python -m brainstine.cli --help
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import List, Optional, Sequence

from .data_pipeline import (
    ALLOWED_LICENSES,
    ALLOWED_SOURCE_TYPES,
    CleaningConfig,
    DatasetRegistry,
    DatasetSource,
    DeduplicationConfig,
    build_shards_from_doc_jsonl,
    clean_corpus_stream,
    deduplicate_corpus_stream,
    download_file_resumable,
    encode_jsonl_to_jsonl,
    evaluate_dataset_quality,
    import_dataset_file,
    iter_jsonl_records,
    save_quality_report,
)
from .dataset import validate_dataset_dir
from .tokenizer import BrainstineTokenizer


def _cmd_register(args: argparse.Namespace) -> int:
    reg_path = Path(args.registry)
    registry = DatasetRegistry.load(reg_path) if reg_path.is_file() else DatasetRegistry()
    source = DatasetSource(
        name=args.name,
        source_url=args.url,
        license=args.license,
        attribution=args.attribution,
        language=args.language,
        download_date=args.download_date or datetime.now(timezone.utc).date().isoformat(),
        version=args.version,
        usage_restrictions=args.restrictions,
        source_type=args.source_type,
        local_path=args.local_path,
    )
    registry.register(source, overwrite=args.overwrite)
    registry.save(reg_path)
    print(json.dumps({"registered": source.name, "registry": str(reg_path)}, indent=2))
    return 0


def _cmd_import(args: argparse.Namespace) -> int:
    registry = DatasetRegistry.load(args.registry)
    source = registry.get(args.source)
    input_path = args.input
    if args.download_url:
        dest = Path(args.download_dest or f"./data/raw/{source.name}")
        input_path = str(
            download_file_resumable(
                args.download_url,
                dest,
                expected_sha256=args.expected_sha256,
            )
        )
    if not input_path:
        raise ValueError("Provide --input or --download-url.")

    stats = import_dataset_file(
        input_path=input_path,
        output_jsonl=args.output,
        source=source,
        file_format=args.format,
        text_field=args.text_field,
        txt_mode=args.txt_mode,
    )
    print(json.dumps(stats.to_dict(), indent=2))
    return 0


def _cmd_clean(args: argparse.Namespace) -> int:
    cfg = CleaningConfig(
        strip_html=not args.keep_html,
        collapse_whitespace=not args.keep_whitespace,
        preserve_indentation=not args.strip_indentation,
        dedup_paragraphs=not args.keep_dup_paragraphs,
        min_chars=args.min_chars,
    )
    stats = clean_corpus_stream(args.input, args.output, config=cfg)
    print(json.dumps(stats.to_dict(), indent=2))
    return 0


def _cmd_dedup(args: argparse.Namespace) -> int:
    cfg = DeduplicationConfig(
        enable_exact=not args.no_exact,
        enable_near=not args.no_near,
        shingle_size=args.shingle_size,
        num_perm=args.num_perm,
        num_bands=args.num_bands,
        jaccard_threshold=args.threshold,
    )
    stats = deduplicate_corpus_stream(args.input, args.output, config=cfg)
    print(json.dumps(stats.to_dict(), indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    tokenizer = BrainstineTokenizer.load(args.tokenizer) if args.tokenizer else None
    report = evaluate_dataset_quality(args.input, tokenizer=tokenizer)
    json_path, md_path = save_quality_report(report, args.output_dir, stem=args.stem)
    print(json.dumps({"json_report": str(json_path), "markdown_report": str(md_path), "document_count": report["document_count"]}, indent=2))
    return 0


def _cmd_train_tokenizer(args: argparse.Namespace) -> int:
    texts = (str(rec.get("text", "")) for rec in iter_jsonl_records(args.input))
    tok = BrainstineTokenizer.train(
        texts=texts,
        vocab_size=args.vocab_size,
        min_pair_freq=args.min_pair_freq,
        byte_fallback=None if not args.no_byte_fallback else False,
    )
    out = tok.save(args.output)
    print(
        json.dumps(
            {
                "tokenizer_path": str(out),
                "vocab_size": tok.vocab_size,
                "byte_fallback": tok.byte_fallback,
                "merges": len(tok.merges),
            },
            indent=2,
        )
    )
    return 0


def _cmd_encode(args: argparse.Namespace) -> int:
    tokenizer = BrainstineTokenizer.load(args.tokenizer)
    stats = encode_jsonl_to_jsonl(
        input_jsonl=args.input,
        output_jsonl=args.output,
        tokenizer=tokenizer,
        add_bos=not args.no_bos,
        add_eos=not args.no_eos,
    )
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_build_shards(args: argparse.Namespace) -> int:
    tokenizer = BrainstineTokenizer.load(args.tokenizer)
    registry = DatasetRegistry.load(args.registry) if args.registry else None
    info = build_shards_from_doc_jsonl(
        input_jsonl=args.input,
        tokenizer=tokenizer,
        output_dir=args.output_dir,
        tokens_per_shard=args.tokens_per_shard,
        val_fraction=args.val_fraction,
        seed=args.seed,
        registry=registry,
    )
    print(json.dumps(info, indent=2))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    report = validate_dataset_dir(
        dataset_dir=args.dataset_dir,
        expected_vocab_size=args.expected_vocab_size,
        verify_checksums=not args.skip_checksums,
        verify_token_bounds=not args.skip_token_bounds,
    )
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brainstine-data",
        description="LIGHTNING (formerly Brainstine Model Lab) — independent dataset pipeline CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_reg = sub.add_parser("register", help="Register a licensed dataset source.")
    p_reg.add_argument("--registry", required=True)
    p_reg.add_argument("--name", required=True)
    p_reg.add_argument("--url", required=True)
    p_reg.add_argument("--license", required=True, help=f"Allowed: {', '.join(ALLOWED_LICENSES)}")
    p_reg.add_argument("--attribution", required=True)
    p_reg.add_argument("--language", default="en")
    p_reg.add_argument("--version", default="1.0")
    p_reg.add_argument("--download-date", default=None)
    p_reg.add_argument("--restrictions", default="None beyond license terms.")
    p_reg.add_argument("--source-type", default="user_provided", choices=ALLOWED_SOURCE_TYPES)
    p_reg.add_argument("--local-path", default=None)
    p_reg.add_argument("--overwrite", action="store_true")
    p_reg.set_defaults(func=_cmd_register)

    p_imp = sub.add_parser("import", help="Stream-import TXT/JSON/JSONL/CSV for a registered source.")
    p_imp.add_argument("--registry", required=True)
    p_imp.add_argument("--source", required=True)
    p_imp.add_argument("--input", default=None)
    p_imp.add_argument("--download-url", default=None)
    p_imp.add_argument("--download-dest", default=None)
    p_imp.add_argument("--expected-sha256", default=None)
    p_imp.add_argument("--output", required=True)
    p_imp.add_argument("--format", default=None)
    p_imp.add_argument("--text-field", default="text")
    p_imp.add_argument("--txt-mode", default="paragraphs", choices=("paragraphs", "lines", "document"))
    p_imp.set_defaults(func=_cmd_import)

    p_cln = sub.add_parser("clean", help="Clean a JSONL corpus while preserving math/code symbols.")
    p_cln.add_argument("--input", required=True)
    p_cln.add_argument("--output", required=True)
    p_cln.add_argument("--min-chars", type=int, default=10)
    p_cln.add_argument("--keep-html", action="store_true")
    p_cln.add_argument("--keep-whitespace", action="store_true")
    p_cln.add_argument("--strip-indentation", action="store_true")
    p_cln.add_argument("--keep-dup-paragraphs", action="store_true")
    p_cln.set_defaults(func=_cmd_clean)

    p_dup = sub.add_parser("dedup", help="Remove exact and near-duplicate documents.")
    p_dup.add_argument("--input", required=True)
    p_dup.add_argument("--output", required=True)
    p_dup.add_argument("--no-exact", action="store_true")
    p_dup.add_argument("--no-near", action="store_true")
    p_dup.add_argument("--shingle-size", type=int, default=5)
    p_dup.add_argument("--num-perm", type=int, default=64)
    p_dup.add_argument("--num-bands", type=int, default=16)
    p_dup.add_argument("--threshold", type=float, default=0.85)
    p_dup.set_defaults(func=_cmd_dedup)

    p_eval = sub.add_parser("evaluate", help="Generate JSON and Markdown dataset quality reports.")
    p_eval.add_argument("--input", required=True)
    p_eval.add_argument("--output-dir", required=True)
    p_eval.add_argument("--tokenizer", default=None)
    p_eval.add_argument("--stem", default="quality_report")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_tok = sub.add_parser("train-tokenizer", help="Train Brainstine BPE tokenizer on JSONL corpus.")
    p_tok.add_argument("--input", required=True)
    p_tok.add_argument("--output", required=True)
    p_tok.add_argument("--vocab-size", type=int, default=4096)
    p_tok.add_argument("--min-pair-freq", type=int, default=2)
    p_tok.add_argument("--no-byte-fallback", action="store_true")
    p_tok.set_defaults(func=_cmd_train_tokenizer)

    p_enc = sub.add_parser("encode", help="Stream-encode JSONL corpus into token IDs.")
    p_enc.add_argument("--input", required=True)
    p_enc.add_argument("--output", required=True)
    p_enc.add_argument("--tokenizer", required=True)
    p_enc.add_argument("--no-bos", action="store_true")
    p_enc.add_argument("--no-eos", action="store_true")
    p_enc.set_defaults(func=_cmd_encode)

    p_shd = sub.add_parser("build-shards", help="Split documents and write binary shards + manifests.")
    p_shd.add_argument("--input", required=True)
    p_shd.add_argument("--tokenizer", required=True)
    p_shd.add_argument("--output-dir", required=True)
    p_shd.add_argument("--registry", default=None)
    p_shd.add_argument("--tokens-per-shard", type=int, default=100_000)
    p_shd.add_argument("--val-fraction", type=float, default=0.1)
    p_shd.add_argument("--seed", type=int, default=42)
    p_shd.set_defaults(func=_cmd_build_shards)

    p_val = sub.add_parser("validate", help="Validate shards, manifests, SHA-256 checksums, and token bounds.")
    p_val.add_argument("--dataset-dir", required=True)
    p_val.add_argument("--expected-vocab-size", type=int, default=None)
    p_val.add_argument("--skip-checksums", action="store_true")
    p_val.add_argument("--skip-token-bounds", action="store_true")
    p_val.set_defaults(func=_cmd_validate)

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
