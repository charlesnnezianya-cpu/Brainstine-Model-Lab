"""Command-line interface for Brainstine Document & Educational Intelligence Platform.

Usage:
    python -m brainstine.platform_cli --help
    brainstine-intel --help
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from .instruction import audit_instruction_dataset, evaluate_intelligence_suite, load_instruction_dataset
from .intelligence import (
    analyze_document,
    explain_concept,
    generate_quiz,
    summarize_document,
)
from .platform import BrainstinePlatform


def _read_text_arg(text: Optional[str], text_file: Optional[str]) -> Optional[str]:
    if text_file:
        return Path(text_file).read_text(encoding="utf-8")
    return text


def _cmd_capabilities(_args: argparse.Namespace) -> int:
    platform = BrainstinePlatform()
    print(json.dumps(platform.get_capabilities(), indent=2))
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    platform = BrainstinePlatform()
    context = _read_text_arg(args.context, args.context_file)
    res = platform.handle_request(
        request=args.request,
        context=context,
        max_sentences=args.max_sentences,
        num_questions=args.num_questions,
        level=args.level,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    text = _read_text_arg(args.text, args.text_file)
    if not text:
        raise ValueError("Provide --text or --text-file.")
    print(json.dumps(analyze_document(text).to_dict(), indent=2))
    return 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    text = _read_text_arg(args.text, args.text_file)
    if not text:
        raise ValueError("Provide --text or --text-file.")
    print(json.dumps(summarize_document(text, max_sentences=args.max_sentences).to_dict(), indent=2))
    return 0


def _cmd_quiz(args: argparse.Namespace) -> int:
    text = _read_text_arg(args.text, args.text_file)
    if not text:
        raise ValueError("Provide --text or --text-file.")
    print(json.dumps(generate_quiz(text, num_questions=args.num_questions).to_dict(), indent=2))
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    context = _read_text_arg(args.context, args.context_file)
    print(json.dumps(explain_concept(args.topic, context=context, level=args.level).to_dict(), indent=2))
    return 0


def _cmd_eval_suite(args: argparse.Namespace) -> int:
    rep = evaluate_intelligence_suite(args.instruction_dataset, args.eval_benchmark)
    print(json.dumps(rep, indent=2))
    return 0


def _cmd_audit_data(args: argparse.Namespace) -> int:
    examples = load_instruction_dataset(args.instruction_dataset)
    print(json.dumps(audit_instruction_dataset(examples), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brainstine-intel",
        description="Brainstine Intelligence Platform — NLU, Document Analysis, Summarization, Quiz, and Tutoring CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cap = sub.add_parser("capabilities", help="Inspect Brainstine platform active and future capabilities.")
    p_cap.set_defaults(func=_cmd_capabilities)

    p_ask = sub.add_parser("ask", help="Route a user request through BrainstinePlatform.")
    p_ask.add_argument("--request", required=True)
    p_ask.add_argument("--context", default=None)
    p_ask.add_argument("--context-file", default=None)
    p_ask.add_argument("--max-sentences", type=int, default=3)
    p_ask.add_argument("--num-questions", type=int, default=3)
    p_ask.add_argument("--level", default="intermediate")
    p_ask.set_defaults(func=_cmd_ask)

    p_ana = sub.add_parser("analyze", help="Extract concepts, relationships, and essential vs supporting sentences.")
    p_ana.add_argument("--text", default=None)
    p_ana.add_argument("--text-file", default=None)
    p_ana.set_defaults(func=_cmd_analyze)

    p_sum = sub.add_parser("summarize", help="Generate a source-grounded summary with quality evaluation.")
    p_sum.add_argument("--text", default=None)
    p_sum.add_argument("--text-file", default=None)
    p_sum.add_argument("--max-sentences", type=int, default=3)
    p_sum.set_defaults(func=_cmd_summarize)

    p_quiz = sub.add_parser("quiz", help="Generate original comprehension/application quiz questions with quality evaluation.")
    p_quiz.add_argument("--text", default=None)
    p_quiz.add_argument("--text-file", default=None)
    p_quiz.add_argument("--num-questions", type=int, default=3)
    p_quiz.set_defaults(func=_cmd_quiz)

    p_exp = sub.add_parser("explain", help="Generate a grounded educational explanation.")
    p_exp.add_argument("--topic", required=True)
    p_exp.add_argument("--context", default=None)
    p_exp.add_argument("--context-file", default=None)
    p_exp.add_argument("--level", default="intermediate")
    p_exp.set_defaults(func=_cmd_explain)

    p_audit = sub.add_parser("audit-data", help="Audit instruction dataset task balance and non-coding coverage.")
    p_audit.add_argument("--instruction-dataset", default="data/intelligence/brainstine_instruction_cc0.jsonl")
    p_audit.set_defaults(func=_cmd_audit_data)

    p_eval = sub.add_parser("eval-suite", help="Run the multi-task Brainstine intelligence evaluation suite.")
    p_eval.add_argument("--instruction-dataset", default="data/intelligence/brainstine_instruction_cc0.jsonl")
    p_eval.add_argument("--eval-benchmark", default="data/intelligence/brainstine_eval_cc0.jsonl")
    p_eval.set_defaults(func=_cmd_eval_suite)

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
