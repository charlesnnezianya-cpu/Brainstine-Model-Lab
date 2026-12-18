"""Tests for Brainstine's general/educational intelligence system, SFT masking, evaluation, and coherent platform."""

from pathlib import Path

import pytest
import torch

from brainstine import (
    BrainstineConfig,
    BrainstineLM,
    BrainstinePlatform,
    BrainstineTokenizer,
    CapabilityUnavailableError,
    ImageGenerationBackend,
    ImageGenerationRequest,
    ImageGenerationResult,
    INTELLIGENCE_PRIORITIES,
    SFT_IGNORE_INDEX,
    analyze_document,
    audit_instruction_dataset,
    classify_intent,
    create_optimizer,
    evaluate_intelligence_suite,
    evaluate_summary,
    explain_concept,
    generate_quiz,
    load_instruction_dataset,
    prepare_instruction_batch,
    summarize_document,
    train_accumulation_step,
)
from brainstine.platform_cli import main as intel_cli_main

SAMPLE_DOC = (
    "Photosynthesis converts carbon dioxide, water, and sunlight into glucose and oxygen inside chloroplasts. "
    "Chlorophyll absorbs light energy to drive chemical reactions that sustain food webs. "
    "For example, maple leaves capture bright afternoon sunlight during summer to build stored starch."
)


def test_analyze_document_extracts_concepts_relations_and_distinguishes_essential_vs_supporting():
    analysis = analyze_document(SAMPLE_DOC)
    topics_joined = " ".join(analysis.main_topics).lower()
    assert "photosynthesis" in topics_joined or "sunlight" in topics_joined
    assert len(analysis.relations) >= 1
    assert any(r.relation == "transforms_into" for r in analysis.relations)
    assert len(analysis.essential_sentences) >= 1
    assert len(analysis.supporting_sentences) >= 1
    assert any("maple leaves" in s.lower() for s in analysis.supporting_sentences)
    assert any("converts carbon dioxide" in s.lower() for s in analysis.essential_sentences)


def test_summarize_document_grounded_and_rejects_ungrounded_hallucinations():
    res = summarize_document(SAMPLE_DOC, max_sentences=2)
    assert res.quality.grounding_score == 1.0
    assert res.quality.unsupported_claims == []
    assert res.quality.overall_score >= 0.7

    hallucinated = (
        "Photosynthesis melts solid iron magnets inside mitochondria at 900 degrees Celsius."
    )
    adv_eval = evaluate_summary(SAMPLE_DOC, hallucinated)
    assert adv_eval.grounding_score == 0.0
    assert len(adv_eval.unsupported_claims) == 1


def test_generate_quiz_creates_original_questions_plausible_distractors_and_explanations():
    quiz = generate_quiz(SAMPLE_DOC, num_questions=2, num_choices=4)
    assert len(quiz.questions) == 2
    assert quiz.quality.grounding_score == 1.0
    assert quiz.quality.originality_score == 1.0
    assert quiz.quality.distractor_plausibility_score == 1.0
    for q in quiz.questions:
        assert len(q.options) == 4
        assert q.options[q.correct_index] == q.correct_answer
        assert len({o.lower().strip() for o in q.options}) == 4
        assert len(q.explanation) > 20


def test_explain_concept_grounds_in_context_and_refuses_missing_topics():
    ok = explain_concept("How does photosynthesis work?", context=SAMPLE_DOC)
    assert ok.grounded_in_context is True
    assert len(ok.evidence_sentences) >= 1

    missing = explain_concept("What is the orbital period of Neptune?", context=SAMPLE_DOC)
    assert missing.grounded_in_context is False
    assert "does not contain grounded evidence" in missing.explanation


def test_instruction_dataset_covers_all_9_non_coding_priorities_and_sft_prompt_masking_trains():
    root = Path(__file__).resolve().parent.parent / "data" / "intelligence"
    examples = load_instruction_dataset(root / "brainstine_instruction_cc0.jsonl")
    audit = audit_instruction_dataset(examples)
    assert audit["all_9_priorities_covered"] is True
    assert len(audit["task_counts"]) == len(INTELLIGENCE_PRIORITIES)
    assert audit["non_coding_majority"] is True
    assert audit["coding_fraction"] == 0.0

    tok = BrainstineTokenizer.train(
        [f"{ex.instruction} {ex.context} {ex.response}" for ex in examples],
        vocab_size=512,
        min_pair_freq=2,
    )
    batch = prepare_instruction_batch(examples[:2], tok, max_seq_len=64, ignore_index=SFT_IGNORE_INDEX)
    assert batch.input_ids.shape == batch.targets.shape
    # Prompt positions must be masked with -100 while assistant targets remain valid IDs.
    assert bool((batch.targets == SFT_IGNORE_INDEX).any().item())
    assert bool((batch.targets >= 0).any().item())

    cfg = BrainstineConfig(
        vocab_size=tok.vocab_size, context_length=64, d_model=64, n_layers=2, n_heads=4, d_ff=128
    )
    model = BrainstineLM(cfg)
    opt = create_optimizer(model, learning_rate=5e-3)
    m1 = train_accumulation_step(
        model, opt, [batch], ignore_index=SFT_IGNORE_INDEX, isolate_documents=False
    )
    m2 = train_accumulation_step(
        model, opt, [batch], ignore_index=SFT_IGNORE_INDEX, isolate_documents=False
    )
    assert m1.loss > 0.0 and m2.loss < m1.loss


def test_coherent_platform_routing_and_honest_future_image_boundary():
    platform = BrainstinePlatform()
    caps = platform.get_capabilities()
    assert caps["image_generation_supported"] is False
    assert "summarization_with_grounding_eval" in caps["active_capabilities"]

    assert classify_intent("Summarize this chapter", has_context=True) == "summarization"
    assert classify_intent("Quiz me on this article", has_context=True) == "quiz_generation"
    assert classify_intent("Generate an image of a chloroplast") == "image_generation_future"

    sum_resp = platform.handle_request("Summarize key mechanisms", context=SAMPLE_DOC, max_sentences=2)
    assert sum_resp.status == "ok" and sum_resp.grounded is True
    assert sum_resp.quality_metrics["grounding_score"] == 1.0

    quiz_resp = platform.handle_request("Create a multiple choice quiz", context=SAMPLE_DOC, num_questions=2)
    assert quiz_resp.status == "ok" and quiz_resp.grounded is True
    assert quiz_resp.quality_metrics["question_count"] == 2

    img_resp = platform.handle_request("Draw an illustration of a plant cell")
    assert img_resp.modality == "image"
    assert img_resp.status == "unsupported_capability"
    assert "text-only decoder Transformer" in img_resp.output_text

    with pytest.raises(CapabilityUnavailableError):
        platform.handle_image_request("Generate an image", strict=True)

    class _MockFutureBackend:
        backend_name = "future_independent_image_v1"

        def generate(self, request: ImageGenerationRequest) -> ImageGenerationResult:
            return ImageGenerationResult(
                status="ok",
                artifact_path="out.png",
                description=f"Generated independently for: {request.prompt}",
            )

    platform.register_image_backend(_MockFutureBackend())
    assert isinstance(platform.image_backend, ImageGenerationBackend)
    attached_resp = platform.handle_request("Generate an image of solar orbit")
    assert attached_resp.status == "ok"
    assert "Generated independently" in attached_resp.output_text


def test_intelligence_benchmark_suite_and_cli_execution():
    root = Path(__file__).resolve().parent.parent / "data" / "intelligence"
    report = evaluate_intelligence_suite(
        root / "brainstine_instruction_cc0.jsonl",
        root / "brainstine_eval_cc0.jsonl",
    )
    assert report["dataset_audit"]["valid_general_purpose_mix"] is True
    assert report["mean_summary_grounding"] == 1.0
    assert report["hallucination_rejection_rate"] == 1.0
    assert report["mean_quiz_grounding"] == 1.0
    assert report["tutoring_grounded_rate"] == 1.0
    assert report["content_grounded_rate"] == 1.0

    assert intel_cli_main(["capabilities"]) == 0
    assert (
        intel_cli_main(
            [
                "audit-data",
                "--instruction-dataset",
                str(root / "brainstine_instruction_cc0.jsonl"),
            ]
        )
        == 0
    )
    assert (
        intel_cli_main(
            [
                "eval-suite",
                "--instruction-dataset",
                str(root / "brainstine_instruction_cc0.jsonl"),
                "--eval-benchmark",
                str(root / "brainstine_eval_cc0.jsonl"),
            ]
        )
        == 0
    )
