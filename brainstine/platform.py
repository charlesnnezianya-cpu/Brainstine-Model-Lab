"""Coherent Brainstine Intelligence Platform routing NLU, document intelligence, and future modalities.

Unifies:
- Request intent understanding (`classify_intent`)
- Document analysis, grounded summarization, quiz generation, tutoring, and content creation
- Automatic quality and hallucination/grounding verification on outputs
- Optional integration with independent `BrainstineLM` checkpoints (with honest pretraining disclosures)
- Cleanly separated `ImageGenerationBackend` / `MediaCapabilityAdapter` interface for future
  image generation without pretending the text-only Transformer currently generates images.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Protocol, Union, runtime_checkable

from .checkpoint import load_model_from_checkpoint
from .generation import generate_text
from .intelligence import (
    analyze_document,
    create_structured_content,
    explain_concept,
    generate_quiz,
    summarize_document,
)
from .knowledge import KnowledgeEngine
from .model import BrainstineLM
from .task_router import route_request
from .tokenizer import BrainstineTokenizer
from .visual_capabilities import VisualCapabilityRegistry, prepare_visual_instruction


class CapabilityUnavailableError(RuntimeError):
    """Raised when a future modality (such as image generation) is invoked without an attached backend."""


@dataclass
class ImageGenerationRequest:
    """Normalized payload reserved for a future independent Brainstine image backend."""

    prompt: str
    aspect_ratio: str = "1:1"
    style: Optional[str] = None
    seed: Optional[int] = None


@dataclass
class ImageGenerationResult:
    """Normalized output contract for a future independent Brainstine image backend."""

    status: str
    artifact_path: Optional[str] = None
    description: str = ""
    metadata: Optional[Dict[str, Any]] = None


@runtime_checkable
class ImageGenerationBackend(Protocol):
    """Protocol for attaching an independent future Brainstine image generator."""

    backend_name: str

    def generate(self, request: ImageGenerationRequest) -> ImageGenerationResult:
        """Generate an image independently from a normalized request."""


@dataclass
class PlatformResponse:
    """Unified structured response returned by :class:`BrainstinePlatform`."""

    intent: str
    modality: str
    status: str  # "ok", "insufficient_context", or "unsupported_capability"
    output_text: str
    grounded: bool
    quality_metrics: Optional[Dict[str, Any]]
    structured_payload: Dict[str, Any]
    model_status: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_IMAGE_PATTERNS = re.compile(
    r"\b(?:generate|create|draw|paint|sketch|render|make)\s+(?:an?\s+|the\s+)?"
    r"(?:image|picture|photo|illustration|diagram|artwork|poster|logo)\b",
    re.IGNORECASE,
)


def classify_intent(request: str, has_context: bool = False) -> str:
    """Classify a natural-language user request into an intelligence capability."""
    text = request.strip().lower()
    if not text:
        raise ValueError("User request must be non-empty.")

    if _IMAGE_PATTERNS.search(text) or text.startswith(("image:", "draw ")):
        return "image_generation_future"

    if any(kw in text for kw in ("quiz", "test me", "multiple choice", "multiple-choice", "questions", "exam", "flashcard")):
        return "quiz_generation"

    if any(kw in text for kw in ("summarize", "summary", "tl;dr", "tldr", "condense", "brief overview", "key points")):
        return "summarization"

    if any(kw in text for kw in ("analyze", "concepts", "relationships", "essential", "supporting", "extract")):
        return "document_understanding"

    if any(kw in text for kw in ("fallacy", "premise", "conclude", "deduce", "logical", "flaw in", "reasoning")):
        return "logical_reasoning"

    if any(kw in text for kw in ("study guide", "lesson", "outline", "draft", "create content", "write a guide", "notes on")):
        return "content_creation"

    if any(kw in text for kw in ("explain", "teach", "tutor", "how does", "why does", "what is", "help me understand")):
        return "tutoring"

    if has_context:
        return "document_understanding"
    return "general_qa"


class BrainstinePlatform:
    """Coherent Brainstine intelligence orchestrator for NLU, education, and documents."""

    def __init__(
        self,
        model: Optional[BrainstineLM] = None,
        tokenizer: Optional[BrainstineTokenizer] = None,
        checkpoint_step: int = 0,
        image_backend: Optional[ImageGenerationBackend] = None,
        knowledge_engine: Optional[KnowledgeEngine] = None,
        visual_registry: Optional[VisualCapabilityRegistry] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.checkpoint_step = int(checkpoint_step)
        self.image_backend = image_backend
        self.knowledge_engine = knowledge_engine
        self.visual_registry = visual_registry or VisualCapabilityRegistry()
        if self.knowledge_engine is not None and self.model is not None and self.tokenizer is not None:
            if self.knowledge_engine.generator_fn is None:
                self.knowledge_engine.attach_model(self.model, self.tokenizer)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        tokenizer_path: Union[str, Path],
        device: str = "cpu",
        image_backend: Optional[ImageGenerationBackend] = None,
        knowledge_engine: Optional[KnowledgeEngine] = None,
    ) -> "BrainstinePlatform":
        """Load an independent Brainstine checkpoint + tokenizer into the platform."""
        model, meta = load_model_from_checkpoint(checkpoint_path, device=device)
        tokenizer = BrainstineTokenizer.load(tokenizer_path)
        return cls(
            model=model,
            tokenizer=tokenizer,
            checkpoint_step=int(meta.get("step", 0)),
            image_backend=image_backend,
            knowledge_engine=knowledge_engine,
        )

    def attach_knowledge_engine(self, knowledge_engine: KnowledgeEngine) -> None:
        """Attach a local SQLite Internal Knowledge Engine to the platform."""
        self.knowledge_engine = knowledge_engine
        if self.model is not None and self.tokenizer is not None and self.knowledge_engine.generator_fn is None:
            self.knowledge_engine.attach_model(self.model, self.tokenizer)

    def register_image_backend(self, backend: ImageGenerationBackend) -> None:
        """Attach a future independent image generation backend without altering core text weights."""
        if not isinstance(backend, ImageGenerationBackend):
            raise TypeError("backend must implement ImageGenerationBackend protocol.")
        self.image_backend = backend

    def get_capabilities(self) -> Dict[str, Any]:
        """Report honest active vs. future capabilities."""
        return {
            "text_transformer_loaded": self.model is not None and self.tokenizer is not None,
            "checkpoint_step": self.checkpoint_step,
            "architecture": "BrainstineLM (decoder-only text Transformer)",
            "active_capabilities": [
                "nlu",
                "document_understanding",
                "summarization_with_grounding_eval",
                "quiz_generation_with_distractor_eval",
                "tutoring_grounded",
                "content_creation",
            ],
            "image_generation_supported": self.image_backend is not None,
            "image_generation_backend": (
                getattr(self.image_backend, "backend_name", None)
                if self.image_backend is not None
                else None
            ),
            "knowledge_engine_attached": self.knowledge_engine is not None,
            "visual_capabilities": self.visual_registry.status(),
            "task_router_enabled": True,
            "note": (
                "Text-only Transformer requires full corpus pretraining before standalone neural generation reflects language knowledge; "
                "document intelligence tasks are verified and grounded against provided context."
            ),
        }

    def _model_status(self) -> Dict[str, Any]:
        return {
            "neural_checkpoint_attached": self.model is not None and self.tokenizer is not None,
            "checkpoint_step": self.checkpoint_step,
            "neural_weights_are_pretrained_general_ai": False,
        }

    def handle_image_request(self, request: str, strict: bool = False) -> PlatformResponse:
        """Route image requests to an attached independent backend or decline honestly."""
        if self.image_backend is not None:
            res = self.image_backend.generate(ImageGenerationRequest(prompt=request))
            return PlatformResponse(
                intent="image_generation_future",
                modality="image",
                status=res.status,
                output_text=res.description,
                grounded=True,
                quality_metrics=None,
                structured_payload=asdict(res),
                model_status=self._model_status(),
            )

        msg = (
            "Image generation is a separate future capability and no image generation backend is attached. "
            "Brainstine's current core model is a text-only decoder Transformer and does not generate images."
        )
        if strict:
            raise CapabilityUnavailableError(msg)

        return PlatformResponse(
            intent="image_generation_future",
            modality="image",
            status="unsupported_capability",
            output_text=msg,
            grounded=True,
            quality_metrics=None,
            structured_payload={
                "supported": False,
                "modality": "image",
                "hook_available": "BrainstinePlatform.register_image_backend",
            },
            model_status=self._model_status(),
        )

    def handle_request(
        self,
        request: str,
        context: Optional[str] = None,
        max_sentences: int = 3,
        num_questions: int = 3,
        level: str = "intermediate",
        subject: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
    ) -> PlatformResponse:
        """Understand a user request, dispatch to the right subsystem, and verify quality."""
        has_ctx = bool(context and context.strip())
        routing = route_request(request, has_context=has_ctx)
        intent = classify_intent(request, has_context=has_ctx)
        model_status = self._model_status()

        if routing.task_type in ("video_generation", "video_understanding", "image_understanding"):
            mod = "video" if routing.task_type.startswith("video_") else "image"
            op = "understanding" if routing.task_type.endswith("_understanding") else "generation"
            plan = prepare_visual_instruction(
                request,
                modality=mod,
                operation=op,
                knowledge_engine=self.knowledge_engine,
            )
            return PlatformResponse(
                intent=routing.task_type,
                modality=mod,
                status="unsupported_capability",
                output_text=plan.honest_disclosure,
                grounded=True,
                quality_metrics=None,
                structured_payload={"routing": routing.to_dict(), "visual_plan": plan.to_dict()},
                model_status=model_status,
            )

        if intent == "image_generation_future" or routing.task_type == "image_generation":
            return self.handle_image_request(request, strict=False)

        if intent == "summarization":
            if not has_ctx:
                return PlatformResponse(
                    intent=intent,
                    modality="text",
                    status="insufficient_context",
                    output_text="Please provide a source document to summarize so Brainstine stays grounded in verified facts.",
                    grounded=False,
                    quality_metrics=None,
                    structured_payload={},
                    model_status=model_status,
                )
            assert context is not None
            sum_res = summarize_document(context, max_sentences=max_sentences)
            return PlatformResponse(
                intent=intent,
                modality="text",
                status="ok",
                output_text=sum_res.summary,
                grounded=sum_res.quality.grounding_score >= 0.8 and not sum_res.quality.unsupported_claims,
                quality_metrics=sum_res.quality.to_dict(),
                structured_payload=sum_res.to_dict(),
                model_status=model_status,
            )

        if intent == "quiz_generation":
            if not has_ctx:
                return PlatformResponse(
                    intent=intent,
                    modality="text",
                    status="insufficient_context",
                    output_text="Please provide source material so Brainstine can generate original, grounded questions with verified distractors.",
                    grounded=False,
                    quality_metrics=None,
                    structured_payload={},
                    model_status=model_status,
                )
            assert context is not None
            quiz_res = generate_quiz(context, num_questions=num_questions, num_choices=4)
            formatted_qs: List[str] = []
            for idx, q in enumerate(quiz_res.questions, 1):
                opts = "\n".join(
                    f"  {chr(65 + j)}) {opt}" for j, opt in enumerate(q.options)
                )
                formatted_qs.append(
                    f"Q{idx} [{q.cognitive_level}]: {q.question}\n{opts}\n"
                    f"Answer: {chr(65 + q.correct_index)}\nExplanation: {q.explanation}"
                )
            return PlatformResponse(
                intent=intent,
                modality="text",
                status="ok",
                output_text="\n\n".join(formatted_qs),
                grounded=quiz_res.quality.grounding_score >= 0.8,
                quality_metrics=quiz_res.quality.to_dict(),
                structured_payload=quiz_res.to_dict(),
                model_status=model_status,
            )

        if intent in ("document_understanding", "logical_reasoning") and has_ctx:
            assert context is not None
            analysis = analyze_document(context)
            lines = [
                f"Main topics: {', '.join(analysis.main_topics) or 'N/A'}",
                f"Essential claims ({len(analysis.essential_sentences)}):",
                *[f"- {s}" for s in analysis.essential_sentences],
            ]
            if analysis.relations:
                lines.append("Extracted relationships:")
                lines.extend(f"- {r.subject} [{r.relation}] -> {r.object}" for r in analysis.relations[:5])
            if analysis.supporting_sentences:
                lines.append(f"Supporting details ({len(analysis.supporting_sentences)}):")
                lines.extend(f"- {s}" for s in analysis.supporting_sentences[:3])

            return PlatformResponse(
                intent=intent,
                modality="text",
                status="ok",
                output_text="\n".join(lines),
                grounded=True,
                quality_metrics={
                    "concept_count": len(analysis.concepts),
                    "relation_count": len(analysis.relations),
                    "essential_count": len(analysis.essential_sentences),
                    "supporting_count": len(analysis.supporting_sentences),
                },
                structured_payload=analysis.to_dict(),
                model_status=model_status,
            )

        if intent == "content_creation":
            content_res = create_structured_content(request, context=context)
            return PlatformResponse(
                intent=intent,
                modality="text",
                status="ok" if content_res["grounded_in_context"] else "insufficient_context",
                output_text=content_res["content"],
                grounded=bool(content_res["grounded_in_context"]),
                quality_metrics=content_res["summary_quality"],
                structured_payload=content_res,
                model_status=model_status,
            )

        # Tutoring / general conceptual explanation: use internal knowledge engine when attached and no isolated context was supplied
        if not has_ctx and self.knowledge_engine is not None:
            pref_cats = None if subject else routing.target_categories
            pref_subjs = None if subject else routing.preferred_subjects
            kb_answer = self.knowledge_engine.answer(
                request,
                top_k=max(4, routing.retrieval_top_k),
                subject=subject,
                preferred_categories=pref_cats,
                preferred_subjects=pref_subjs,
                doc_ids=doc_ids,
                use_model=(self.model is not None and self.tokenizer is not None),
            )
            kb_status = "ok" if kb_answer.evidence_status != "insufficient" else "insufficient_context"
            payload = kb_answer.to_dict()
            payload["routing"] = routing.to_dict()
            return PlatformResponse(
                intent=intent,
                modality="text",
                status=kb_status,
                output_text=kb_answer.answer,
                grounded=kb_answer.evidence_status != "insufficient",
                quality_metrics={
                    "evidence_count": len(kb_answer.retrieved_evidence),
                    "grounding_score": kb_answer.grounding_score,
                    "answer_mode": kb_answer.answer_mode,
                    "conflict_count": len(kb_answer.conflicts),
                },
                structured_payload=payload,
                model_status=model_status,
            )

        tut = explain_concept(request, context=context, level=level)
        neural_sample: Optional[str] = None
        if self.model is not None and self.tokenizer is not None and not has_ctx:
            neural_sample = generate_text(
                self.model, self.tokenizer, request, max_new_tokens=16, do_sample=False
            )

        payload = tut.to_dict()
        if neural_sample is not None:
            payload["raw_neural_sample_unpretrained"] = neural_sample

        return PlatformResponse(
            intent=intent,
            modality="text",
            status="ok" if tut.grounded_in_context else "insufficient_context",
            output_text=tut.explanation,
            grounded=tut.grounded_in_context,
            quality_metrics={"evidence_count": len(tut.evidence_sentences)},
            structured_payload=payload,
            model_status=model_status,
        )
