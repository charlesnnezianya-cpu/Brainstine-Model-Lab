# Brainstine Intelligence Objective & Platform Architecture

Brainstine is designed as a **general-purpose knowledge, reasoning, education, and document intelligence AI system**—not a coding-only model.

> **Project integrity:** Zero external LLMs, zero pretrained weights, and zero paid APIs. Image generation is cleanly separated as an optional future backend interface without pretending the text-only Transformer supports images today.

---

## 1. Prioritized Capabilities

The surrounding intelligence system, training instruction data (`data/intelligence/brainstine_instruction_cc0.jsonl`), and evaluation benchmark (`data/intelligence/brainstine_eval_cc0.jsonl`) prioritize 9 core non-coding capabilities:

1. Natural language understanding (`nlu`)
2. General knowledge across academic & everyday subjects (`general_knowledge`)
3. Document & contextual understanding (`document_understanding`)
4. Logical & conceptual reasoning (`logical_reasoning`)
5. Instruction following (`instruction_following`)
6. Intelligent summarization (`summarization`)
7. Original question & quiz generation (`quiz_generation`)
8. Educational explanations & tutoring (`tutoring`)
9. Content creation (`content_creation`)

---

## 2. Surrounding Document & Educational Intelligence (`brainstine/intelligence.py`)

Before generating summaries, quizzes, explanations, or study content, Brainstine analyzes the source text:

1. **Understand the source (`analyze_document`)**: Extracts ranked concepts (`ConceptNode`), typed causal/definitional/transformational relationships (`ConceptRelation`), and classifies every sentence as `essential` or `supporting` (`SentenceAnalysis`).
2. **Grounded summarization (`summarize_document` + `evaluate_summary`)**: Selects essential high-centrality concepts, synthesizes concise points without invention, and audits `grounding_score`, `concept_coverage`, `essential_capture_rate`, `redundancy_rate`, and `unsupported_claims`.
3. **Original quiz generation (`generate_quiz` + `evaluate_quiz`)**: Creates understanding, relationship, and application questions (checking originality against verbatim source copying), builds plausible distractors from domain concepts/relations, attaches source-cited explanations, and scores `grounding_score`, `originality_score`, `distractor_plausibility_score`, and `cognitive_diversity_score`.
4. **Grounded tutoring & content creation (`explain_concept`, `create_structured_content`)**: Breaks down concepts, relationships, and practice checks while explicitly refusing to invent unsupported claims when context is missing or irrelevant.

---

## 3. Prompt-Masked Instruction Data & Evaluation (`brainstine/instruction.py`)

Scaling model parameters alone does not automatically produce grounded instruction following or educational reasoning. Brainstine provides:
- **`InstructionExample` + `prepare_instruction_batch`**: Formats tasks with optional reasoning traces and applies **`ignore_index=-100`** on prompt and padding tokens so `BrainstineLM` / `train_accumulation_step` learns strictly on target reasoning and answers.
- **`audit_instruction_dataset`**: Enforces coverage across all 9 priorities and validates that coding remains a minority/non-dominant share (`coding_fraction <= 0.20`).
- **`evaluate_intelligence_suite`**: Benchmarks concept recall, essential-vs-supporting distinction, summary quality, adversarial ungrounded-claim rejection, quiz quality/originality/distractor plausibility, tutoring grounding, and content grounding.

---

## 4. Coherent Platform & Future Modality Boundary (`brainstine/platform.py`)

`BrainstinePlatform` provides one coherent entry point (`handle_request`) and CLI (`brainstine-intel`):
- Classifies user intent (`classify_intent`).
- Dispatches document intelligence, educational tutoring, quiz generation, summarization, reasoning, or content creation with attached quality verification reports.
- Connects optionally to trained `BrainstineLM` checkpoints (`from_checkpoint`) while accurately reporting `neural_weights_are_pretrained_general_ai=False` until full corpus pretraining completes.
- Reserves **`ImageGenerationBackend` / `ImageGenerationRequest` / `ImageGenerationResult`** via `register_image_backend(...)` so future independent image models plug in cleanly while current image requests return `status="unsupported_capability"` honestly.
