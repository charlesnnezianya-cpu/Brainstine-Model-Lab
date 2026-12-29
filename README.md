# LIGHTNING (formerly Brainstine Model Lab)

**LIGHTNING** is an independent, open-source neural language model and grounded knowledge-engine platform built from scratch without external commercial LLM APIs or third-party pretrained weights.

---

## Core Language Model Architectures (6 Verified Models)

All six model architectures and parameter counts are verified identically across analytical math, `torch.device("meta")` tensor checks, and config JSONs (`docs/FINAL_MODEL_PARAMETER_AUDIT.json`):

| Config File | Model ID | Tokenizer | Vocab | Layers | d_model | Heads (Q/KV) | Ctx | Exact Unique Params | Tensors |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `configs/lightning_v1_starter.json` | `brainstine_v1_starter` | V3-4K | 4,096 | 6 | 256 | 8 / 8 | 256 | **5,853,184** | 101 |
| `configs/lightning_v2_comparable_starter.json` | `brainstine_v2_comparable_starter` | V3-4K | 4,096 | 6 | 256 | 8 / 4 | 256 | **5,770,496** | 57 |
| `configs/lightning_v2_100m.json` | `brainstine_v2_100m` | V2-16K | 16,384 | 12 | 768 | 8 / 4 | 2,048 | **99,306,240** | 111 |
| `configs/brainstine_v1_20m.json` | `brainstine_v1_20m` | V3-15K | 15,360 | 10 | 384 | 8 / 8 | 1,024 | **20,025,376** | 197 |
| `configs/brainstine_v2_comparable_20m.json` | `brainstine_v2_comparable_20m` | V2-30K | 30,720 | 8 | 320 | 8 / 4 | 1,024 | **20,050,240** | 75 |
| `configs/brainstine_v2_150m.json` | `brainstine_v2_150m` | V2-30K | 30,720 | 16 | 768 | 12 / 4 | 2,048 | **150,093,440** | 183 |

## Immediate & Long-Term Corpus Targets

- **V3-15K Immediate Train Target:** `120,000,000` verified unique tokens (long-term: `1,000,000,000`).
- **V2-30K Immediate Train Target:** `100,000,000` verified unique tokens (long-term V2-150M: `50,000,000,000`).
- Strict deduplication, open-license validation (`CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `MIT`, `Apache-2.0`, `Public-Domain`), train/val/test isolation, uint16 shard bounds checks, and SHA-256 sidecar verification.

## Google Colab & Google Drive Workflow

- **Notebook:** `notebooks/brainstine_final_pretraining.ipynb` (rebuilt via `python3 scripts/build_final_pretraining_notebook.py`)
- **Primary Drive Root:** `/content/drive/MyDrive/LIGHTNING/` (auto-checks legacy `/content/drive/MyDrive/BrainstineLM/` for historical recovery)
- **Safety Gates Defaulted to `False`:** `RUN_LONG_TRAINING`, `ALLOW_REDUCED_CORPUS`, `AUTO_BOOTSTRAP_INCOMPLETE_CORPUS`, `EXPAND_CORPUS_NOW`
- **Training Pipeline:**
  - `python3 training/final_pretraining.py --model-config configs/brainstine_v2_comparable_20m.json ...` (Stage A)
  - `python3 training/continued_pretraining.py --model-config configs/brainstine_v2_comparable_20m.json --stage-a-checkpoint ...` (Stage B continuation)

## Knowledge Engine & Web Studio

- **Knowledge DB (`data/brainstine_knowledge.db`):** SQLite FTS5/BM25 + TF-IDF hybrid retrieval engine (`scripts/populate_phase8_2_kb.py`), kept strictly isolated from neural training token counts.
- **Web Platform (`server.ts` + `src/App.tsx`):** Express + Vite studio on port 3000 providing grounded chat, tutor, summarizer, quiz maker, live KB ingestion, and model/corpus inspector.

## GitHub Rename Compatibility Note

- Local git metadata (`.git`) is absent in this container workspace; remote GitHub repository `charlesnnezianya-cpu/Brainstine-Model-Lab` should be renamed to `LIGHTNING` in GitHub Settings while keeping automatic redirects for existing Colab URLs.
- Internal Python package import path `brainstine.*` and existing checkpoint filenames are preserved for backward compatibility.
