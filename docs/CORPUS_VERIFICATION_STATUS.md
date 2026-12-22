# Brainstine Model Lab — Corpus Verification Status Audit

**Repair Sync Date:** 2026-12-22  
**Authoritative Verified Unique V3 Train Tokens On Disk Today:** **`12,755,301` shard tokens (`12,752,014` doc + `3,287` EOS; `1.2755%` of 1B target)**  
**Historical Manifest Claims (Unverifiable / Missing From Disk):** `46,615,516` (`historical_manifest_claims_unverifiable` — NOT added to verified total)

---

## 1. `data/corpus_v2_20m` On-Disk Verification & Post-Repair Rebuilt Shards

Direct SHA-256 hashing, line counting, `content_sha256` verification, and rebuilt `BSTNSHD1` uint16 V3 binary shards via `scripts/reconcile_and_rebuild_corpus.py`:

| Split | Verified Docs | Rebuilt Shards | V3 Doc Tokens | V3 Shard Tokens | `norm_ws` `content_sha256` Verified | `validate_dataset_dir` |
|---|---:|---:|---:|---:|---|---|
| **train** | **3,287** | **25** (`train_0000`–`train_0024.bin`) | **12,752,014** | **12,755,301** | **3,287 / 3,287 (0 mismatches)** | **VALID** |
| **val** | **163** | **2** (`val_0000`–`val_0001.bin`) | **579,363** | **579,526** | **163 / 163 (0 mismatches)** | **VALID** |
| **test** | **257** | **2** (`test_0000`–`test_0001.bin`) | **846,191** | **846,448** | **257 / 257 (0 mismatches)** | **VALID** |

### Verified Checks on Rebuilt `corpus_v2_20m`
- **Content hash formula:** Confirmed `sha256(re.sub(r"\s+", " ", text.strip()))` — **100% match across all 3,707 on-disk documents** (`0` mismatches).
- **Cross-split overlap on disk:** `0`.
- **In-split duplicate documents (`train`):** `0`.
- **Subjects covered (`train`):** `49 / 49` canonical subjects (`val`: `46`, `test`: `43`).
- **Licenses on disk (`train`):** `Public Domain`: 1,128; `CC0-1.0`: 239; `CC-BY-SA-4.0`: 1,920; missing/disallowed: `0`.
- **Corrupt temp file removed:** Deleted orphaned `data/corpus_v2_20m/shards/train_0019.bin.tmp` (`1,572,892` B, `num_tok=0`).
- **Rebuilt shards:** **29 valid `BSTNSHD1` uint16 `.bin` shards** (`25` train + `2` val + `2` test), verified with `verify_checksums=True` and `verify_token_bounds=True` (`0` SHA mismatches).
- **Status:** `VERIFIED WORKING` (reconciled on-disk subset; missing historical `2,917` train docs preserved under `historical_manifest_claims_unverifiable`).

---

## 2. Historical Corpus Snapshots & Knowledge/Tokenizer Assets

| Corpus / Asset Path | Prior Claim / Pre-Repair State | Post-Repair Verified Disk State | Status |
|---|---|---|---|
| `data/corpus_v2_20m/` | `0` `.bin` shards, corrupt `.tmp`, un-reconciled `6,204` manifest | `3,287` train / `163` val / `257` test docs, **29 valid `.bin` shards**, reconciled manifests | `VERIFIED WORKING` |
| `data/corpus_phase19_v1/` | `5,888` train docs / `21,674,599` V3 tokens; 47 `.bin` shards | 13 JSON/MD manifests only (**0 `.bin`, 0 `.jsonl`**) | `UNVERIFIABLE FROM AVAILABLE FILES` |
| `data/corpus_1b_v1/` | `3,333,379` (775 docs) vs `4,700,458` (1,038 docs) | Reconciled `manifest_1b_progress.json` to on-disk `12,755,301` (`0` stream JSONL/SQLite) | `UNVERIFIABLE FROM AVAILABLE FILES` |
| `data/corpus_phase16_v1/` | Dedup ledgers + metadata | 16 files including 2 SQLite ledgers, 0 `.bin` shards | `UNVERIFIABLE FROM AVAILABLE FILES` |
| `data/corpus_phase18_v1/` | Dedup ledgers + metadata | 15 files including 2 SQLite ledgers, 0 `.bin` shards | `UNVERIFIABLE FROM AVAILABLE FILES` |
| `data/knowledge_open/` | Open knowledge JSONL source docs | 4 `.jsonl` files (`1,388,326` B) present | `VERIFIED WORKING` |
| `data/brainstine_knowledge.db` | Pre-repair: `0` docs, `0` chunks, `0` FTS rows | Rebuilt: **`615` docs, `2,698` chunks, `2,698` FTS5 rows (`fts_in_sync: true`), `50` categories, `209,953` words, `0` errors** | `VERIFIED WORKING` |
| `data/corpus_phase10/tokenizer_v3.json` | Production BPE V3 tokenizer (`vocab_size=4096`) | Preserved untouched (`vocab_sha256: 4db0749d...b2a7`), `40/40` roundtrips | `VERIFIED WORKING` |
| `data/corpus_v2_20m/tokenizer_v4.json` | Pre-repair: missing from disk | Trained (`vocab_size=4096`, `vocab_sha256: 66a1e8f1...b5f`), **`1.4932×` test compression (`-33.03%`)**, `0.21%` space, `40/40` roundtrips; experimental only | `VERIFIED WORKING` (experimental) |

---

## 3. Exact Arithmetic Reconciliation

- **Manifest claim (v3 progress file):** `21,674,599` (Phase 19) + `3,333,379` (C1B 775-doc) + `21,607,538` (v2_20m shard sum) = **`46,615,516`** V3 train tokens.
- **Conflict with `MAJOR_TRAINING_EXECUTION_REPORT.json`:** That report used the later **1,038-doc C1B stream (`4,700,458`)**, yielding `26,375,057` prior baseline instead of `25,007,978` (`+1,367,079` un-reconciled delta).
- **Verified directly from bytes on disk today:** **`12,752,014`** V3 train tokens (`3,287` docs) + `579,363` val (`163` docs) + `846,191` test (`257` docs).
- **Remaining to 1B target (honest on-disk basis):** `987,247,986` unique V3 train tokens.
- **Remaining to 10B authoritative `corpus_engineering.py` target:** `9,987,247,986` tokens.

---

## 4. Non-Text Evaluation & Corpus Assets Verified on Disk

- `data/eval_49subjects_neural_only_v1.json`: **55 probes, 49 unique subjects**, `17,133` B — `VERIFIED WORKING`.
- `data/eval_breakthrough_neural_only_v2.json`: `6,452` B — present.
- `data/eval_stage1_neural_only.json`: `5,432` B — present.
- `data/instruction/`: 8 files (`202,605` B) — present.
- `data/pretraining/`: 2 files (`74,380` B) — present.
- `data/multimodal_datasets_v1/`: 2 JSON spec files (`6,764` B) — **`0` real media samples**.
