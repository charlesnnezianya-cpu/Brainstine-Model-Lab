# LIGHTNING Continuous Learning Pipeline

## Master Engine Foundation

This repository component connects the existing LIGHTNING
master engine with persistent Google Drive storage.

### Current foundation

- Existing master engine verified.
- Existing Drive workspace reused.
- V1, V2 and V3 token targets recorded.
- Persistent configuration saved.
- Persistent execution manifest saved.
- Engine source synchronized into this repository.
- Source checksum verification performed.

### Approved token targets

| Model family | Approved training-token target |
|---|---:|
| V1 | 200,000,000 |
| V2 | 800,000,000 |
| V3 | 1,000,000,000 |
| Total | 2,000,000,000 |

Validation and test tokens are excluded from these targets.

### Not yet activated

- Official release monitoring.
- Archive acquisition and resumable downloads.
- Full source/license validation.
- Streaming corpus extraction.
- Persistent cross-release deduplication.
- Tokenizer-specific shard generation.
- Training-loader integration.
- Automatic GPU training.
- Evaluation and checkpoint scheduling.

These operations must be implemented and verified against
the existing repository interfaces before activation.

### Storage policy

Large datasets, archives, logs and model checkpoints belong
in persistent Drive storage, not Git history.

Source code, configuration templates, documentation and
tests belong in GitHub.

### Safety policy

No training or acquisition should begin unless the relevant
data integrity, licensing, tokenizer, split-isolation and
trainer compatibility checks pass.
