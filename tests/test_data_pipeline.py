"""Tests for Phase 3 licensing registry, importers, cleaning, deduplication, reports, splits, and CLI."""

import csv
import json
from pathlib import Path

import pytest

from brainstine import (
    BrainstineTokenizer,
    CleaningConfig,
    DatasetError,
    DatasetRegistry,
    DatasetSource,
    DeduplicationConfig,
    LicensingError,
    build_shards_from_doc_jsonl,
    clean_corpus_stream,
    clean_text,
    deduplicate_corpus_stream,
    evaluate_dataset_quality,
    import_dataset_file,
    iter_jsonl_records,
    save_quality_report,
    split_documents_jsonl,
    validate_dataset_dir,
)
from brainstine.cli import main as cli_main


def _make_source(name: str = "demo_edu", license_id: str = "CC0-1.0") -> DatasetSource:
    return DatasetSource(
        name=name,
        source_url="file://local/demo",
        license=license_id,
        attribution="Brainstine Lab Phase 3 unit test fixture.",
        language="en",
        download_date="2026-12-18",
        version="1.0",
        source_type="user_provided",
    )


def test_registry_enforces_licensing_and_persists(tmp_path):
    reg = DatasetRegistry()
    src = _make_source("open_notes", "CC-BY-4.0")
    reg.register(src)

    reg_path = reg.save(tmp_path / "registry.json")
    loaded = DatasetRegistry.load(reg_path)
    assert loaded.get("open_notes").license == "CC-BY-4.0"

    for bad_license in ("", "unknown", "unclear", "proprietary", "All Rights Reserved", "Custom-Unlisted-1.0"):
        with pytest.raises(LicensingError):
            _make_source("bad_src", bad_license)


def test_streaming_import_supports_txt_json_jsonl_and_csv(tmp_path):
    src = _make_source()

    # TXT (paragraphs separated by blank line)
    txt_file = tmp_path / "sample.txt"
    txt_file.write_text("First educational paragraph.\n\nSecond paragraph.\n\n   \n", encoding="utf-8")
    txt_stats = import_dataset_file(txt_file, tmp_path / "txt.jsonl", source=src)
    assert txt_stats.records_written == 2
    assert txt_stats.malformed_records == 0

    # JSON array (mixed string and object)
    json_file = tmp_path / "sample.json"
    json_file.write_text(
        json.dumps([{"text": "Alpha document."}, "Beta document.", {"wrong": 123}]),
        encoding="utf-8",
    )
    json_stats = import_dataset_file(json_file, tmp_path / "json.jsonl", source=src)
    assert json_stats.records_written == 2
    assert json_stats.malformed_records == 1

    # JSONL with malformed line and empty line
    jsonl_file = tmp_path / "sample.jsonl"
    jsonl_file.write_text(
        '{"text": "Valid one."}\n{broken json\n{"text": "   "}\n{"text": "Valid two."}\n',
        encoding="utf-8",
    )
    jsonl_stats = import_dataset_file(jsonl_file, tmp_path / "jsonl.jsonl", source=src)
    assert jsonl_stats.records_written == 2
    assert jsonl_stats.malformed_records == 1
    assert jsonl_stats.empty_records == 1

    # CSV
    csv_file = tmp_path / "sample.csv"
    with csv_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "body"])
        writer.writeheader()
        writer.writerow({"id": "1", "body": "First CSV document."})
        writer.writerow({"id": "2", "body": "Second CSV document."})
    csv_stats = import_dataset_file(csv_file, tmp_path / "csv.jsonl", source=src, text_field="body")
    assert csv_stats.records_written == 2


def test_clean_text_preserves_math_and_code_while_removing_artifacts():
    dirty = (
        "<script>alert(1)</script><p>Equation: x² + y² = z² and a &lt; b.</p>\n\n"
        "def f(x):\n"
        "    if x < 5:\n"
        "        return x * 2\n\n"
        "Repeated paragraph here.\n\n"
        "Repeated paragraph here.\n\n\n\n"
        "Final line."
    )
    cleaned = clean_text(dirty, config=CleaningConfig())
    assert cleaned is not None
    assert "alert(1)" not in cleaned
    assert "<p>" not in cleaned
    assert "x² + y² = z²" in cleaned
    assert "a < b" in cleaned
    assert "if x < 5:" in cleaned
    assert "    if x < 5:" in cleaned  # Leading indentation preserved.
    assert cleaned.count("Repeated paragraph here.") == 1

    # Heavily corrupted replacement-char doc is rejected.
    corrupted = "abc" + ("\ufffd" * 20)
    assert clean_text(corrupted, config=CleaningConfig()) is None


def test_dedup_removes_exact_and_near_duplicates_but_keeps_distinct_topic_docs(tmp_path):
    raw = tmp_path / "for_dedup.jsonl"
    docs = [
        {
            "doc_id": "d1",
            "source": "s",
            "language": "en",
            "text": "Linear algebra studies vectors matrices eigenvalues linear maps and vector spaces in detail.",
        },
        {
            "doc_id": "d2",
            "source": "s",
            "language": "en",
            "text": "  linear algebra studies vectors matrices eigenvalues linear maps and vector spaces in detail. ",
        },  # exact duplicate (case/space normalized)
        {
            "doc_id": "d3",
            "source": "s",
            "language": "en",
            "text": "Linear algebra studies vectors matrices eigenvalues linear maps and vector spaces in great detail.",
        },  # near duplicate (tiny edit)
        {
            "doc_id": "d4",
            "source": "s",
            "language": "en",
            "text": "Linear algebra also examines orthogonality projections determinants singular value decompositions and numerical stability.",
        },  # same topic, distinct document -> MUST keep!
    ]
    raw.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")

    out = tmp_path / "deduped.jsonl"
    stats = deduplicate_corpus_stream(
        raw,
        out,
        config=DeduplicationConfig(shingle_size=3, num_perm=64, num_bands=16, jaccard_threshold=0.75, min_shingles_for_near=4),
    )
    kept_ids = [r["doc_id"] for r in iter_jsonl_records(out)]
    assert stats.exact_duplicates == 1
    assert stats.near_duplicates == 1
    assert kept_ids == ["d1", "d4"]


def test_quality_reports_split_isolation_checksums_and_cli(tmp_path):
    work = tmp_path / "cli_work"
    work.mkdir()
    reg_path = work / "registry.json"
    raw_path = work / "raw.txt"
    raw_path.write_text(
        "\n\n".join(
            [
                f"Document {i}: physics chemistry biology mathematics engineering {i * 7} and café."
                for i in range(10)
            ]
        ),
        encoding="utf-8",
    )

    assert cli_main(
        [
            "register",
            "--registry",
            str(reg_path),
            "--name",
            "edu_fixture",
            "--url",
            "file://local/raw.txt",
            "--license",
            "MIT",
            "--attribution",
            "Test fixture",
        ]
    ) == 0
    assert cli_main(
        [
            "import",
            "--registry",
            str(reg_path),
            "--source",
            "edu_fixture",
            "--input",
            str(raw_path),
            "--output",
            str(work / "staged.jsonl"),
        ]
    ) == 0
    assert cli_main(
        ["clean", "--input", str(work / "staged.jsonl"), "--output", str(work / "clean.jsonl")]
    ) == 0
    assert cli_main(
        ["dedup", "--input", str(work / "clean.jsonl"), "--output", str(work / "dedup.jsonl")]
    ) == 0
    assert cli_main(
        [
            "train-tokenizer",
            "--input",
            str(work / "dedup.jsonl"),
            "--output",
            str(work / "tok.json"),
            "--vocab-size",
            "320",
        ]
    ) == 0
    assert cli_main(
        [
            "evaluate",
            "--input",
            str(work / "dedup.jsonl"),
            "--output-dir",
            str(work / "reports"),
            "--tokenizer",
            str(work / "tok.json"),
        ]
    ) == 0
    assert cli_main(
        [
            "build-shards",
            "--input",
            str(work / "dedup.jsonl"),
            "--tokenizer",
            str(work / "tok.json"),
            "--output-dir",
            str(work / "shards"),
            "--registry",
            str(reg_path),
            "--tokens-per-shard",
            "50",
            "--val-fraction",
            "0.2",
        ]
    ) == 0
    assert cli_main(
        ["validate", "--dataset-dir", str(work / "shards")]
    ) == 0

    assert (work / "reports" / "quality_report.json").is_file()
    assert (work / "reports" / "quality_report.md").is_file()
    assert (work / "shards" / "manifest.json").is_file()
    assert (work / "shards" / "manifest_train.json").is_file()
    assert (work / "shards" / "manifest_val.json").is_file()

    rep = json.loads((work / "reports" / "quality_report.json").read_text(encoding="utf-8"))
    assert rep["document_count"] == 10
    assert rep["vocabulary_coverage"] is not None
    assert "metric_definitions" in rep

    manifest = json.loads((work / "shards" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"]["overlap_documents"] == 0
    assert manifest["splits"]["train"][0]["sha256"]

    # Tampering with a shard byte MUST trigger SHA-256 checksum failure.
    shard0 = work / "shards" / manifest["splits"]["train"][0]["filename"]
    data = bytearray(shard0.read_bytes())
    data[-1] ^= 0xFF
    shard0.write_bytes(bytes(data))
    with pytest.raises(DatasetError, match="Checksum mismatch"):
        validate_dataset_dir(work / "shards", verify_checksums=True)


def test_licensing_provenance_classification_and_processing_history(tmp_path):
    reg = DatasetRegistry()
    ext_src = DatasetSource(
        name="open_sci_odc",
        source_url="https://example.org/datasets/open_science_odc",
        license="ODC-By-1.0",
        attribution="Open Science Collective (2026), licensed ODC-By-1.0.",
        language="en",
        download_date="2026-12-18",
        version="1.0",
        source_type="open_scientific",
    )
    assert ext_src.provenance_status == "verified_external"
    reg.register(ext_src)

    local_src = _make_source("local_fixture", "CC0-1.0")
    assert local_src.provenance_status == "project_self_asserted"

    # Generic placeholder attributions/URLs and empty attribution on ODC-By must be rejected.
    with pytest.raises(LicensingError):
        DatasetSource(
            name="bad_placeholder",
            source_url="https://example.org/ds",
            license="ODC-By-1.0",
            attribution="unknown",
            language="en",
            download_date="2026-12-18",
            version="1.0",
        )
    with pytest.raises(LicensingError):
        DatasetSource(
            name="bad_url",
            source_url="n/a",
            license="CC0-1.0",
            attribution="Brainstine Fixture Author",
            language="en",
            download_date="2026-12-18",
            version="1.0",
        )

    raw = tmp_path / "raw_odc.jsonl"
    raw.write_text(
        json.dumps({"text": "Photosynthesis converts light energy into chemical energy inside plant chloroplasts."}) + "\n",
        encoding="utf-8",
    )
    staged = tmp_path / "staged.jsonl"
    cleaned = tmp_path / "cleaned.jsonl"
    deduped = tmp_path / "deduped.jsonl"
    import_dataset_file(raw, staged, source=ext_src)
    clean_corpus_stream(staged, cleaned, config=CleaningConfig())
    deduplicate_corpus_stream(cleaned, deduped, config=DeduplicationConfig())

    records = list(iter_jsonl_records(deduped))
    assert len(records) == 1
    rec = records[0]
    assert rec["license"] == "ODC-By-1.0"
    assert rec["attribution"] == ext_src.attribution
    assert rec["provenance_status"] == "verified_external"
    steps = [entry.get("stage") for entry in rec["processing_history"]]
    assert steps == ["import", "clean", "deduplicate"]
