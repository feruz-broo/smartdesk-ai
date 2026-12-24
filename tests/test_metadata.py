import csv
import re
from pathlib import Path

from src import config
from src.retrieval.chunking import Document, read_document
from src.retrieval.metadata import ChunkMetadata, build_records, make_chunk_id

KB_FILES = sorted(config.KB_DIR.glob("*.md"))
FIELDS = [
    "doc_id",
    "chunk_id",
    "title",
    "section",
    "source",
    "version",
    "category",
    "effective_date",
    "content_hash",
]


def all_records(size: int = 500) -> list:
    overlap = config.overlap_for(size)
    return [r for p in KB_FILES for r in build_records(read_document(p), size, overlap)]


def make_doc(text: str, version: str = "1.0") -> Document:
    metadata = {
        "doc_id": "KB-T-001",
        "title": "Test",
        "category": "vpn",
        "version": version,
        "effective_date": "2025-01-01",
    }
    return Document(path=config.KB_DIR / "kb-test.md", metadata=metadata, text=text)


def test_metadata_has_exactly_the_plan_fields():
    assert list(ChunkMetadata.model_fields) == FIELDS


def test_chunk_id_format():
    assert make_chunk_id("KB-VPN-002", 0) == "KB-VPN-002#000"
    assert make_chunk_id("KB-VPN-002", 12) == "KB-VPN-002#012"


def test_every_field_is_filled_with_a_string():
    for record in all_records():
        for field, value in record.metadata.model_dump().items():
            assert isinstance(value, str) and value, (record.id, field)


def test_ids_are_unique_and_match_chunk_id():
    for size in config.CHUNK_SIZES_TO_COMPARE:
        records = all_records(size)
        ids = [r.id for r in records]
        assert len(ids) == len(set(ids))
        assert all(r.id == r.metadata.chunk_id for r in records)
        assert all(re.fullmatch(r"KB-[A-Z]+-\d{3}#\d{3}", i) for i in ids)


def test_ids_and_hashes_are_deterministic():
    first = [(r.id, r.metadata.content_hash) for r in all_records()]
    second = [(r.id, r.metadata.content_hash) for r in all_records()]
    assert first == second


def test_metadata_matches_manifest():
    manifest_path = config.ROOT / "data" / "manifest.csv"
    with manifest_path.open(encoding="utf-8", newline="") as f:
        manifest = {row["doc_id"]: row for row in csv.DictReader(f)}
    records = all_records()
    assert {r.metadata.doc_id for r in records} == set(manifest)
    for record in records:
        row = manifest[record.metadata.doc_id]
        for field in ["title", "category", "version", "effective_date", "source"]:
            assert getattr(record.metadata, field) == row[field], (record.id, field)
        assert (config.ROOT / record.metadata.source).is_file()


def test_hash_changes_when_text_changes():
    before = build_records(make_doc("# Test\n\nOld text."))[0]
    after = build_records(make_doc("# Test\n\nNew text."))[0]
    assert before.id == after.id
    assert before.metadata.content_hash != after.metadata.content_hash


def test_hash_changes_when_only_metadata_changes():
    before = build_records(make_doc("# Test\n\nSame text.", version="1.0"))[0]
    after = build_records(make_doc("# Test\n\nSame text.", version="2.0"))[0]
    assert before.text == after.text
    assert before.metadata.content_hash != after.metadata.content_hash


def test_source_is_a_relative_posix_path():
    record = build_records(make_doc("# Test\n\nText."))[0]
    assert record.metadata.source == "data/kb/kb-test.md"
    assert not Path(record.metadata.source).is_absolute()
