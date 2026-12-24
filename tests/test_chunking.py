import itertools
from pathlib import Path

import pytest

from src import config
from src.retrieval.chunking import (
    Document,
    chunk_document,
    count_tokens,
    normalize_text,
    read_document,
    split_by_headings,
    split_by_tokens,
    validate_chunk_settings,
)

KB_FILES = sorted(config.KB_DIR.glob("*.md"))


def test_normalize_line_endings_spaces_and_blank_lines():
    raw = "\ufeffTitle\r\n\r\n\r\n\r\nLine\u00a0one   \r\nLine\ttwo\u200b\n"
    assert normalize_text(raw) == "Title\n\nLine one\nLine two"


def test_normalize_is_stable():
    text = "a\r\n\n\n\nb\u00a0c "
    assert normalize_text(normalize_text(text)) == normalize_text(text)


def test_read_document_separates_metadata(tmp_path: Path):
    path = tmp_path / "doc.md"
    path.write_text(
        "---\ndoc_id: KB-T-1\ntitle: Test\n---\n\n# Test\r\n\r\nBody\n", encoding="utf-8"
    )
    doc = read_document(path)
    assert doc.metadata == {"doc_id": "KB-T-1", "title": "Test"}
    assert doc.text == "# Test\n\nBody"


def test_read_document_without_metadata_fails(tmp_path: Path):
    path = tmp_path / "doc.md"
    path.write_text("# No metadata\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_document(path)


def test_split_by_headings():
    text = "# Title\n\nIntro\n\n## A\n\nText A\n\n## Empty\n\n## B\n\nText B"
    sections = split_by_headings(text)
    assert [(s.heading, s.body) for s in sections] == [
        ("Title", "Intro"),
        ("A", "Text A"),
        ("B", "Text B"),
    ]
    assert sections[1].heading_line == "## A"


def test_short_text_stays_one_piece():
    assert split_by_tokens("Short text.", max_tokens=50, overlap_tokens=5) == ["Short text."]


def test_long_text_is_split_within_limit_with_overlap():
    paragraphs = [f"Paragraph {i}: " + "word " * 30 for i in range(10)]
    pieces = split_by_tokens("\n\n".join(paragraphs), max_tokens=100, overlap_tokens=12)
    assert len(pieces) > 1
    assert all(count_tokens(p) <= 100 for p in pieces)
    for paragraph in paragraphs:  # nothing is lost
        assert any(paragraph.strip() in p for p in pieces)
    # Each piece starts with the end of the previous one (overlap).
    for previous, current in itertools.pairwise(pieces):
        assert current.split("\n\n")[0].strip() in previous


def test_list_is_split_at_line_breaks():
    items = "\n".join(f"{i}. Step number {i} " + "detail " * 15 for i in range(1, 9))
    pieces = split_by_tokens(items, max_tokens=60, overlap_tokens=6)
    assert all(count_tokens(p) <= 60 for p in pieces)
    for i in range(1, 9):
        assert any(f"{i}. Step number {i}" in p for p in pieces)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        split_by_tokens("x " * 200, max_tokens=10, overlap_tokens=10)


def make_doc(text: str) -> Document:
    return Document(path=Path("x.md"), metadata={"doc_id": "KB-T-1", "title": "T"}, text=text)


def test_long_section_pieces_keep_title_and_heading():
    body = "## Steps\n\n" + "\n\n".join(f"Sentence number {i}. " * 8 for i in range(12))
    chunks = chunk_document(make_doc(body), max_tokens=80, overlap_tokens=8)
    assert len(chunks) > 1
    assert all(c.text.startswith("# T\n\n## Steps\n\n") for c in chunks)
    assert all(c.token_count <= 80 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_small_sections_are_merged():
    text = "# T\n\nIntro.\n\n## A\n\nText A.\n\n## B\n\nText B."
    chunks = chunk_document(make_doc(text), max_tokens=100, overlap_tokens=10)
    assert len(chunks) == 1
    assert chunks[0].text == text  # title already first, so it is not added twice
    assert chunks[0].section == "T; A; B"


def test_merge_stops_at_limit_and_keeps_order():
    sections = [f"## S{i}\n\n" + f"Fact {i}. " * 4 for i in range(6)]
    chunks = chunk_document(make_doc("\n\n".join(sections)), max_tokens=80, overlap_tokens=8)
    assert 1 < len(chunks) < 6
    assert all(c.token_count <= 80 for c in chunks)
    joined = "\n\n".join(c.text for c in chunks)
    positions = [joined.index(f"## S{i}") for i in range(6)]
    assert positions == sorted(positions)  # every section present, in order
    assert all(c.text.startswith("# T\n\n") for c in chunks)


@pytest.mark.parametrize("size, overlap", [(300, 40), (500, 60), (60, 8)])
def test_whole_corpus(size, overlap):
    assert len(KB_FILES) == 32
    for path in KB_FILES:
        doc = read_document(path)
        chunks = chunk_document(doc, size, overlap)
        assert chunks, path
        assert all(c.doc_id == doc.metadata["doc_id"] for c in chunks)
        assert all(0 < c.token_count <= size for c in chunks)
        title_line = f"# {doc.metadata['title']}"
        assert all(c.text.startswith(title_line) for c in chunks)
        # No section is lost: every heading of the document is in some chunk.
        for line in doc.text.split("\n"):
            if line.startswith("## "):
                assert any(line in c.text for c in chunks), (path, line)
        # Same input gives the same chunks (needed later for stable IDs).
        assert chunks == chunk_document(read_document(path), size, overlap)


def test_overlap_is_12_percent_of_size():
    assert config.overlap_for(300) == 36
    assert config.overlap_for(500) == 60


@pytest.mark.parametrize("size", config.CHUNK_SIZES_TO_COMPARE)
def test_compared_settings_are_allowed(size):
    validate_chunk_settings(size, config.overlap_for(size))  # does not raise


@pytest.mark.parametrize(
    "size, overlap",
    [(200, 24), (700, 84), (500, 40), (500, 100)],  # size too small / too big, overlap 8% / 20%
)
def test_settings_outside_plan_range_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        validate_chunk_settings(size, overlap)
