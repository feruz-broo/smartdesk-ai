"""Turn chunks into records ready to upload: id, text and metadata.

Metadata fields (Step 2 of the plan):
    doc_id, chunk_id, title, section, source, version, category,
    effective_date, content_hash
"""

import hashlib
import json

from pydantic import BaseModel

from src import config
from src.retrieval.chunking import Chunk, Document, chunk_document


class ChunkMetadata(BaseModel):
    """Metadata stored with each chunk. Only strings: Pinecone accepts them as is."""

    doc_id: str  # e.g. KB-VPN-002
    chunk_id: str  # e.g. KB-VPN-002#000; also the record id and the citation id
    title: str
    section: str  # headings in the chunk, joined by '; '
    source: str  # file path, e.g. data/kb/kb-vpn-002-error-codes.md
    version: str  # e.g. "2.4"
    category: str  # vpn, wifi, email, printers, passwords, software
    effective_date: str  # ISO date, e.g. 2025-09-01
    content_hash: str  # sha256 of the text and all other fields


class ChunkRecord(BaseModel):
    id: str
    text: str
    metadata: ChunkMetadata


def make_chunk_id(doc_id: str, chunk_index: int) -> str:
    """Same document and position always give the same id: KB-VPN-002#000."""
    return f"{doc_id}#{chunk_index:03d}"


def make_content_hash(text: str, fields: dict) -> str:
    """Fingerprint of everything uploaded for a chunk.

    If the text or any metadata field changes (for example a new version
    number), the hash changes, so the chunk is uploaded again.
    """
    payload = json.dumps({"text": text, **fields}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_record(doc: Document, chunk: Chunk) -> ChunkRecord:
    fields = {
        "doc_id": doc.metadata["doc_id"],
        "chunk_id": make_chunk_id(doc.metadata["doc_id"], chunk.chunk_index),
        "title": doc.metadata["title"],
        "section": chunk.section,
        "source": doc.path.resolve().relative_to(config.ROOT).as_posix(),
        "version": str(doc.metadata["version"]),
        "category": doc.metadata["category"],
        "effective_date": str(doc.metadata["effective_date"]),  # date -> "2025-09-01"
    }
    metadata = ChunkMetadata(**fields, content_hash=make_content_hash(chunk.text, fields))
    return ChunkRecord(id=metadata.chunk_id, text=chunk.text, metadata=metadata)


def build_records(
    doc: Document,
    max_tokens: int = config.CHUNK_SIZE_TOKENS,
    overlap_tokens: int = config.CHUNK_OVERLAP_TOKENS,
) -> list[ChunkRecord]:
    """Chunk one document and attach metadata to every chunk."""
    return [build_record(doc, chunk) for chunk in chunk_document(doc, max_tokens, overlap_tokens)]
