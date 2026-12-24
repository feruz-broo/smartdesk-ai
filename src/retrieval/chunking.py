"""Read, normalize and split knowledge base documents into chunks.

Pipeline for one document:
    read_document   -> metadata (YAML at the top) + body text
    normalize_text  -> same characters and line endings everywhere
    split_by_headings -> one section per Markdown heading
    split_by_tokens -> long sections cut into pieces of at most N tokens
"""

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import tiktoken
import yaml

from src import config

FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# Characters that look like a space or are invisible.
ODD_SPACES = re.compile(r"[\u00a0\u2007\u202f\t]")
INVISIBLE = re.compile(r"[\u200b\u200c\u200d\ufeff]")


@dataclass
class Document:
    path: Path
    metadata: dict
    text: str


@dataclass
class Section:
    heading: str  # heading text without the leading '#'
    heading_line: str  # the heading as written, e.g. '## VPN-401: Sign-in failed'
    body: str  # text under the heading, without the heading line


@dataclass
class Chunk:
    doc_id: str
    section: str
    chunk_index: int  # position of the chunk inside its document, from 0
    text: str
    token_count: int


@lru_cache(maxsize=1)
def get_encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding(config.TOKENIZER)


def count_tokens(text: str) -> int:
    return len(get_encoder().encode(text))


def normalize_text(text: str) -> str:
    """Make text consistent so the same content always gives the same chunks."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = INVISIBLE.sub("", text)
    text = ODD_SPACES.sub(" ", text)
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)  # at most one empty line in a row
    return text.strip()


def read_document(path: Path) -> Document:
    """Read a Markdown file and separate its YAML metadata from the body."""
    raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    match = FRONTMATTER.match(raw)
    if not match:
        raise ValueError(f"{path}: no YAML metadata block at the top")
    metadata = yaml.safe_load(match.group(1))
    body = normalize_text(raw[match.end() :])
    return Document(path=path, metadata=metadata, text=body)


def split_by_headings(text: str) -> list[Section]:
    """Start a new section at every Markdown heading.

    Text before the first heading gets an empty heading.
    Sections with no text under the heading are dropped.
    """
    sections: list[Section] = []
    heading, heading_line, body_lines = "", "", []

    def close_section() -> None:
        body = "\n".join(body_lines).strip()
        if body:
            sections.append(Section(heading, heading_line, body))

    for line in text.split("\n"):
        match = HEADING.match(line)
        if match:
            close_section()
            heading, heading_line, body_lines = match.group(2), line, []
        else:
            body_lines.append(line)
    close_section()
    return sections


def _hard_split(text: str, max_tokens: int) -> list[str]:
    """Cut text into token windows. Used only for a paragraph longer than max_tokens."""
    ids = get_encoder().encode(text)
    return [get_encoder().decode(ids[i : i + max_tokens]) for i in range(0, len(ids), max_tokens)]


def _tail(text: str, n_tokens: int) -> str:
    """Last n_tokens of text, starting at a whole word."""
    if n_tokens <= 0:
        return ""
    tail = get_encoder().decode(get_encoder().encode(text)[-n_tokens:])
    first_space = tail.find(" ")
    return tail[first_space + 1 :] if first_space >= 0 else tail


def split_by_tokens(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split text into pieces of at most max_tokens tokens.

    Paragraphs are kept whole when possible. Each new piece starts with the
    last overlap_tokens tokens of the previous piece, so a sentence cut at the
    border is still readable in one of the two pieces.
    """
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens")
    if count_tokens(text) <= max_tokens:
        return [text]

    # Units to pack: paragraphs; a paragraph that is too long is cut into its
    # lines (e.g. list items); a line that is still too long is cut by tokens.
    unit_limit = max_tokens - overlap_tokens
    paragraphs: list[str] = []
    for paragraph in text.split("\n\n"):
        if count_tokens(paragraph) <= unit_limit:
            paragraphs.append(paragraph)
            continue
        for line in paragraph.split("\n"):
            if count_tokens(line) <= unit_limit:
                paragraphs.append(line)
            else:
                paragraphs.extend(_hard_split(line, unit_limit))

    pieces: list[str] = []
    current: list[str] = []
    for paragraph in paragraphs:
        candidate = "\n\n".join([*current, paragraph])
        if current and count_tokens(candidate) > max_tokens:
            pieces.append("\n\n".join(current))
            overlap = _tail(pieces[-1], overlap_tokens)
            current = [overlap, paragraph] if overlap else [paragraph]
            if count_tokens("\n\n".join(current)) > max_tokens:
                current = [paragraph]
        else:
            current.append(paragraph)
    pieces.append("\n\n".join(current))
    return pieces


def chunk_document(
    doc: Document,
    max_tokens: int = config.CHUNK_SIZE_TOKENS,
    overlap_tokens: int = config.CHUNK_OVERLAP_TOKENS,
) -> list[Chunk]:
    """Split one document: first by headings, then long sections by tokens.

    Every chunk starts with its section heading, so a piece cut from the
    middle of a long section still says what it is about.
    """
    chunks: list[Chunk] = []
    for section in split_by_headings(doc.text):
        prefix = f"{section.heading_line}\n\n" if section.heading_line else ""
        budget = max_tokens - count_tokens(prefix)
        for piece in split_by_tokens(section.body, budget, min(overlap_tokens, budget // 2)):
            text = prefix + piece
            chunks.append(
                Chunk(
                    doc_id=doc.metadata["doc_id"],
                    section=section.heading or doc.metadata["title"],
                    chunk_index=len(chunks),
                    text=text,
                    token_count=count_tokens(text),
                )
            )
    return chunks
