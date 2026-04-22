"""
Multi-format document loader with smart chunking.
Supports: PDF, DOCX, TXT, MD, CSV, JSON, and web URLs.
"""

import csv
import io
import json
import re
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field

import chardet
import requests
from bs4 import BeautifulSoup

from core.config import CHUNK_SIZE, CHUNK_OVERLAP, SUPPORTED_EXTENSIONS


@dataclass
class Document:
    """A chunk of text with metadata about its source."""
    content: str
    metadata: dict = field(default_factory=dict)

    def __repr__(self):
        preview = self.content[:80].replace("\n", " ")
        return f"Document('{preview}...', source={self.metadata.get('source', '?')})"


# ---------------------------------------------------------------------------
# Individual format loaders
# ---------------------------------------------------------------------------

def load_pdf(file_path: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(file_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[Page {i+1}]\n{text}")
    return "\n\n".join(pages)


def load_docx(file_path: str) -> str:
    from docx import Document as DocxDocument
    doc = DocxDocument(file_path)
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


def load_text(file_path: str) -> str:
    raw = Path(file_path).read_bytes()
    detected = chardet.detect(raw)
    encoding = detected.get("encoding", "utf-8") or "utf-8"
    return raw.decode(encoding, errors="replace")


def load_csv_file(file_path: str) -> str:
    text = load_text(file_path)
    reader = csv.DictReader(io.StringIO(text))
    rows = []
    for i, row in enumerate(reader):
        formatted = " | ".join(f"{k}: {v}" for k, v in row.items() if v)
        rows.append(f"Row {i+1}: {formatted}")
    return "\n".join(rows)


def load_json_file(file_path: str) -> str:
    text = load_text(file_path)
    data = json.loads(text)
    return json.dumps(data, indent=2, ensure_ascii=False)


def load_url(url: str) -> str:
    """Fetch a web page and extract its main text content."""
    headers = {"User-Agent": "SmartRAG-Bot/1.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove noise
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    # Try to find main content
    main = soup.find("main") or soup.find("article") or soup.find("body")
    if main is None:
        return soup.get_text(separator="\n", strip=True)
    return main.get_text(separator="\n", strip=True)


# ---------------------------------------------------------------------------
# Unified loader
# ---------------------------------------------------------------------------

LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_text,
    ".md": load_text,
    ".csv": load_csv_file,
    ".json": load_json_file,
}


def load_document(source: str) -> tuple[str, dict]:
    """
    Load a document from a file path or URL.
    Returns (full_text, metadata).
    """
    # URL
    if source.startswith(("http://", "https://")):
        text = load_url(source)
        metadata = {"source": source, "type": "url"}
        return text, metadata

    # File
    path = Path(source)
    ext = path.suffix.lower()
    if ext not in LOADERS:
        raise ValueError(
            f"Unsupported file type: {ext}. Supported: {SUPPORTED_EXTENSIONS}"
        )

    loader = LOADERS[ext]
    text = loader(str(path))
    metadata = {
        "source": path.name,
        "type": ext.lstrip("."),
        "path": str(path),
    }
    return text, metadata


# ---------------------------------------------------------------------------
# Smart chunking
# ---------------------------------------------------------------------------

def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentences, preserving paragraph structure."""
    # Split on sentence-ending punctuation followed by space or newline
    parts = re.split(r'(?<=[.!?])\s+', text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping chunks, respecting sentence boundaries.
    Uses character count for sizing (simpler and works across models).
    """
    sentences = _split_into_sentences(text)
    if not sentences:
        return []

    chunks = []
    current_chunk: list[str] = []
    current_length = 0

    for sentence in sentences:
        sentence_len = len(sentence)

        # If a single sentence exceeds chunk_size, split it by words
        if sentence_len > chunk_size:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_length = 0

            words = sentence.split()
            word_chunk: list[str] = []
            wlen = 0
            for word in words:
                if wlen + len(word) + 1 > chunk_size and word_chunk:
                    chunks.append(" ".join(word_chunk))
                    # Keep overlap words
                    overlap_words: list[str] = []
                    overlap_len = 0
                    for w in reversed(word_chunk):
                        if overlap_len + len(w) + 1 > chunk_overlap:
                            break
                        overlap_words.insert(0, w)
                        overlap_len += len(w) + 1
                    word_chunk = overlap_words
                    wlen = overlap_len
                word_chunk.append(word)
                wlen += len(word) + 1
            if word_chunk:
                chunks.append(" ".join(word_chunk))
            continue

        if current_length + sentence_len + 1 > chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))

            # Build overlap from the end of current chunk
            overlap_sents: list[str] = []
            overlap_len = 0
            for s in reversed(current_chunk):
                if overlap_len + len(s) + 1 > chunk_overlap:
                    break
                overlap_sents.insert(0, s)
                overlap_len += len(s) + 1

            current_chunk = overlap_sents
            current_length = overlap_len

        current_chunk.append(sentence)
        current_length += sentence_len + 1

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def process_document(
    source: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> list[Document]:
    """
    Load and chunk a document, returning a list of Document objects
    with metadata including chunk index and source.
    """
    text, metadata = load_document(source)

    cs = chunk_size or CHUNK_SIZE
    co = chunk_overlap or CHUNK_OVERLAP
    chunks = chunk_text(text, cs, co)

    documents = []
    for i, chunk in enumerate(chunks):
        doc_meta = {
            **metadata,
            "chunk_index": i,
            "total_chunks": len(chunks),
        }
        documents.append(Document(content=chunk, metadata=doc_meta))

    return documents
