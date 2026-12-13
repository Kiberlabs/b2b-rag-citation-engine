"""Deterministic article- and section-aware document chunker with SHA-256 fingerprinting."""

from __future__ import annotations

import hashlib
import re
import unicodedata

from rag_engine.models import DocumentChunk, DocumentInput

# Recognizes headings like "Article 4:", "Artículo 12 -", "Section 3.1", or "## Clause"
_HEADING_RE = re.compile(
    r"^(?:#{1,3}\s+|(?:Article|Art[ií]culo|Section|Secci[oó]n|Clause)\s+[0-9]+(?:\.[0-9]+)*)",
    re.IGNORECASE,
)


def compute_chunk_hash(doc_id: str, section_ref: str, text: str) -> str:
    """Return a stable 16-char SHA-256 fingerprint for audit-trail citation verification."""
    payload = f"{doc_id}|{section_ref}|{text.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _split_long_text(text: str, max_chars: int) -> list[str]:
    """Break oversized sections on sentence boundaries without cutting words mid-token."""
    if isinstance(max_chars, bool) or max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    cleaned = " ".join(text.split())
    n = len(cleaned)
    if n <= max_chars:
        return [cleaned]

    parts: list[str] = []
    pos = 0
    while pos < n:
        end = pos + max_chars
        if end >= n:
            parts.append(cleaned[pos:])
            break
        cut = -1
        for sep in (". ", "! ", "? "):
            idx = cleaned.rfind(sep, pos, end + 1)
            if idx != -1 and idx + 1 > cut:
                cut = idx + 1
        if cut > pos:
            parts.append(cleaned[pos:cut])
            pos = cut + 1
        else:
            nxt = n
            for sep in (". ", "! ", "? "):
                idx = cleaned.find(sep, pos)
                if idx != -1 and idx + 1 < nxt:
                    nxt = idx + 1
            for start in range(pos, nxt, max_chars):
                chunk = cleaned[start : min(start + max_chars, nxt)].strip()
                if chunk:
                    parts.append(chunk)
            pos = nxt + 1
    return parts


def split_into_section_chunks(doc: DocumentInput, max_chars: int = 600) -> list[DocumentChunk]:
    """Segment a regulatory or policy document into deterministic, citation-addressed chunks.

    Flow: split by blank lines or article/section headings -> preserve exact section_ref
    headers -> subdivide oversized clauses on sentence boundaries -> attach SHA-256 hashes.
    """
    if isinstance(max_chars, bool) or max_chars < 50:
        raise ValueError("max_chars must be >= 50")

    chunks: list[DocumentChunk] = []
    seq = 0
    doc_id = doc.doc_id
    title = doc.title
    language = doc.language
    current_ref = "General"
    current_lines: list[str] = []

    def _flush() -> None:
        nonlocal seq
        body = " ".join(current_lines)
        current_lines.clear()
        for part_idx, segment in enumerate(_split_long_text(body, max_chars=max_chars), start=1):
            seq += 1
            ref_label = current_ref if part_idx == 1 else f"{current_ref} (part {part_idx})"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}::c{seq:03d}",
                    doc_id=doc_id,
                    title=title,
                    section_ref=ref_label,
                    language=language,
                    text=segment,
                    char_count=len(segment),
                    chunk_hash=compute_chunk_hash(doc_id, ref_label, segment),
                )
            )

    content = (
        doc.content
        if unicodedata.is_normalized("NFC", doc.content)
        else unicodedata.normalize("NFC", doc.content)
    )
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _HEADING_RE.match(line):
            if current_lines:
                _flush()
            cleaned_heading = line.lstrip("#").strip()
            current_ref = cleaned_heading.rstrip(":")
            current_lines.append(cleaned_heading)
        else:
            current_lines.append(line)

    if current_lines:
        _flush()
    return chunks
