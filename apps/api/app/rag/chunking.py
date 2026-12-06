"""Markdown-aware document chunking and content hashing for policy ingestion."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    chunk_index: int
    section_heading: str
    content: str
    token_count: int


def content_sha256(text: str) -> str:
    """Compute stable SHA-256 hex digest of raw document content."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_long_section(
    heading: str,
    prefix: str,
    body: str,
    max_words: int,
    overlap_words: int,
) -> list[tuple[str, str]]:
    """Split an oversized section into overlapping windows while keeping heading context."""
    words = body.split()
    if len(words) <= max_words:
        return [(heading, body)]

    step = max(1, max_words - overlap_words)
    parts: list[tuple[str, str]] = []
    part_num = 1
    for start in range(0, len(words), step):
        slice_words = words[start : start + max_words]
        if not slice_words:
            break
        part_heading = heading if part_num == 1 else f"{heading} (Part {part_num})"
        chunk_body = " ".join(slice_words)
        if part_num > 1 and prefix:
            chunk_body = f"{prefix}\n{chunk_body}"
        parts.append((part_heading, chunk_body))
        if start + max_words >= len(words):
            break
        part_num += 1
    return parts


def chunk_markdown(
    markdown_text: str,
    *,
    max_words: int = 320,
    overlap_words: int = 40,
) -> list[ChunkDraft]:
    """Split markdown into section-scoped chunks preserving document title and headings.

    Matches the heading boundaries used by `db/seed/seed_data.py` (`# ` title + `## ` sections),
    while also handling `### ` sub-headings and long sections that exceed `max_words`.
    """
    lines = markdown_text.strip().splitlines()
    if not lines:
        return []

    doc_title = ""
    current_heading = "Overview"
    buffer: list[str] = []
    raw_sections: list[tuple[str, str, str]] = []  # (heading, prefix, text)

    for line in lines:
        if line.startswith("# ") and not doc_title:
            doc_title = line[2:].strip()
            buffer.append(line)
        elif re.match(r"^#{2,3}\s+", line):
            if buffer:
                text = "\n".join(buffer).strip()
                if text:
                    prefix = f"{doc_title} — {current_heading}" if doc_title else current_heading
                    raw_sections.append((current_heading, prefix, text))
            current_heading = line.lstrip("#").strip()
            prefix = f"{doc_title} — {current_heading}" if doc_title else current_heading
            buffer = [prefix]
        else:
            buffer.append(line)

    if buffer:
        text = "\n".join(buffer).strip()
        if text:
            prefix = f"{doc_title} — {current_heading}" if doc_title else current_heading
            raw_sections.append((current_heading, prefix, text))

    drafts: list[ChunkDraft] = []
    idx = 0
    for heading, prefix, section_text in raw_sections:
        for part_heading, part_text in _split_long_section(
            heading, prefix, section_text, max_words=max_words, overlap_words=overlap_words
        ):
            token_est = max(1, len(part_text.split()))
            drafts.append(
                ChunkDraft(
                    chunk_index=idx,
                    section_heading=part_heading,
                    content=part_text,
                    token_count=token_est,
                )
            )
            idx += 1

    return drafts
