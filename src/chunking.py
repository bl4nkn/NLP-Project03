"""
Semantically logical document chunking utilities for Map-Reduce summarization.

Primary strategy (`chunk_by_paragraphs`):
1. Splits the document into paragraphs on blank lines (or newlines).
2. If an individual paragraph exceeds `max_chunk_tokens`, splits it along sentence
   boundaries so sentences are not cut mid-word.
3. Greedily packs units into chunks up to `max_chunk_tokens`, with optional
   `overlap_tokens` carried from the tail of the previous chunk.

Comparison strategy (`chunk_fixed_tokens`):
- Naive fixed-token window splitting (used in defense ablation C1 to demonstrate
  the effect of cutting sentences in the middle).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from src.tokenizer_utils import TokenCounter, get_token_counter


@dataclass
class Chunk:
    """Represents a single logical chunk of the source document."""

    index: int
    text: str
    token_count: int
    char_start: int
    char_end: int
    position_ratio: float  # Midpoint position in [0.0, 1.0] across the document


def _split_into_sentences(text: str) -> List[str]:
    """Split a long paragraph into sentences using punctuation boundaries."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _split_into_paragraphs(text: str) -> List[str]:
    """Split document text into clean paragraphs."""
    # Prefer double-newline paragraph breaks; fall back to single newlines if needed
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    if len(raw_paragraphs) <= 2:
        raw_paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
    return raw_paragraphs


def chunk_by_paragraphs(
    text: str,
    max_chunk_tokens: int = 1000,
    overlap_tokens: int = 0,
    counter: TokenCounter | None = None,
) -> List[Chunk]:
    """
    Split `text` into semantically coherent chunks that respect paragraph
    (and sentence) boundaries and fit within `max_chunk_tokens`.
    """
    if max_chunk_tokens <= 0:
        raise ValueError("max_chunk_tokens must be positive.")
    if overlap_tokens < 0 or overlap_tokens >= max_chunk_tokens:
        raise ValueError("overlap_tokens must be in [0, max_chunk_tokens).")

    counter = counter or get_token_counter()
    paragraphs = _split_into_paragraphs(text)

    # Expand any oversized paragraph into sentence-level units
    units: List[str] = []
    for para in paragraphs:
        if counter.count(para) <= max_chunk_tokens:
            units.append(para)
        else:
            for sent in _split_into_sentences(para):
                if counter.count(sent) <= max_chunk_tokens:
                    units.append(sent)
                else:
                    # Extremely rare fallback: hard token split for a giant run-on sentence
                    ids = counter.encode(sent)
                    for i in range(0, len(ids), max_chunk_tokens):
                        units.append(counter.decode(ids[i : i + max_chunk_tokens]))

    # Greedily pack units into chunks without exceeding max_chunk_tokens
    raw_chunks: List[str] = []
    current_units: List[str] = []
    current_tokens = 0

    for unit in units:
        unit_tokens = counter.count(unit)
        # Check if adding this unit would overflow the chunk token budget
        if current_units and (current_tokens + unit_tokens > max_chunk_tokens):
            raw_chunks.append("\n\n".join(current_units))

            # Optional sliding overlap: keep trailing units up to `overlap_tokens`
            if overlap_tokens > 0:
                overlap_units: List[str] = []
                overlap_count = 0
                for prev_unit in reversed(current_units):
                    prev_tok = counter.count(prev_unit)
                    if overlap_count + prev_tok <= overlap_tokens:
                        overlap_units.insert(0, prev_unit)
                        overlap_count += prev_tok
                    else:
                        break
                current_units = overlap_units
                current_tokens = overlap_count
            else:
                current_units = []
                current_tokens = 0

        current_units.append(unit)
        current_tokens += unit_tokens

    if current_units:
        raw_chunks.append("\n\n".join(current_units))

    # Build structured Chunk objects with approximate document position metadata
    total_chars = max(len(text), 1)
    chunks: List[Chunk] = []
    cursor = 0
    for idx, chunk_text in enumerate(raw_chunks, start=1):
        snippet = chunk_text[:60]
        found = text.find(snippet, max(0, cursor - 200))
        start = found if found != -1 else cursor
        end = min(len(text), start + len(chunk_text))
        cursor = end
        midpoint = (start + end) / 2.0 / total_chars
        chunks.append(
            Chunk(
                index=idx,
                text=chunk_text,
                token_count=counter.count(chunk_text),
                char_start=start,
                char_end=end,
                position_ratio=round(midpoint, 3),
            )
        )

    return chunks


def chunk_fixed_tokens(
    text: str,
    chunk_tokens: int = 1000,
    overlap_tokens: int = 0,
    counter: TokenCounter | None = None,
) -> List[Chunk]:
    """
    Naive fixed-token chunker that slices raw token IDs without respecting
    paragraph or sentence boundaries (used for ablation comparison).
    """
    counter = counter or get_token_counter()
    ids = counter.encode(text)
    step = max(1, chunk_tokens - overlap_tokens)
    chunks: List[Chunk] = []
    total_tokens = max(len(ids), 1)

    for idx, start_tok in enumerate(range(0, len(ids), step), start=1):
        end_tok = min(len(ids), start_tok + chunk_tokens)
        sub_ids = ids[start_tok:end_tok]
        chunk_text = counter.decode(sub_ids)
        midpoint = (start_tok + end_tok) / 2.0 / total_tokens
        chunks.append(
            Chunk(
                index=idx,
                text=chunk_text,
                token_count=len(sub_ids),
                char_start=0,
                char_end=0,
                position_ratio=round(midpoint, 3),
            )
        )
        if end_tok >= len(ids):
            break

    return chunks
