"""
Token counting and truncation utilities.

Uses the exact Qwen2.5 BPE tokenizer (via HuggingFace `transformers`) when available,
with an automatic fallback to `tiktoken` (cl100k_base) so the pipeline always runs
reliably even in offline environments.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Tuple

import tiktoken

from src.config import TOKENIZER_NAME

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")


class TokenCounter:
    """Wrapper providing consistent encode/decode/count methods."""

    def __init__(self, backend: str, tokenizer_obj):
        self.backend = backend
        self._tok = tokenizer_obj

    def encode(self, text: str) -> list[int]:
        if self.backend == "transformers":
            return self._tok.encode(text, add_special_tokens=False)
        return self._tok.encode(text)

    def decode(self, token_ids: list[int]) -> str:
        if self.backend == "transformers":
            return self._tok.decode(token_ids, skip_special_tokens=True)
        return self._tok.decode(token_ids)

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self.encode(text))

    def truncate(self, text: str, max_tokens: int) -> Tuple[str, int]:
        """Truncate `text` to at most `max_tokens` tokens and return (truncated_text, token_count)."""
        ids = self.encode(text)
        if len(ids) <= max_tokens:
            return text, len(ids)
        sliced = ids[:max_tokens]
        return self.decode(sliced), len(sliced)


@lru_cache(maxsize=1)
def get_token_counter() -> TokenCounter:
    """Load and cache the Qwen2.5 tokenizer (local cache first), falling back to tiktoken."""
    try:
        from transformers import AutoTokenizer

        try:
            tok = AutoTokenizer.from_pretrained(
                TOKENIZER_NAME, use_fast=True, local_files_only=True
            )
        except Exception:
            tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)
        return TokenCounter(backend="transformers", tokenizer_obj=tok)
    except Exception:
        enc = tiktoken.get_encoding("cl100k_base")
        return TokenCounter(backend="tiktoken", tokenizer_obj=enc)


def count_tokens(text: str) -> int:
    """Convenience helper to count tokens in a string."""
    return get_token_counter().count(text)
