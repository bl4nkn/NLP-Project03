"""
Download and prepare a single reproducible long document (~7,000-9,000 tokens)
with a human-written reference summary from `ccdv/govreport-summarization`.

Saves:
- data/document.json          (full text, reference summary, metadata, token stats)
- data/document.txt           (raw source document)
- data/reference_summary.txt  (human-written reference summary)
"""

from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset

from src.config import (
    DATA_DIR,
    DATASET_NAME,
    DATASET_SPLIT,
    DOCUMENT_JSON,
    DOCUMENT_TXT,
    NUM_CTX,
    REFERENCE_TXT,
    TARGET_MAX_TOKENS,
    TARGET_MIN_TOKENS,
)
from src.tokenizer_utils import get_token_counter


def prepare_document(force: bool = False) -> dict:
    """Download GovReport test split and select a clean, well-structured long report."""
    if DOCUMENT_JSON.exists() and not force:
        print(f"Document already exists at {DOCUMENT_JSON}. Skipping download.")
        return json.loads(DOCUMENT_JSON.read_text(encoding="utf-8"))

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    counter = get_token_counter()
    print(f"Tokenizer backend: {counter.backend}")
    print(f"Loading dataset '{DATASET_NAME}' ({DATASET_SPLIT} split)...")

    ds = load_dataset(DATASET_NAME, split=DATASET_SPLIT, streaming=True)

    selected = None
    for idx, row in enumerate(ds):
        doc = row["report"].strip()
        ref = row["summary"].strip()
        doc_tokens = counter.count(doc)
        ref_tokens = counter.count(ref)
        num_paragraphs = len([p for p in doc.splitlines() if p.strip()])

        # Select a clean report that:
        # - Significantly exceeds NUM_CTX (6,500 - 9,500 tokens, ~3.5x-4.5x NUM_CTX)
        # - Has a rich human-written reference summary (~350-650 tokens)
        if (
            TARGET_MIN_TOKENS <= doc_tokens <= TARGET_MAX_TOKENS
            and 350 <= ref_tokens <= 650
        ):
            selected = {
                "dataset": DATASET_NAME,
                "split": DATASET_SPLIT,
                "source_index": idx,
                "tokenizer_backend": counter.backend,
                "doc_tokens": doc_tokens,
                "doc_words": len(doc.split()),
                "doc_chars": len(doc),
                "doc_paragraphs": num_paragraphs,
                "ref_tokens": ref_tokens,
                "ref_words": len(ref.split()),
                "context_overflow_ratio": round(doc_tokens / NUM_CTX, 2),
                "document": doc,
                "reference_summary": ref,
            }
            break

    if selected is None:
        raise RuntimeError("Could not find a suitable document matching token bounds.")

    DOCUMENT_JSON.write_text(
        json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    DOCUMENT_TXT.write_text(selected["document"], encoding="utf-8")
    REFERENCE_TXT.write_text(selected["reference_summary"], encoding="utf-8")

    print(
        f"Selected document #{selected['source_index']} from {DATASET_NAME}: "
        f"{selected['doc_tokens']} tokens ({selected['context_overflow_ratio']}x num_ctx={NUM_CTX}), "
        f"{selected['doc_paragraphs']} paragraphs | "
        f"Reference summary: {selected['ref_tokens']} tokens ({selected['ref_words']} words)."
    )
    return selected


if __name__ == "__main__":
    prepare_document()
