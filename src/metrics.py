"""
Evaluation metrics for long document summarization:
1. ROUGE-1, ROUGE-2, and ROUGE-L (Precision, Recall, F1) via `rouge_score`.
2. Positional Information Coverage ("Lost in the Middle" analysis):
   splits the source document into Beginning (0-33%), Middle (33-66%), and
   End (66-100%) segments and measures how well each summary captures distinctive
   content terms and reference facts from each segment.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Set

from rouge_score import rouge_scorer

# Compact English stopword list so positional keyword analysis focuses on content words
_STOPWORDS: Set[str] = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "would", "could", "should",
    "may", "might", "also", "been", "being", "their", "there", "these", "those",
    "which", "who", "whom", "what", "when", "where", "why", "how", "into", "onto",
    "about", "above", "below", "between", "through", "during", "before", "after",
    "under", "over", "more", "most", "other", "some", "such", "only", "than",
    "then", "them", "they", "its", "our", "out", "all", "any", "each", "both",
    "one", "two", "three", "four", "five", "new", "use", "used", "using", "based",
    "include", "including", "included", "however", "while", "because", "although",
    "within", "without", "per", "such", "well", "many", "much", "very", "make",
}


def compute_rouge(prediction: str, reference: str) -> Dict[str, Dict[str, float]]:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L (precision, recall, f1) in [0, 100]."""
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )
    scores = scorer.score(reference, prediction)
    result: Dict[str, Dict[str, float]] = {}
    for key in ("rouge1", "rouge2", "rougeL"):
        s = scores[key]
        result[key] = {
            "precision": round(s.precision * 100.0, 2),
            "recall": round(s.recall * 100.0, 2),
            "f1": round(s.fmeasure * 100.0, 2),
        }
    return result


def _extract_content_tokens(text: str) -> List[str]:
    """Return lowercase alphabetic/numeric content tokens (length >= 4, non-stopword)."""
    tokens = re.findall(r"[a-zA-Z0-9]{4,}", text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


def extract_positional_keywords(
    document_text: str, top_k: int = 25
) -> Dict[str, List[str]]:
    """
    Split `document_text` into Beginning (0-33%), Middle (33-66%), and End (66-100%)
    and extract the top-k *distinctive* keywords (TF-IDF-like exclusivity) per third.
    """
    n = len(document_text)
    segments = {
        "beginning": document_text[: n // 3],
        "middle": document_text[n // 3 : 2 * n // 3],
        "end": document_text[2 * n // 3 :],
    }

    seg_counts = {
        name: Counter(_extract_content_tokens(seg))
        for name, seg in segments.items()
    }

    distinctive: Dict[str, List[str]] = {}
    for name, counts in seg_counts.items():
        other_counts = Counter()
        for other_name, oc in seg_counts.items():
            if other_name != name:
                other_counts.update(oc)

        # Score favors terms frequent in this third and rare/absent in the other two
        scored = []
        for term, freq in counts.items():
            if freq < 2:
                continue
            exclusivity = freq / (1.0 + other_counts[term])
            scored.append((exclusivity, freq, term))
        scored.sort(reverse=True)
        distinctive[name] = [term for _, _, term in scored[:top_k]]

    return distinctive


def evaluate_positional_coverage(
    summary_text: str, positional_keywords: Dict[str, List[str]]
) -> Dict[str, Dict[str, object]]:
    """
    Measure what percentage of distinctive keywords from Beginning, Middle,
    and End appear in `summary_text`.
    """
    summary_tokens = set(_extract_content_tokens(summary_text))
    report: Dict[str, Dict[str, object]] = {}
    for region in ("beginning", "middle", "end"):
        kws = positional_keywords[region]
        matched = [kw for kw in kws if kw in summary_tokens]
        pct = round(100.0 * len(matched) / max(len(kws), 1), 2)
        report[region] = {
            "matched_count": len(matched),
            "total_keywords": len(kws),
            "coverage_pct": pct,
            "matched_terms": matched,
        }
    return report


def evaluate_fact_checklist(
    summary_text: str, facts: List[Dict[str, object]]
) -> List[Dict[str, object]]:
    """
    Check a curated list of human-verifiable facts (tagged with region: beginning/middle/end)
    against `summary_text` using keyword/phrase matching.
    """
    lower_summary = summary_text.lower()
    results = []
    for fact in facts:
        patterns = fact["patterns"]
        hit = any(p.lower() in lower_summary for p in patterns)
        results.append(
            {
                "region": fact["region"],
                "description": fact["description"],
                "present": hit,
            }
        )
    return results
