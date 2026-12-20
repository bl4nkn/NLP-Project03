"""
Run all summarization experiments for NLP Project III:
1. Truncated Baseline (fits strictly within num_ctx=2048)
2. Paragraph-aware Map-Reduce across three chunk sizes: 500, 1000 (primary), 1500 tokens
3. Defense Ablations:
   - C2: 15% overlap (150 tokens) at chunk_size=1000
   - F1: Shuffled Reduce order on primary Map outputs
   - C1: Naive fixed-token chunking (cuts sentences mid-way) at chunk_size=1000

All outputs are cached as JSON in `results/` for reproducibility and fast re-evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import (
    CHUNK_SIZES,
    DOCUMENT_JSON,
    PRIMARY_CHUNK_SIZE,
    RESULTS_DIR,
)
from src.summarizer import (
    reduce_phase,
    run_map_reduce,
    summarize_truncated_baseline,
)


def _save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def run_all(force: bool = False) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    doc_data = json.loads(DOCUMENT_JSON.read_text(encoding="utf-8"))
    doc_text = doc_data["document"]

    print(
        f"Loaded document: {doc_data['doc_tokens']} tokens "
        f"({doc_data['context_overflow_ratio']}x num_ctx)"
    )

    # 1. Truncated Baseline
    baseline_path = RESULTS_DIR / "baseline_summary.json"
    if baseline_path.exists() and not force:
        print(f"[Skip] {baseline_path.name} already exists.")
    else:
        print("\n=== 1. Running Truncated Baseline ===")
        baseline_res = summarize_truncated_baseline(doc_text)
        _save_json(baseline_path, baseline_res)
        print(
            f"Saved {baseline_path.name} | used {baseline_res['used_input_tokens']} tok "
            f"({baseline_res['coverage_pct']}% of doc) in {baseline_res['total_elapsed_sec']}s"
        )

    # 2. Map-Reduce across CHUNK_SIZES (500, 1000, 1500)
    mr_results = {}
    for size in CHUNK_SIZES:
        out_path = RESULTS_DIR / f"map_reduce_{size}.json"
        if out_path.exists() and not force:
            print(f"[Skip] {out_path.name} already exists.")
            mr_results[size] = json.loads(out_path.read_text(encoding="utf-8"))
        else:
            print(f"\n=== 2. Running Map-Reduce (paragraph, chunk_size={size}) ===")
            res = run_map_reduce(doc_text, max_chunk_tokens=size, overlap_tokens=0)
            _save_json(out_path, res)
            mr_results[size] = res
            print(
                f"Saved {out_path.name} | {res['num_chunks']} chunks | "
                f"total time={res['total_elapsed_sec']}s"
            )

    # 3. Defense Ablations
    abl_path = RESULTS_DIR / "defense_ablations.json"
    if abl_path.exists() and not force:
        print(f"[Skip] {abl_path.name} already exists.")
    else:
        print("\n=== 3. Running Defense Ablations ===")
        ablations = {}

        # F1: Shuffled Reduce on primary Map outputs (fast single-call experiment)
        print("  -> Ablation F1: Shuffled Reduce order (seed=99)...")
        primary_map_outputs = mr_results[PRIMARY_CHUNK_SIZE]["map_outputs"]
        ablations["shuffled_reduce"] = reduce_phase(
            map_outputs=primary_map_outputs,
            shuffle_seed=99,
            verbose=True,
        )

        # C2: 15% overlap (150 tokens) at primary chunk size
        print("  -> Ablation C2: 15% chunk overlap (150 tokens)...")
        ablations["overlap_15pct"] = run_map_reduce(
            doc_text,
            max_chunk_tokens=PRIMARY_CHUNK_SIZE,
            overlap_tokens=150,
            chunker="paragraph",
            verbose=True,
        )

        # C1: Fixed-token naive chunking (mid-sentence cuts)
        print("  -> Ablation C1: Fixed-token naive chunking (1000 tokens)...")
        ablations["fixed_tokens_1000"] = run_map_reduce(
            doc_text,
            max_chunk_tokens=PRIMARY_CHUNK_SIZE,
            overlap_tokens=0,
            chunker="fixed_tokens",
            verbose=True,
        )

        _save_json(abl_path, ablations)
        print(f"Saved {abl_path.name}")

    print("\nAll experiments completed successfully.")


if __name__ == "__main__":
    run_all()
