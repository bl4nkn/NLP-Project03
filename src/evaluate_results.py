"""
Evaluate all experiment outputs against the human-written reference summary:
- Computes ROUGE-1, ROUGE-2, and ROUGE-L (Precision, Recall, F1) for every run.
- Computes Beginning / Middle / End positional keyword coverage ("Lost in the Middle").
- Generates publication-quality matplotlib plots in `results/`:
    1. rouge_comparison.png       (Baseline vs Map-Reduce variants)
    2. chunk_size_tradeoff.png    (Chunk size vs ROUGE-L & Runtime)
    3. position_coverage.png      (Beginning / Middle / End coverage: Reference vs Baseline vs Map-Reduce)
- Saves `results/metrics_summary.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import CHUNK_SIZES, DOCUMENT_JSON, PRIMARY_CHUNK_SIZE, RESULTS_DIR
from src.metrics import (
    compute_rouge,
    evaluate_positional_coverage,
    extract_positional_keywords,
)


def evaluate_all() -> dict:
    doc_data = json.loads(DOCUMENT_JSON.read_text(encoding="utf-8"))
    doc_text = doc_data["document"]
    reference = doc_data["reference_summary"]

    baseline = json.loads((RESULTS_DIR / "baseline_summary.json").read_text(encoding="utf-8"))
    mr_runs = {
        size: json.loads((RESULTS_DIR / f"map_reduce_{size}.json").read_text(encoding="utf-8"))
        for size in CHUNK_SIZES
    }
    ablations = json.loads((RESULTS_DIR / "defense_ablations.json").read_text(encoding="utf-8"))

    # Positional keywords (Beginning / Middle / End)
    pos_keywords = extract_positional_keywords(doc_text, top_k=25)

    def _pack(label: str, summary: str, meta: dict) -> dict:
        return {
            "label": label,
            "rouge": compute_rouge(summary, reference),
            "positional_coverage": evaluate_positional_coverage(summary, pos_keywords),
            "summary_words": len(summary.split()),
            **meta,
        }

    records = {}
    records["truncated_baseline"] = _pack(
        "Truncated Baseline",
        baseline["summary"],
        {
            "num_chunks": 1,
            "total_elapsed_sec": baseline["total_elapsed_sec"],
            "coverage_pct": baseline["coverage_pct"],
        },
    )

    for size in CHUNK_SIZES:
        r = mr_runs[size]
        records[f"map_reduce_{size}"] = _pack(
            f"Map-Reduce ({size} tok)",
            r["summary"],
            {
                "chunk_size": size,
                "num_chunks": r["num_chunks"],
                "map_elapsed_sec": r["map_elapsed_sec"],
                "reduce_elapsed_sec": r["reduce_output"]["reduce_elapsed_sec"],
                "reduce_levels": r["reduce_output"]["reduce_levels"],
                "total_elapsed_sec": r["total_elapsed_sec"],
            },
        )

    records["ablation_shuffled_reduce"] = _pack(
        "Ablation: Shuffled Reduce (1000 tok)",
        ablations["shuffled_reduce"]["summary"],
        {
            "num_chunks": mr_runs[PRIMARY_CHUNK_SIZE]["num_chunks"],
            "reduce_elapsed_sec": ablations["shuffled_reduce"]["reduce_elapsed_sec"],
        },
    )

    records["ablation_overlap_15pct"] = _pack(
        "Ablation: 15% Overlap (1000 tok)",
        ablations["overlap_15pct"]["summary"],
        {
            "num_chunks": ablations["overlap_15pct"]["num_chunks"],
            "total_elapsed_sec": ablations["overlap_15pct"]["total_elapsed_sec"],
        },
    )

    records["ablation_fixed_tokens"] = _pack(
        "Ablation: Fixed-Token Split (1000 tok)",
        ablations["fixed_tokens_1000"]["summary"],
        {
            "num_chunks": ablations["fixed_tokens_1000"]["num_chunks"],
            "total_elapsed_sec": ablations["fixed_tokens_1000"]["total_elapsed_sec"],
        },
    )

    ref_pos_cov = evaluate_positional_coverage(reference, pos_keywords)

    summary_payload = {
        "document_stats": {
            "dataset": doc_data["dataset"],
            "source_index": doc_data["source_index"],
            "doc_tokens": doc_data["doc_tokens"],
            "doc_words": doc_data["doc_words"],
            "ref_tokens": doc_data["ref_tokens"],
            "ref_words": doc_data["ref_words"],
            "context_overflow_ratio": doc_data["context_overflow_ratio"],
        },
        "positional_keywords": pos_keywords,
        "reference_positional_coverage": ref_pos_cov,
        "runs": records,
    }

    out_json = RESULTS_DIR / "metrics_summary.json"
    out_json.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_json}")

    # Print clean comparison table
    print("\n=== ROUGE F1 Comparison (vs Human Reference) ===")
    header = f"{'Method':<38} {'Chunks':>6} {'Time(s)':>8} {'R-1':>7} {'R-2':>7} {'R-L':>7}"
    print(header)
    print("-" * len(header))
    for key, rec in records.items():
        r = rec["rouge"]
        t = rec.get("total_elapsed_sec", rec.get("reduce_elapsed_sec", 0.0))
        print(
            f"{rec['label']:<38} {rec['num_chunks']:>6} {t:>8.1f} "
            f"{r['rouge1']['f1']:>7.2f} {r['rouge2']['f1']:>7.2f} {r['rougeL']['f1']:>7.2f}"
        )

    _plot_rouge_comparison(records)
    _plot_chunk_size_tradeoff(records)
    _plot_position_coverage(ref_pos_cov, records)

    return summary_payload


def _plot_rouge_comparison(records: dict) -> None:
    keys = ["truncated_baseline", "map_reduce_500", "map_reduce_1000", "map_reduce_1500"]
    labels = ["Truncated\nBaseline", "Map-Reduce\n(500 tok)", "Map-Reduce\n(1000 tok)", "Map-Reduce\n(1500 tok)"]
    r1 = [records[k]["rouge"]["rouge1"]["f1"] for k in keys]
    r2 = [records[k]["rouge"]["rouge2"]["f1"] for k in keys]
    rl = [records[k]["rouge"]["rougeL"]["f1"] for k in keys]

    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=180)
    b1 = ax.bar(x - w, r1, w, label="ROUGE-1 F1", color="#2563EB")
    b2 = ax.bar(x, r2, w, label="ROUGE-2 F1", color="#059669")
    b3 = ax.bar(x + w, rl, w, label="ROUGE-L F1", color="#D97706")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylabel("ROUGE F1 Score (%)")
    ax.set_title("Truncated Baseline vs. Map-Reduce ROUGE Scores")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(r1) + 10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "rouge_comparison.png")
    plt.close(fig)


def _plot_chunk_size_tradeoff(records: dict) -> None:
    sizes = CHUNK_SIZES
    r1 = [records[f"map_reduce_{s}"]["rouge"]["rouge1"]["f1"] for s in sizes]
    rl = [records[f"map_reduce_{s}"]["rouge"]["rougeL"]["f1"] for s in sizes]
    times = [records[f"map_reduce_{s}"]["total_elapsed_sec"] for s in sizes]

    fig, ax1 = plt.subplots(figsize=(7.6, 4.2), dpi=180)
    color1 = "#2563EB"
    ax1.plot(sizes, r1, marker="o", linewidth=2, color=color1, label="ROUGE-1 F1")
    ax1.plot(sizes, rl, marker="s", linewidth=2, color="#D97706", label="ROUGE-L F1")
    ax1.set_xlabel("Chunk Size (tokens)")
    ax1.set_ylabel("ROUGE F1 Score (%)", color=color1)
    ax1.set_xticks(sizes)
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    color2 = "#DC2626"
    ax2.plot(sizes, times, marker="^", linestyle="--", linewidth=2, color=color2, label="Total Runtime (s)")
    ax2.set_ylabel("Total Runtime (seconds)", color=color2)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", frameon=False)

    ax1.set_title("Chunk Size Trade-off: Summarization Quality vs. Runtime")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "chunk_size_tradeoff.png")
    plt.close(fig)


def _plot_position_coverage(ref_cov: dict, records: dict) -> None:
    regions = ["beginning", "middle", "end"]
    region_labels = ["Beginning\n(0–33%)", "Middle\n(33–66%)", "End\n(66–100%)"]

    ref_vals = [ref_cov[r]["coverage_pct"] for r in regions]
    base_vals = [records["truncated_baseline"]["positional_coverage"][r]["coverage_pct"] for r in regions]
    mr_vals = [records[f"map_reduce_{PRIMARY_CHUNK_SIZE}"]["positional_coverage"][r]["coverage_pct"] for r in regions]

    x = np.arange(len(regions))
    w = 0.25

    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=180)
    b1 = ax.bar(x - w, ref_vals, w, label="Human Reference", color="#6B7280")
    b2 = ax.bar(x, base_vals, w, label="Truncated Baseline", color="#DC2626")
    b3 = ax.bar(x + w, mr_vals, w, label=f"Map-Reduce ({PRIMARY_CHUNK_SIZE} tok)", color="#2563EB")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylabel("Distinctive Keyword Coverage (%)")
    ax.set_title("Positional Information Coverage (Mitigating 'Lost in the Middle')")
    ax.set_xticks(x)
    ax.set_xticklabels(region_labels)
    ax.set_ylim(0, max(ref_vals + base_vals + mr_vals) + 15)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "position_coverage.png")
    plt.close(fig)


if __name__ == "__main__":
    evaluate_all()
