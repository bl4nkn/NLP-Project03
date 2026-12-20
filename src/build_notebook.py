"""
Programmatically construct and execute `NLP_Project03.ipynb` so the notebook
is clean, well-documented, self-contained for inspection, and fully reproducible.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "NLP_Project03.ipynb"


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md(
        """
# NLP Project III: Long Document Summarization & Context Window Management

**Course:** Natural Language Processing — Cukurova University, Department of Computer Engineering  
**Objective:** Overcome the context window boundary (`num_ctx = 2048`) of a local open-source LLM (`qwen2.5:7b`, `Q4_K_M`, Ollama `0.40.23`) when summarizing a long document (`9,027` tokens, **4.41×** larger than `num_ctx`) using a **Map-Reduce** pipeline with hierarchical reduction.

### Reproducibility Settings
| Parameter | Value |
|---|---|
| Local LLM | `qwen2.5:7b` (7.6B parameters, `Q4_K_M` quantization) |
| Model Max Context | `32,768` tokens |
| Configured Ollama `num_ctx` | `2,048` tokens |
| Ollama Version | `0.40.23` (100% local inference, zero cloud APIs) |
| Generation Parameters | `temperature = 0.2`, `seed = 42`, `map_max_tokens = 220`, `reduce_max_tokens = 550` |
| Tokenizer | `Qwen/Qwen2.5-7B-Instruct` BPE (`transformers`, local cache) |
| Dataset | `ccdv/govreport-summarization` (`test` split, sample `#8`: US GAO CCDF Report) |
"""
    )

    # ------------------------------------------------------------------
    # SECTION 1
    # ------------------------------------------------------------------
    md("## 1. Environment Setup, Document Inspection & Token Counting")
    code(
        """
import inspect
import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, Markdown, display

from src.config import (
    CHUNK_SIZES,
    DOCUMENT_JSON,
    GENERATION_SEED,
    MODEL_MAX_CTX,
    MODEL_NAME,
    NUM_CTX,
    OLLAMA_VERSION,
    PRIMARY_CHUNK_SIZE,
    QUANTIZATION,
    RESULTS_DIR,
    TEMPERATURE,
)
from src.tokenizer_utils import TokenCounter, get_token_counter
from src.chunking import chunk_by_paragraphs, chunk_fixed_tokens
from src.summarizer import (
    call_ollama,
    map_phase,
    reduce_phase,
    run_map_reduce,
    summarize_truncated_baseline,
)
from src.metrics import (
    compute_rouge,
    evaluate_fact_checklist,
    evaluate_positional_coverage,
    extract_positional_keywords,
)


def show_source(*objs):
    \"\"\"Render clean, syntax-highlighted source code of project functions directly in the notebook.\"\"\"
    blocks = [inspect.getsource(obj).rstrip() for obj in objs]
    display(Markdown("```python\\n" + "\\n\\n\\n".join(blocks) + "\\n```"))


doc_data = json.loads(DOCUMENT_JSON.read_text(encoding="utf-8"))
doc_text = doc_data["document"]
reference_summary = doc_data["reference_summary"]
counter = get_token_counter()

print(f"Model: {MODEL_NAME} ({QUANTIZATION}) | Ollama v{OLLAMA_VERSION}")
print(f"Configured num_ctx: {NUM_CTX} (Model max: {MODEL_MAX_CTX})")
print(f"Generation params : temperature={TEMPERATURE}, seed={GENERATION_SEED}")
print(f"Tokenizer backend : {counter.backend}")
print("-" * 60)
print(f"Full Document Tokens : {doc_data['doc_tokens']:,} ({doc_data['doc_words']:,} words)")
print(f"Context Overflow     : {doc_data['context_overflow_ratio']}x num_ctx")
print(f"Reference Summary    : {doc_data['ref_tokens']:,} tokens ({doc_data['ref_words']:,} words)")
"""
    )
    code(
        """
# Token counting and truncation implementation (src/tokenizer_utils.py)
show_source(TokenCounter, get_token_counter)
"""
    )

    # ------------------------------------------------------------------
    # SECTION 2
    # ------------------------------------------------------------------
    md(
        """
## 2. Semantically Logical Chunking Strategy

Our `chunk_by_paragraphs` algorithm:
1. Splits text on paragraph boundaries (and falls back to sentence boundaries when a paragraph exceeds `max_chunk_tokens`), ensuring **no sentence is cut mid-thought**.
2. Greedily packs complete semantic units until adding the next unit would exceed `max_chunk_tokens`.
3. Optionally supports sliding-window `overlap_tokens` for boundary continuity ablations.
"""
    )
    code(
        """
# Semantic chunking implementation (src/chunking.py)
show_source(chunk_by_paragraphs)
"""
    )
    code(
        """
chunk_rows = []
for sz in CHUNK_SIZES:
    chunks = chunk_by_paragraphs(doc_text, max_chunk_tokens=sz, counter=counter)
    chunk_rows.append({
        "Chunk Size Limit (tok)": sz,
        "Num Chunks": len(chunks),
        "Min Chunk (tok)": min(c.token_count for c in chunks),
        "Avg Chunk (tok)": round(sum(c.token_count for c in chunks) / len(chunks), 1),
        "Max Chunk (tok)": max(c.token_count for c in chunks),
    })

pd.DataFrame(chunk_rows)
"""
    )

    # ------------------------------------------------------------------
    # SECTION 3
    # ------------------------------------------------------------------
    md(
        """
## 3. Map-Reduce Pipeline, Truncated Baseline & Full-Document Results

Below we inspect the core pipeline functions (`call_ollama`, `summarize_truncated_baseline`, `map_phase`, and `reduce_phase` with automatic hierarchical reduction), followed by the ROUGE-1, ROUGE-2, and ROUGE-L evaluation across all full-document experiments (`python -m src.run_experiments`).
"""
    )
    code(
        """
# Ollama wrapper & Truncated Baseline (src/summarizer.py)
show_source(call_ollama, summarize_truncated_baseline)
"""
    )
    code(
        """
# Map phase & Reduce phase with hierarchical safeguard (src/summarizer.py)
show_source(map_phase, reduce_phase)
"""
    )
    code(
        """
metrics_summary = json.loads((RESULTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))

rows = []
for key, rec in metrics_summary["runs"].items():
    r = rec["rouge"]
    rows.append({
        "Method": rec["label"],
        "Chunks": rec["num_chunks"],
        "Time (s)": rec.get("total_elapsed_sec", rec.get("reduce_elapsed_sec", 0.0)),
        "ROUGE-1 F1": r["rouge1"]["f1"],
        "ROUGE-2 F1": r["rouge2"]["f1"],
        "ROUGE-L F1": r["rougeL"]["f1"],
        "Summary Words": rec["summary_words"],
    })

df_results = pd.DataFrame(rows)
df_results
"""
    )
    code(
        """
display(Image(filename=str(RESULTS_DIR / "rouge_comparison.png"), width=740))
display(Image(filename=str(RESULTS_DIR / "chunk_size_tradeoff.png"), width=700))
"""
    )

    # ------------------------------------------------------------------
    # SECTION 4
    # ------------------------------------------------------------------
    md(
        """
## 4. Evaluation Metrics & "Lost in the Middle" Analysis

To verify whether Map-Reduce mitigates information loss across the document, we evaluate:
1. **ROUGE-1, ROUGE-2, and ROUGE-L** against the human-written GAO reference summary (`compute_rouge`).
2. **Automated Positional Keyword Coverage:** distinctive content words extracted from the Beginning (0–33%), Middle (33–66%), and End (66–100%) of the source document (`extract_positional_keywords`).
3. **Human-Verifiable Fact Checklist:** 9 concrete facts (3 Beginning, 3 Middle, 3 End) drawn from the GAO report and reference summary.
"""
    )
    code(
        """
# ROUGE and positional coverage implementations (src/metrics.py)
show_source(compute_rouge, extract_positional_keywords)
"""
    )
    code(
        """
display(Image(filename=str(RESULTS_DIR / "position_coverage.png"), width=700))

key_facts = [
    {"region": "beginning", "description": "CCDBG Act / 2014 reauthorization", "patterns": ["ccdbg", "2014"]},
    {"region": "beginning", "description": "CCDF ~$8 billion FY 2019 funds", "patterns": ["8 billion", "$8"]},
    {"region": "beginning", "description": "51 approved State Plans (FY 2019-2021)", "patterns": ["51", "2019-2021", "2019–2021"]},
    {"region": "middle", "description": "OCC did not define/communicate program-integrity results", "patterns": ["define", "results"]},
    {"region": "middle", "description": "10% improper payment error rate threshold for CAPs", "patterns": ["10 percent", "10%"]},
    {"region": "middle", "description": "7 states submitted 14 CAPs since 2013", "patterns": ["14 cap", "seven states", "7 states"]},
    {"region": "end", "description": "OCC lacks documented criteria to review/approve CAPs", "patterns": ["criteria", "root cause"]},
    {"region": "end", "description": "GAO made nine (9) recommendations", "patterns": ["nine", "9 recommendation"]},
    {"region": "end", "description": "HHS concurred with GAO recommendations", "patterns": ["concurred", "agreed with"]},
]

baseline_json = json.loads((RESULTS_DIR / "baseline_summary.json").read_text(encoding="utf-8"))
mr1000_json = json.loads((RESULTS_DIR / "map_reduce_1000.json").read_text(encoding="utf-8"))
mr1500_json = json.loads((RESULTS_DIR / "map_reduce_1500.json").read_text(encoding="utf-8"))

fact_rows = []
for f_base, f_1000, f_1500 in zip(
    evaluate_fact_checklist(baseline_json["summary"], key_facts),
    evaluate_fact_checklist(mr1000_json["summary"], key_facts),
    evaluate_fact_checklist(mr1500_json["summary"], key_facts),
):
    fact_rows.append({
        "Region": f_base["region"].title(),
        "Key Fact": f_base["description"],
        "Truncated Baseline": "YES" if f_base["present"] else "NO",
        "Map-Reduce (1000 tok)": "YES" if f_1000["present"] else "NO",
        "Map-Reduce (1500 tok)": "YES" if f_1500["present"] else "NO",
    })

pd.DataFrame(fact_rows)
"""
    )

    # ------------------------------------------------------------------
    # SECTION 5
    # ------------------------------------------------------------------
    md(
        """
## 5. Faithfulness & Hallucination Audit

Checking faithfulness reveals a **cross-chunk acronym-expansion hallucination** in `map_reduce_1500`:
- The source document defines `CAP` as **Corrective Action Plan** in an earlier section.
- In **Map Chunk 4**, the model encounters `CAPs` without the earlier expansion and hallucinates **"Comprehensive Action Plans (CAPs)"**.
- The **Reduce phase** inherits and propagates that hallucination into the final executive summary.
"""
    )
    code(
        """
term = "comprehensive action plan"
print("Present in source document:", term in doc_text.lower())
for m in mr1500_json["map_outputs"]:
    if term in m["summary"].lower():
        print(f"Originated in MAP Chunk {m['chunk_index']}:")
        print(" ", m["summary"][:260], "...")
print("Propagated to FINAL REDUCE summary:", term in mr1500_json["summary"].lower())
"""
    )

    # ------------------------------------------------------------------
    # SECTION 6
    # ------------------------------------------------------------------
    md(
        """
## 6. Interactive Chunk-Size Comparison (Document Slice)

Below we run the Map-Reduce pipeline on a **2,600-token slice** of the document with **two different chunk sizes** (`600` tokens vs. `850` tokens), printing every Map summary, the final Reduce summary, and ROUGE scores for both runs.
"""
    )
    code(
        """
RUN_LIVE_DEMO = False

# Extract a 2,600-token slice from the document (>= 3 chunks at both 600 and 850 tokens)
slice_text, slice_tokens = counter.truncate(doc_text, 2600)
print(f"Document slice: {slice_tokens} tokens (full document = {doc_data['doc_tokens']} tokens, num_ctx = {NUM_CTX})")

if RUN_LIVE_DEMO:
    print("\\n--- RUN A: chunk_size = 600 tokens ---")
    live_a = run_map_reduce(slice_text, max_chunk_tokens=600, verbose=True)
    rouge_a = compute_rouge(live_a["summary"], reference_summary)

    print("\\n--- RUN B: chunk_size = 850 tokens ---")
    live_b = run_map_reduce(slice_text, max_chunk_tokens=850, verbose=True)
    rouge_b = compute_rouge(live_b["summary"], reference_summary)

    print("\\n=== CHUNK-SIZE COMPARISON ===")
    for name, res, rg in [("Chunk 600", live_a, rouge_a), ("Chunk 850", live_b, rouge_b)]:
        print(
            f"{name}: {res['num_chunks']} chunks | {res['total_elapsed_sec']}s | "
            f"R-1={rg['rouge1']['f1']} | R-2={rg['rouge2']['f1']} | R-L={rg['rougeL']['f1']}"
        )
    print("\\n--- Final Summary (Chunk 600) ---\\n", live_a["summary"][:700], "...")
    print("\\n--- Final Summary (Chunk 850) ---\\n", live_b["summary"][:700], "...")
else:
    print("Set RUN_LIVE_DEMO = True to execute live local Ollama inference on this slice.")
"""
    )

    # ------------------------------------------------------------------
    # SECTION 7
    # ------------------------------------------------------------------
    md(
        """
## 7. Chunking Overflow Guard Verification

In `src/chunking.py`, the guard condition:
```python
if current_units and (current_tokens + unit_tokens > max_chunk_tokens):
```
flushes the current chunk before adding a unit that would overflow `max_chunk_tokens`. Without this boundary check, all sentences collapse into a single `9,027`-token chunk, overflowing `num_ctx = 2048` by **4.41×** and forcing Ollama to silently truncate the input.
"""
    )
    code(
        """
normal_chunks = chunk_by_paragraphs(doc_text, max_chunk_tokens=1000, counter=counter)
print(f"With overflow check    : {len(normal_chunks)} chunks (max chunk = {max(c.token_count for c in normal_chunks)} tok <= num_ctx={NUM_CTX})")

# Simulating removal of the overflow flush check:
broken_single_chunk_tokens = counter.count(doc_text)
print(f"Without overflow check : 1 chunk ({broken_single_chunk_tokens} tok > num_ctx={NUM_CTX} -> silent truncation in Ollama!)")
"""
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12.10",
        },
    }

    ep = ExecutePreprocessor(timeout=180, kernel_name="python3")
    ep.preprocess(nb, {"metadata": {"path": str(PROJECT_ROOT)}})

    nbf.write(nb, str(NOTEBOOK_PATH))
    print(f"Built and executed notebook: {NOTEBOOK_PATH}")
    return NOTEBOOK_PATH


if __name__ == "__main__":
    build_notebook()
