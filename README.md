# NLP Project III: Long Document Summarization & Context Window Management

Local Map-Reduce long-document summarization pipeline using open-source `qwen2.5:7b` (`Q4_K_M`) via Ollama (`0.40.23`), overcoming a strict `num_ctx = 2048` context boundary on a `9,027`-token US GAO report (`ccdv/govreport-summarization`, test sample `#8` — **4.41×** larger than `num_ctx`).

## Reproducibility Environment
- **Model:** `qwen2.5:7b` (7.6B parameters, `Q4_K_M` quantization, 32,768 architectural max context)
- **Ollama Version:** `0.40.23` (100% local inference, zero cloud APIs)
- **Python Version:** `3.12.10`
- **Tokenizer:** `Qwen/Qwen2.5-7B-Instruct` BPE (`transformers`, with offline `tiktoken` fallback)
- **Dataset:** `ccdv/govreport-summarization` (`test` split, sample `#8`: GAO CCDF Program-Integrity Report, `9,027` tokens, `480`-word human-written reference summary)
- **Fixed Generation Parameters:** `seed = 42`, `temperature = 0.2`, `num_ctx = 2048`, `map_max_tokens = 220`, `reduce_max_tokens = 550`
- **Chunk Sizes Evaluated:** `500` (19 chunks), `1000` (10 chunks), `1500` (7 chunks) + Defense Ablations (Fixed-token split, 15% overlap, Shuffled Reduce)

## Headline Results (ROUGE F1 vs. Human Reference)
| Method | Chunks | Reduce Levels | Time (s) | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|---:|---:|---:|
| Truncated Baseline (first 1,248 tok = 13.8%) | 1 | 1 | 34.5 | 43.88 | 10.67 | 17.55 |
| Map-Reduce (`500` tok) | 19 | 2 (hierarchical) | 322.9 | **56.92** | 17.14 | 20.47 |
| Map-Reduce (`1000` tok) | 10 | 2 (hierarchical) | 300.8 | 53.61 | 15.97 | 18.73 |
| **Map-Reduce (`1500` tok)** | **7** | **1 (single pass)** | **243.7** | 55.78 | **21.04** | **22.27** |
| Ablation: Shuffled Reduce (`1000` tok) | 10 | 2 | 110.3 | 52.55 | 17.91 | 19.79 |
| Ablation: 15% Overlap (`1000` tok) | 11 | 2 | 355.0 | 51.02 | 14.24 | 20.45 |
| Ablation: Fixed-Token Split (`1000` tok) | 10 | 2 | 361.2 | 49.10 | 15.13 | 18.16 |

## Project Structure
```text
NLP-Project03/
├── data/
│   ├── document.json               # Saved 9,027-token GAO report + metadata
│   ├── document.txt                # Raw source document
│   └── reference_summary.txt       # Human-written GAO reference summary
├── src/
│   ├── config.py                   # Central reproducibility parameters & prompts
│   ├── prepare_data.py             # Dataset loader & deterministic document selection
│   ├── tokenizer_utils.py          # Qwen2.5 BPE token counter & truncation helper
│   ├── chunking.py                 # Semantic paragraph/sentence chunker & fixed-token ablation
│   ├── summarizer.py               # Ollama wrapper, Truncated Baseline, Map-Reduce + Hierarchical Reduce
│   ├── metrics.py                  # ROUGE-1/2/L + Lost-in-the-Middle positional coverage
│   ├── run_experiments.py          # Runs Baseline, Map-Reduce (500/1000/1500), and ablations
│   ├── evaluate_results.py         # Computes ROUGE tables & saves matplotlib plots
│   ├── build_notebook.py           # Generates and executes NLP_Project03.ipynb
│   └── generate_report.py          # Generates max-4-page NLP_Project03_Report.pdf
├── results/                        # Saved JSON outputs, metrics_summary.json, and PNG plots
├── NLP_Project03.ipynb             # Executed Jupyter Notebook (pipeline, evaluation, ablations)
├── NLP_Project03_Report.pdf        # Technical report (PDF, <= 4 pages)
├── requirements.txt
└── README.md
```

## Quick Start
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Start Ollama and ensure qwen2.5:7b is pulled:
ollama pull qwen2.5:7b

# 1. Prepare dataset (already saved in data/)
python -m src.prepare_data

# 2. Run Baseline, Map-Reduce (500/1000/1500), and defense ablations
python -m src.run_experiments

# 3. Compute ROUGE scores, positional coverage, and plots
python -m src.evaluate_results

# 4. Open Jupyter Notebook for interactive exploration
jupyter notebook NLP_Project03.ipynb
```
