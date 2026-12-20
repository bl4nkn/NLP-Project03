"""
Central configuration for NLP Project III:
Long Document Summarization & Context Window Management.

All reproducibility parameters (model, quantization, seed, context window,
chunk sizes, and prompts) are defined here so every script and notebook cell
uses the exact same settings.
"""

from pathlib import Path

# Project directories and artifact paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

DOCUMENT_JSON = DATA_DIR / "document.json"
DOCUMENT_TXT = DATA_DIR / "document.txt"
REFERENCE_TXT = DATA_DIR / "reference_summary.txt"

# Dataset settings (GovReport: long US GAO / CRS reports with human-written summaries)
DATASET_NAME = "ccdv/govreport-summarization"
DATASET_SPLIT = "test"
TARGET_MIN_TOKENS = 6500
TARGET_MAX_TOKENS = 9500
DATASET_SEED = 42

# Local LLM (Ollama) settings — zero cloud APIs
MODEL_NAME = "qwen2.5:7b"        # 7.6B parameters, Q4_K_M quantization
QUANTIZATION = "Q4_K_M"
MODEL_MAX_CTX = 32768            # Model architectural maximum context length
OLLAMA_VERSION = "0.40.23"

# Tokenizer used for accurate local token counting (Qwen2.5 BPE, tiktoken fallback)
TOKENIZER_NAME = "Qwen/Qwen2.5-7B-Instruct"

# Fixed generation parameters for reproducibility
GENERATION_SEED = 42
TEMPERATURE = 0.2
NUM_CTX = 2048                   # Deliberately smaller than the ~7-9k token document
MAP_MAX_TOKENS = 220             # Max output tokens per chunk summary (Map phase)
REDUCE_MAX_TOKENS = 550          # Max output tokens for final master summary (Reduce phase)
BASELINE_MAX_TOKENS = 550        # Max output tokens for truncated baseline summary

# Context budget safety margin (leaves room for system prompt, user instructions, and output)
PROMPT_OVERHEAD_TOKENS = 250
BASELINE_INPUT_BUDGET = NUM_CTX - BASELINE_MAX_TOKENS - PROMPT_OVERHEAD_TOKENS  # ~1248 tokens
REDUCE_INPUT_BUDGET = NUM_CTX - REDUCE_MAX_TOKENS - PROMPT_OVERHEAD_TOKENS      # ~1248 tokens

# Chunking experiment settings
PRIMARY_CHUNK_SIZE = 1000
CHUNK_SIZES = [500, 1000, 1500]
DEFAULT_OVERLAP_TOKENS = 0

# Dedicated prompts for Map, Reduce, and Baseline phases
MAP_SYSTEM_PROMPT = (
    "You are an expert technical analyst summarizing a single section of a long report. "
    "Extract the core facts, key entities, quantitative findings, and main arguments from this section. "
    "Be concise, objective, and strictly faithful to the provided text—never invent external facts."
)

MAP_USER_TEMPLATE = (
    "Summarize Section {chunk_index} of {total_chunks} in 4-6 concise, information-dense sentences. "
    "Preserve specific names, numbers, dates, and conclusions mentioned in this section.\n\n"
    "SECTION TEXT:\n{chunk_text}\n\n"
    "SECTION SUMMARY:"
)

REDUCE_SYSTEM_PROMPT = (
    "You are an expert editor synthesizing section-level summaries of a long report into a single, "
    "cohesive executive summary. Integrate key findings from the beginning, middle, and end of the "
    "report without repetition. Stay strictly faithful to the provided section summaries—do not add "
    "unsupported claims or external knowledge."
)

REDUCE_USER_TEMPLATE = (
    "Below are sequential summaries covering all {num_sections} sections of a long report. "
    "Write a well-structured, comprehensive executive summary (around 300-450 words) that captures "
    "the report's background, key findings across all sections, and final conclusions/recommendations.\n\n"
    "SECTION SUMMARIES:\n{combined_summaries}\n\n"
    "FINAL EXECUTIVE SUMMARY:"
)

BASELINE_SYSTEM_PROMPT = (
    "You are an expert technical analyst. Write a clear, factual executive summary based ONLY on "
    "the provided document text. Do not invent information beyond what is given."
)

BASELINE_USER_TEMPLATE = (
    "Write a comprehensive executive summary (around 300-450 words) of the following report:\n\n"
    "REPORT TEXT:\n{document_text}\n\n"
    "EXECUTIVE SUMMARY:"
)
