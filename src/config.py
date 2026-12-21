"""Project configuration and reproducibility parameters."""

from pathlib import Path

# Project directories and artifact paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

DOCUMENT_JSON = DATA_DIR / "document.json"
DOCUMENT_TXT = DATA_DIR / "document.txt"
REFERENCE_TXT = DATA_DIR / "reference_summary.txt"

# Dataset settings
DATASET_NAME = "ccdv/govreport-summarization"
DATASET_SPLIT = "test"
TARGET_MIN_TOKENS = 6500
TARGET_MAX_TOKENS = 9500
DATASET_SEED = 42

# Local LLM (Ollama) settings
MODEL_NAME = "qwen2.5:7b"
QUANTIZATION = "Q4_K_M"
MODEL_MAX_CTX = 32768
OLLAMA_VERSION = "0.40.23"

# Tokenizer settings
TOKENIZER_NAME = "Qwen/Qwen2.5-7B-Instruct"

# Generation parameters
GENERATION_SEED = 42
TEMPERATURE = 0.2
NUM_CTX = 2048
MAP_MAX_TOKENS = 220
REDUCE_MAX_TOKENS = 550
BASELINE_MAX_TOKENS = 550

# Context budget margins
PROMPT_OVERHEAD_TOKENS = 250
BASELINE_INPUT_BUDGET = NUM_CTX - BASELINE_MAX_TOKENS - PROMPT_OVERHEAD_TOKENS
REDUCE_INPUT_BUDGET = NUM_CTX - REDUCE_MAX_TOKENS - PROMPT_OVERHEAD_TOKENS

# Chunking settings
PRIMARY_CHUNK_SIZE = 1000
CHUNK_SIZES = [500, 1000, 1500]
DEFAULT_OVERLAP_TOKENS = 0

# Summarization prompts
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
