"""
Local LLM summarization pipeline using Ollama (`qwen2.5:7b`, Q4_K_M).

Implements:
1. Truncated Baseline: summarizes only the document prefix that fits inside `num_ctx`.
2. Map-Reduce Pipeline:
   - Map phase: summarizes each semantic chunk independently.
   - Reduce phase: combines all chunk summaries into a cohesive master summary,
     with automatic hierarchical reduction if combined summaries exceed `REDUCE_INPUT_BUDGET`.
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict
from typing import Any, Dict, List

import ollama

from src.chunking import Chunk, chunk_by_paragraphs, chunk_fixed_tokens
from src.config import (
    BASELINE_INPUT_BUDGET,
    BASELINE_MAX_TOKENS,
    BASELINE_SYSTEM_PROMPT,
    BASELINE_USER_TEMPLATE,
    GENERATION_SEED,
    MAP_MAX_TOKENS,
    MAP_SYSTEM_PROMPT,
    MAP_USER_TEMPLATE,
    MODEL_NAME,
    NUM_CTX,
    REDUCE_INPUT_BUDGET,
    REDUCE_MAX_TOKENS,
    REDUCE_SYSTEM_PROMPT,
    REDUCE_USER_TEMPLATE,
    TEMPERATURE,
)
from src.tokenizer_utils import get_token_counter


def call_ollama(
    system_prompt: str,
    user_prompt: str,
    model: str = MODEL_NAME,
    num_ctx: int = NUM_CTX,
    max_tokens: int = REDUCE_MAX_TOKENS,
    temperature: float = TEMPERATURE,
    seed: int = GENERATION_SEED,
) -> Dict[str, Any]:
    """Run a single deterministic chat completion call against the local Ollama server."""
    t0 = time.perf_counter()
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={
            "temperature": temperature,
            "seed": seed,
            "num_ctx": num_ctx,
            "num_predict": max_tokens,
        },
    )
    elapsed = time.perf_counter() - t0
    content = response["message"]["content"].strip()
    return {
        "text": content,
        "elapsed_sec": round(elapsed, 2),
        "prompt_eval_count": response.get("prompt_eval_count", None),
        "eval_count": response.get("eval_count", None),
    }


def summarize_truncated_baseline(
    document_text: str,
    input_budget: int = BASELINE_INPUT_BUDGET,
    num_ctx: int = NUM_CTX,
    temperature: float = TEMPERATURE,
    seed: int = GENERATION_SEED,
) -> Dict[str, Any]:
    """
    Naive baseline: keep only the beginning of the document that fits within
    `input_budget` tokens (leaving room for prompt + output inside `num_ctx`).
    """
    counter = get_token_counter()
    full_tokens = counter.count(document_text)
    truncated_text, used_tokens = counter.truncate(document_text, input_budget)

    user_prompt = BASELINE_USER_TEMPLATE.format(document_text=truncated_text)
    res = call_ollama(
        system_prompt=BASELINE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        num_ctx=num_ctx,
        max_tokens=BASELINE_MAX_TOKENS,
        temperature=temperature,
        seed=seed,
    )

    return {
        "method": "truncated_baseline",
        "model": MODEL_NAME,
        "num_ctx": num_ctx,
        "temperature": temperature,
        "seed": seed,
        "full_doc_tokens": full_tokens,
        "used_input_tokens": used_tokens,
        "coverage_pct": round(100.0 * used_tokens / max(full_tokens, 1), 2),
        "summary": res["text"],
        "summary_tokens": counter.count(res["text"]),
        "total_elapsed_sec": res["elapsed_sec"],
        "prompt_eval_count": res["prompt_eval_count"],
        "eval_count": res["eval_count"],
    }


def map_phase(
    chunks: List[Chunk],
    num_ctx: int = NUM_CTX,
    temperature: float = TEMPERATURE,
    seed: int = GENERATION_SEED,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Map phase: independently summarize every chunk."""
    counter = get_token_counter()
    total = len(chunks)
    map_outputs: List[Dict[str, Any]] = []

    for chunk in chunks:
        user_prompt = MAP_USER_TEMPLATE.format(
            chunk_index=chunk.index,
            total_chunks=total,
            chunk_text=chunk.text,
        )
        res = call_ollama(
            system_prompt=MAP_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            num_ctx=num_ctx,
            max_tokens=MAP_MAX_TOKENS,
            temperature=temperature,
            seed=seed,
        )
        item = {
            "chunk_index": chunk.index,
            "chunk_tokens": chunk.token_count,
            "position_ratio": chunk.position_ratio,
            "summary": res["text"],
            "summary_tokens": counter.count(res["text"]),
            "elapsed_sec": res["elapsed_sec"],
            "prompt_eval_count": res["prompt_eval_count"],
            "eval_count": res["eval_count"],
        }
        map_outputs.append(item)
        if verbose:
            print(
                f"  [Map {chunk.index}/{total}] "
                f"in={chunk.token_count} tok -> out={item['summary_tokens']} tok "
                f"({item['elapsed_sec']}s)"
            )

    return map_outputs


def _format_summaries_block(summaries: List[str]) -> str:
    """Format a list of section summaries into a numbered text block."""
    return "\n\n".join(
        f"[Section {i}]\n{s}" for i, s in enumerate(summaries, start=1)
    )


def reduce_phase(
    map_outputs: List[Dict[str, Any]],
    num_ctx: int = NUM_CTX,
    reduce_budget: int = REDUCE_INPUT_BUDGET,
    temperature: float = TEMPERATURE,
    seed: int = GENERATION_SEED,
    shuffle_seed: int | None = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Reduce phase: synthesize all Map summaries into one master summary.
    If the combined Map summaries exceed `reduce_budget`, performs hierarchical
    (tree) reduction automatically so nothing overflows `num_ctx`.
    """
    counter = get_token_counter()
    summaries = [item["summary"] for item in map_outputs]

    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        rng.shuffle(summaries)

    reduce_levels = 1
    intermediate_summaries: List[str] = []
    total_reduce_time = 0.0

    combined = _format_summaries_block(summaries)
    combined_tokens = counter.count(combined)

    # Hierarchical Reduce safeguard: compress groups if combined summaries overflow budget
    while combined_tokens > reduce_budget and len(summaries) > 1:
        reduce_levels += 1
        if verbose:
            print(
                f"  [Reduce Level {reduce_levels - 1}] Combined summaries "
                f"({combined_tokens} tok) exceed budget ({reduce_budget} tok); "
                f"running hierarchical grouping..."
            )
        groups: List[List[str]] = []
        current_group: List[str] = []
        current_tok = 0
        for s in summaries:
            s_tok = counter.count(s) + 12
            if current_group and current_tok + s_tok > reduce_budget:
                groups.append(current_group)
                current_group = [s]
                current_tok = s_tok
            else:
                current_group.append(s)
                current_tok += s_tok
        if current_group:
            groups.append(current_group)

        next_summaries: List[str] = []
        for g_idx, grp in enumerate(groups, start=1):
            grp_block = _format_summaries_block(grp)
            grp_prompt = REDUCE_USER_TEMPLATE.format(
                num_sections=len(grp),
                combined_summaries=grp_block,
            )
            res = call_ollama(
                system_prompt=REDUCE_SYSTEM_PROMPT,
                user_prompt=grp_prompt,
                num_ctx=num_ctx,
                max_tokens=MAP_MAX_TOKENS,
                temperature=temperature,
                seed=seed,
            )
            total_reduce_time += res["elapsed_sec"]
            next_summaries.append(res["text"])
            if verbose:
                print(
                    f"    -> Group {g_idx}/{len(groups)} reduced in {res['elapsed_sec']}s "
                    f"({counter.count(res['text'])} tok)"
                )

        intermediate_summaries.extend(next_summaries)
        summaries = next_summaries
        combined = _format_summaries_block(summaries)
        combined_tokens = counter.count(combined)

    # Final Reduce pass
    user_prompt = REDUCE_USER_TEMPLATE.format(
        num_sections=len(summaries),
        combined_summaries=combined,
    )
    final_res = call_ollama(
        system_prompt=REDUCE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        num_ctx=num_ctx,
        max_tokens=REDUCE_MAX_TOKENS,
        temperature=temperature,
        seed=seed,
    )
    total_reduce_time += final_res["elapsed_sec"]

    if verbose:
        print(
            f"  [Final Reduce] in={combined_tokens} tok -> "
            f"out={counter.count(final_res['text'])} tok ({final_res['elapsed_sec']}s)"
        )

    return {
        "summary": final_res["text"],
        "summary_tokens": counter.count(final_res["text"]),
        "reduce_input_tokens": combined_tokens,
        "reduce_levels": reduce_levels,
        "intermediate_summaries": intermediate_summaries,
        "reduce_elapsed_sec": round(total_reduce_time, 2),
        "prompt_eval_count": final_res["prompt_eval_count"],
        "eval_count": final_res["eval_count"],
        "shuffled": shuffle_seed is not None,
    }


def run_map_reduce(
    document_text: str,
    max_chunk_tokens: int = 1000,
    overlap_tokens: int = 0,
    chunker: str = "paragraph",
    num_ctx: int = NUM_CTX,
    temperature: float = TEMPERATURE,
    seed: int = GENERATION_SEED,
    shuffle_seed: int | None = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Execute the full Chunk -> Map -> Reduce summarization pipeline."""
    counter = get_token_counter()
    full_tokens = counter.count(document_text)

    if chunker == "paragraph":
        chunks = chunk_by_paragraphs(
            document_text,
            max_chunk_tokens=max_chunk_tokens,
            overlap_tokens=overlap_tokens,
            counter=counter,
        )
    elif chunker == "fixed_tokens":
        chunks = chunk_fixed_tokens(
            document_text,
            chunk_tokens=max_chunk_tokens,
            overlap_tokens=overlap_tokens,
            counter=counter,
        )
    else:
        raise ValueError(f"Unknown chunker: {chunker}")

    if verbose:
        print(
            f"Running Map-Reduce ({chunker}, max_chunk_tokens={max_chunk_tokens}, "
            f"overlap={overlap_tokens}): {full_tokens} doc tokens -> {len(chunks)} chunks"
        )

    map_outputs = map_phase(
        chunks=chunks,
        num_ctx=num_ctx,
        temperature=temperature,
        seed=seed,
        verbose=verbose,
    )
    map_time = round(sum(m["elapsed_sec"] for m in map_outputs), 2)

    reduce_out = reduce_phase(
        map_outputs=map_outputs,
        num_ctx=num_ctx,
        temperature=temperature,
        seed=seed,
        shuffle_seed=shuffle_seed,
        verbose=verbose,
    )

    return {
        "method": f"map_reduce_{chunker}_{max_chunk_tokens}",
        "model": MODEL_NAME,
        "num_ctx": num_ctx,
        "temperature": temperature,
        "seed": seed,
        "chunker": chunker,
        "max_chunk_tokens": max_chunk_tokens,
        "overlap_tokens": overlap_tokens,
        "full_doc_tokens": full_tokens,
        "num_chunks": len(chunks),
        "chunks_meta": [
            {
                "index": c.index,
                "token_count": c.token_count,
                "position_ratio": c.position_ratio,
            }
            for c in chunks
        ],
        "map_outputs": map_outputs,
        "map_elapsed_sec": map_time,
        "reduce_output": reduce_out,
        "summary": reduce_out["summary"],
        "summary_tokens": reduce_out["summary_tokens"],
        "total_elapsed_sec": round(map_time + reduce_out["reduce_elapsed_sec"], 2),
    }
