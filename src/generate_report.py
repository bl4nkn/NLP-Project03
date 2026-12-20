"""
Generate a clean, academic, max-4-page technical report PDF (`NLP_Project03_Report.pdf`)
using ReportLab with DejaVuSans fonts (full UTF-8 glyph support) and embedded plots.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import (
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_PDF = PROJECT_ROOT / "NLP_Project03_Report.pdf"

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVu", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Mono", str(FONT_DIR / "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily(
    "DejaVu",
    normal="DejaVu",
    bold="DejaVu-Bold",
    italic="DejaVu-Oblique",
    boldItalic="DejaVu-Bold",
)


def build_report() -> Path:
    metrics = json.loads((RESULTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    runs = metrics["runs"]
    ds = metrics["document_stats"]
    ref_pos = metrics["reference_positional_coverage"]

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title="NLP Project III: Long Document Summarization & Context Window Management",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        fontName="DejaVu-Bold",
        fontSize=14.5,
        leading=18,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#111827"),
        spaceAfter=3,
    )
    s_sub = ParagraphStyle(
        "SubCustom",
        parent=styles["Normal"],
        fontName="DejaVu",
        fontSize=8.8,
        leading=12,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#4B5563"),
        spaceAfter=8,
    )
    s_h1 = ParagraphStyle(
        "H1Custom",
        parent=styles["Heading1"],
        fontName="DejaVu-Bold",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=8,
        spaceAfter=4,
    )
    s_body = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontName="DejaVu",
        fontSize=8.6,
        leading=12.4,
        alignment=TA_JUSTIFY,
        textColor=colors.HexColor("#1F2937"),
        spaceAfter=4.5,
    )
    s_bullet = ParagraphStyle(
        "BulletCustom",
        parent=s_body,
        leftIndent=10,
        bulletIndent=3,
        spaceAfter=2.5,
    )
    s_cap = ParagraphStyle(
        "CapCustom",
        parent=styles["Normal"],
        fontName="DejaVu-Oblique",
        fontSize=7.8,
        leading=10,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#4B5563"),
        spaceBefore=2,
        spaceAfter=6,
    )

    story = []

    # Header
    story.append(
        Paragraph(
            "NLP Project III: Long Document Summarization &amp; Context Window Management",
            s_title,
        )
    )
    story.append(
        Paragraph(
            "Cukurova University — Department of Computer Engineering | Natural Language Processing | December 2026",
            s_sub,
        )
    )

    # 1. Objective & Reproducibility
    story.append(Paragraph("1. Objective &amp; Reproducibility Setup", s_h1))
    story.append(
        Paragraph(
            "Local open-source Large Language Models (LLMs) operate under strict hardware and context-window "
            "constraints. When an input document exceeds the configured context length (<font name='DejaVu-Mono'>num_ctx</font>), "
            "naive single-pass inference silently truncates the text, discarding critical findings from the middle and end of the document. "
            "In this project, we design, implement, and evaluate a fully local <b>Map-Reduce summarization pipeline</b> with an automatic "
            "<b>hierarchical Reduce safeguard</b> using Ollama, and compare it quantitatively and qualitatively against a naive truncated baseline.",
            s_body,
        )
    )

    env_table_data = [
        ["Parameter", "Configuration", "Parameter", "Configuration"],
        ["Local LLM", f"{MODEL_NAME} (7.6B, {QUANTIZATION})", "Ollama Version", f"{OLLAMA_VERSION} (100% local)"],
        ["Configured num_ctx", f"{NUM_CTX} tokens (Max: {MODEL_MAX_CTX:,})", "Generation Params", f"temp={TEMPERATURE}, seed={GENERATION_SEED}"],
        ["Source Dataset", f"{ds['dataset']} (test #{ds['source_index']})", "Tokenizer", "Qwen2.5-7B-Instruct BPE"],
        ["Document Length", f"{ds['doc_tokens']:,} tokens ({ds['context_overflow_ratio']}x num_ctx)", "Reference Summary", f"{ds['ref_tokens']} tokens ({ds['ref_words']} words)"],
    ]
    t_env = Table(env_table_data, colWidths=[31 * mm, 57 * mm, 33 * mm, 57 * mm])
    t_env.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "DejaVu-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "DejaVu"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.6),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F4F6")]),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    story.append(t_env)
    story.append(Spacer(1, 5))

    # 2. Methodology
    story.append(Paragraph("2. Pipeline Architecture &amp; Engineering Design", s_h1))
    story.append(
        Paragraph(
            "We evaluate on a real US Government Accountability Office (GAO) report from <i>GovReport</i> "
            "(sample #8: federal oversight of the Child Care and Development Fund, CCDF). At <b>9,027 tokens</b>, "
            "the report exceeds our configured <font name='DejaVu-Mono'>num_ctx = 2048</font> by <b>4.41x</b>, while providing "
            "a 480-word human-written executive summary covering background, middle audit findings, and final GAO recommendations.",
            s_body,
        )
    )
    story.append(
        Paragraph(
            "<b>• Semantic Chunking (<font name='DejaVu-Mono'>src/chunking.py</font>):</b> Splits the document along paragraph boundaries "
            "and falls back to sentence boundaries when a paragraph exceeds <font name='DejaVu-Mono'>max_chunk_tokens</font>, greedily packing "
            "complete sentences without cutting mid-thought. We test chunk sizes of <b>500</b> (19 chunks), <b>1,000</b> (10 chunks), "
            "and <b>1,500</b> (7 chunks) tokens, plus ablations with 15% overlap and naive fixed-token slicing.",
            s_bullet,
        )
    )
    story.append(
        Paragraph(
            "<b>• Map Phase (<font name='DejaVu-Mono'>src/summarizer.py</font>):</b> Summarizes each chunk independently using a dedicated "
            "extraction-focused prompt (<font name='DejaVu-Mono'>num_predict = 220</font>) that preserves names, figures, and findings.",
            s_bullet,
        )
    )
    story.append(
        Paragraph(
            "<b>• Reduce Phase with Hierarchical Safeguard:</b> Combines all Map summaries into a master executive summary "
            "(<font name='DejaVu-Mono'>num_predict = 550</font>). Whenever combined Map summaries exceed the safe Reduce input budget "
            "(<font name='DejaVu-Mono'>1,248</font> tokens, reserving room for prompt and output inside <font name='DejaVu-Mono'>num_ctx = 2048</font>), "
            "our pipeline automatically performs tree-structured intermediate grouping before the final Reduce pass.",
            s_bullet,
        )
    )
    story.append(
        Paragraph(
            "<b>• Truncated Baseline:</b> Keeps only the first <b>1,248 tokens (13.83%)</b> of the document so prompt + input + output "
            "fit cleanly within <font name='DejaVu-Mono'>num_ctx = 2048</font>, summarizing in a single LLM call.",
            s_bullet,
        )
    )

    # 3. Quantitative Evaluation
    story.append(Paragraph("3. Quantitative Results (ROUGE-1, ROUGE-2, ROUGE-L)", s_h1))

    res_rows = [["Method", "Chunks", "Reduce Lvls", "Time (s)", "ROUGE-1", "ROUGE-2", "ROUGE-L"]]
    order = [
        "truncated_baseline",
        "map_reduce_500",
        "map_reduce_1000",
        "map_reduce_1500",
        "ablation_shuffled_reduce",
        "ablation_overlap_15pct",
        "ablation_fixed_tokens",
    ]
    for k in order:
        rec = runs[k]
        rg = rec["rouge"]
        t_val = rec.get("total_elapsed_sec", rec.get("reduce_elapsed_sec", 0.0))
        lvls = str(rec.get("reduce_levels", 1 if "baseline" in k else 2))
        res_rows.append(
            [
                rec["label"],
                str(rec["num_chunks"]),
                lvls,
                f"{t_val:.1f}",
                f"{rg['rouge1']['f1']:.2f}",
                f"{rg['rouge2']['f1']:.2f}",
                f"{rg['rougeL']['f1']:.2f}",
            ]
        )

    t_res = Table(res_rows, colWidths=[63 * mm, 16 * mm, 21 * mm, 18 * mm, 20 * mm, 20 * mm, 20 * mm])
    t_res.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "DejaVu-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "DejaVu"),
                ("FONTNAME", (0, 4), (-1, 4), "DejaVu-Bold"),
                ("BACKGROUND", (0, 4), (-1, 4), colors.HexColor("#DBEAFE")),
                ("FONTSIZE", (0, 0), (-1, -1), 7.6),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
                ("TOPPADDING", (0, 0), (-1, -1), 3.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
            ]
        )
    )
    story.append(t_res)
    story.append(Spacer(1, 5))

    story.append(
        Paragraph(
            "<b>Key Finding — Every Map-Reduce configuration decisively outperforms the Truncated Baseline:</b> "
            "ROUGE-1 increases from <b>43.88</b> to <b>53.61–56.92</b> (+9.7 to +13.0 points), ROUGE-2 nearly doubles from "
            "<b>10.67</b> to <b>21.04</b> (at 1,500 tokens), and ROUGE-L improves from <b>17.55</b> to <b>22.27</b>. "
            "Surprisingly, <b>1,500-token chunks</b> achieved both the highest ROUGE-2/ROUGE-L and the fastest Map-Reduce runtime "
            "(<b>243.7s</b> vs. 300.8s at 1,000 tokens). The reason is architectural: 7 chunks produce 1,057 combined Map tokens, "
            "fitting into a <b>single-level Reduce pass</b>, whereas 10 chunks (1,467 tokens) and 19 chunks (2,700 tokens) trigger "
            "a 2-level hierarchical compression that adds latency and introduces secondary summarization loss.",
            s_body,
        )
    )

    story.append(
        KeepTogether(
            [
                Image(str(RESULTS_DIR / "rouge_comparison.png"), width=155 * mm, height=82 * mm),
                Paragraph("Figure 1: ROUGE-1, ROUGE-2, and ROUGE-L F1 comparison across Truncated Baseline and Map-Reduce chunk sizes.", s_cap),
            ]
        )
    )

    story.append(
        KeepTogether(
            [
                Image(str(RESULTS_DIR / "chunk_size_tradeoff.png"), width=148 * mm, height=79 * mm),
                Paragraph("Figure 2: Trade-off between chunk size, summarization quality (ROUGE-1 / ROUGE-L), and total local runtime.", s_cap),
            ]
        )
    )

    # 4. Lost in the Middle & Faithfulness
    story.append(Paragraph("4. 'Lost in the Middle' Analysis &amp; Faithfulness Audit", s_h1))
    story.append(
        Paragraph(
            "Prior work (Liu et al., 2023) shows that LLMs attend strongly to the beginning and end of long contexts while "
            "neglecting the middle. We tested positional retention by measuring (a) distinctive keyword coverage across the "
            "Beginning (0–33%), Middle (33–66%), and End (66–100%) thirds, and (b) a 9-fact checklist drawn from the GAO report. "
            f"The Truncated Baseline captured <b>{runs['truncated_baseline']['positional_coverage']['beginning']['coverage_pct']:.0f}%</b> "
            f"of beginning keywords (3/3 facts) but collapsed to <b>{runs['truncated_baseline']['positional_coverage']['middle']['coverage_pct']:.0f}%</b> "
            f"in the middle (0/3 facts) and <b>{runs['truncated_baseline']['positional_coverage']['end']['coverage_pct']:.0f}%</b> at the end (0/3 facts). "
            f"In contrast, Map-Reduce (1,500 tokens) achieved <b>{runs['map_reduce_1500']['positional_coverage']['beginning']['coverage_pct']:.0f}%</b> beginning, "
            f"<b>{runs['map_reduce_1500']['positional_coverage']['middle']['coverage_pct']:.0f}%</b> middle (3/3 middle facts, including the 10% improper-payment "
            "threshold and 7 states / 14 CAPs), and <b>8%</b> end coverage (7/9 facts total), effectively mitigating the Lost in the Middle effect.",
            s_body,
        )
    )

    story.append(
        KeepTogether(
            [
                Image(str(RESULTS_DIR / "position_coverage.png"), width=146 * mm, height=78 * mm),
                Paragraph("Figure 3: Distinctive keyword coverage across Beginning (0–33%), Middle (33–66%), and End (66–100%) document thirds.", s_cap),
            ]
        )
    )

    story.append(Paragraph("5. Ablation Insights &amp; Hallucination Case Study", s_h1))
    story.append(
        Paragraph(
            "<b>• Fixed-Token vs. Semantic Chunking (C1):</b> Slicing raw tokens mid-sentence dropped ROUGE-1 from 53.61 to <b>49.10</b> "
            "and increased runtime to 361.2s, confirming that broken sentence boundaries degrade Map comprehension.",
            s_bullet,
        )
    )
    story.append(
        Paragraph(
            "<b>• 15% Overlap (C2):</b> Added 1 extra chunk (+54.2s runtime) and slightly reduced ROUGE-1 (51.02) and ROUGE-2 (14.24) "
            "as repeated boundary facts competed for the 220-token Map output budget, though ROUGE-L improved modestly (20.45 vs. 18.73).",
            s_bullet,
        )
    )
    story.append(
        Paragraph(
            "<b>• Order Sensitivity in Reduce (F1):</b> Shuffling Map summaries before Reduce shifted ROUGE-1 (53.61 → 52.55), "
            "ROUGE-2 (15.97 → 17.91), and ROUGE-L (18.73 → 19.79), proving that Reduce is order-sensitive due to positional attention "
            "and hierarchical group boundaries.",
            s_bullet,
        )
    )
    story.append(
        Paragraph(
            "<b>• Faithfulness / Acronym Hallucination (E1):</b> Manual verification uncovered an informative failure mode in "
            "Map-Reduce (1,500 tokens): the summary referred to <i>'Comprehensive Action Plans (CAPs)'</i>, whereas the source document "
            "defines CAP as <b>Corrective Action Plans</b>. Tracing intermediate artifacts proved this hallucination <b>originated in Map Chunk 4</b> "
            "(where 'CAPs' appeared without its earlier Chunk 1–2 definition) and was blindly propagated by Reduce. This highlights a core "
            "limitation of independent chunking—loss of cross-chunk coreference and glossary definitions—which could be mitigated by injecting "
            "a lightweight entity/acronym glossary into every Map prompt.",
            s_bullet,
        )
    )

    doc.build(story)
    print(f"Generated technical report: {OUT_PDF}")
    return OUT_PDF


if __name__ == "__main__":
    build_report()
