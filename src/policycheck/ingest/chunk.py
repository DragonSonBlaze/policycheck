"""S5: chunks for embedding.

chunk text = f"{product} | {section_path} | {heading}" + "\n" + body part.
A body longer than chunk.max_tokens (BAAI/bge-base-en-v1.5 tokenizer) is split at sentence boundaries
("." before an uppercase letter, or ";") into parts of at most max_tokens body tokens. The header is put in
front of every part. No overlap. chunk_id = f"{clause_id}::{ord}" with ord counted from 0.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path

from pydantic import BaseModel

from policycheck.ingest.segment import Clause

TOKENIZER_MODEL = "BAAI/bge-base-en-v1.5"
# Pieces keep their leading whitespace, so joining the pieces gives back the original text.
SENTENCE_UNIT_RE = re.compile(r"(?<=\.)(?=\s+[A-Z])|(?<=;)(?=\s)")
WORD_UNIT_RE = re.compile(r"\s*\S+")

TokenCounter = Callable[[str], int]


class Chunk(BaseModel):
    """One row of data/processed/chunks.jsonl."""

    chunk_id: str
    clause_id: str
    policy_id: str
    doc_type: str
    ord: int
    text: str
    page_start: int
    page_end: int


def bge_token_counter() -> TokenCounter:
    """Token counter with the BAAI/bge-base-en-v1.5 tokenizer. No fallback: the tokenizer must be available."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_MODEL)
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False))


def chunk_header(product: str, clause: Clause) -> str:
    return f"{product} | {clause.section_path} | {clause.heading}"


def _word_pieces(unit: str, count: TokenCounter, max_tokens: int) -> list[str]:
    """Cut one over-long sentence at word boundaries."""
    out: list[str] = []
    cur = ""
    for word in WORD_UNIT_RE.findall(unit):
        if cur and count(cur + word) > max_tokens:
            out.append(cur)
            cur = word
        else:
            cur += word
    if cur:
        out.append(cur)
    return out


def split_body(body: str, count: TokenCounter, max_tokens: int) -> list[str]:
    """Body parts of at most `max_tokens` tokens each, cut at sentence boundaries where possible."""
    if count(body) <= max_tokens:
        return [body]
    units: list[str] = []
    for piece in SENTENCE_UNIT_RE.split(body):
        if not piece:
            continue
        if count(piece) <= max_tokens:
            units.append(piece)
        else:
            units.extend(_word_pieces(piece, count, max_tokens))
    parts: list[str] = []
    cur = ""
    for unit in units:
        candidate = cur + unit
        if cur and count(candidate) > max_tokens:
            parts.append(cur)
            cur = unit
        else:
            cur = candidate
    if cur:
        parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


def build_chunks(
    clauses: Iterable[Clause], products: dict[str, str], count: TokenCounter, max_tokens: int
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for clause in clauses:
        header = chunk_header(products.get(clause.policy_id, clause.policy_id), clause)
        for ord_no, part in enumerate(split_body(clause.text, count, max_tokens)):
            chunks.append(
                Chunk(
                    chunk_id=f"{clause.clause_id}::{ord_no}",
                    clause_id=clause.clause_id,
                    policy_id=clause.policy_id,
                    doc_type=clause.doc_type,
                    ord=ord_no,
                    text=f"{header}\n{part}",
                    page_start=clause.page_start,
                    page_end=clause.page_end,
                )
            )
    return chunks


def write_chunks(chunks: list[Chunk], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk.model_dump(), ensure_ascii=False) + "\n")


def render_chunk_section(clauses: list[Clause], chunks: list[Chunk], count: TokenCounter) -> str:
    """Markdown for the S5 chunk part of segmentation_report.md."""
    lines = ["## S5: Chunks", ""]
    lines.append(
        "| policy | clauses | chunks | clauses split | % split | max body tokens | max chunk tokens (header + body) |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    by_clause: dict[str, int] = {}
    for chunk in chunks:
        by_clause[chunk.clause_id] = by_clause.get(chunk.clause_id, 0) + 1
    policies = sorted({c.policy_id for c in clauses})
    for policy in policies:
        mine = [c for c in clauses if c.policy_id == policy]
        my_chunks = [ch for ch in chunks if ch.policy_id == policy]
        split = sum(1 for c in mine if by_clause.get(c.clause_id, 0) > 1)
        max_chunk = max((count(ch.text) for ch in my_chunks), default=0)
        max_body = max(
            (count(ch.text.split("\n", 1)[1]) for ch in my_chunks if "\n" in ch.text), default=0
        )
        pct = 100.0 * split / len(mine) if mine else 0.0
        lines.append(
            f"| {policy} | {len(mine)} | {len(my_chunks)} | {split} | {pct:.1f}% | {max_body} | {max_chunk} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"
