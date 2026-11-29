"""Reviewer stress tests for S1-S3 (written by Claude at the S3 checkpoint).

Two kinds of tests:
- Synthetic unit tests that pin down cleaning behaviour on tricky inputs seen in the real corpus.
- Corpus tests that run against data/raw + data/processed and skip if those files are absent.

A failing test here is a review finding. Fix the code, never the threshold.
"""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from collections import Counter
from pathlib import Path

import pymupdf
import pytest

from policycheck.ingest.clean import (
    c1_normalize_unicode,
    c2_remove_repeated_headers_footers,
    c5_fix_hyphenation,
    c6_unwrap_lines,
    c7_normalize_whitespace,
    clean_document,
    normalize_hf_line,
)
from policycheck.ingest.extract import extract_pdf
from policycheck.ingest.fetch import load_manifest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
MANIFEST = DATA / "manifest.csv"


def _text_pipeline(text: str) -> str:
    """C5 -> C6 -> C7, the per-page text stages after header/footer removal."""
    return c7_normalize_whitespace(c6_unwrap_lines(c5_fix_hyphenation(text)))


def _ok_rows():
    return [r for r in load_manifest(MANIFEST) if r.status.lower().startswith("ok")]


def _pages(policy_id: str, doc_type: str) -> list[dict]:
    path = PROCESSED / f"{policy_id}__{doc_type}.pages.jsonl"
    if not path.exists():
        pytest.skip(f"{path.name} not generated")
    return [json.loads(line) for line in path.open(encoding="utf-8")]


needs_corpus = pytest.mark.skipif(
    not PROCESSED.exists() or not any(PROCESSED.glob("*.pages.jsonl")),
    reason="run `policycheck ingest clean` first",
)

# ---------------------------------------------------------------------------
# Synthetic unit tests
# ---------------------------------------------------------------------------


def test_c1_keeps_rupee_percent_and_fixes_ligature():
    out = c1_normalize_unicode("Room rent ₹5,000 or 1% of Sum Insured; ﬁxed beneﬁt")
    assert "₹5,000" in out and "1%" in out and "fixed benefit" in out


def test_quantity_at_line_start_is_unwrapped_not_a_clause_marker():
    # Real corpus: "36 months prior to the date of commencement", "30 days of discharge".
    text = "Claims must be intimated to Us within\n30 days of discharge from the Hospital."
    assert _text_pipeline(text) == (
        "Claims must be intimated to Us within 30 days of discharge from the Hospital."
    )


def test_quantity_line_after_waiting_period_phrase_is_unwrapped():
    text = "Expenses related to the treatment of a pre-existing Disease until the expiry of\n36 months of continuous coverage."
    assert "\n" not in _text_pipeline(text)


def test_real_numbered_clause_still_starts_new_line():
    text = "as defined above.\n22. End Stage Liver Failure: means a persistent condition"
    assert _text_pipeline(text).splitlines()[1].startswith("22. End Stage Liver Failure")


def test_dotted_section_number_still_starts_new_line():
    text = "the waiting period applies to\n4.2 Specific Waiting Period"
    assert _text_pipeline(text).splitlines()[-1].startswith("4.2 Specific Waiting Period")


def test_article_A_after_lowercase_line_is_unwrapped():
    # "A " must not be mistaken for lettered section "A".
    text = "the amount shall be paid to\nA registered nominee of the Insured Person."
    assert _text_pipeline(text) == "the amount shall be paid to A registered nominee of the Insured Person."


def test_lettered_section_marker_still_starts_new_line():
    text = "end of section.\nB.1 - Standard Definitions"
    assert _text_pipeline(text).splitlines()[-1].startswith("B.1 - Standard Definitions")


def test_hyphen_break_before_capitalised_word_is_joined():
    # Real corpus: HDFC "Pre- Existing" (3x).
    assert "Pre-Existing Disease" in _text_pipeline("any Pre-\nExisting Disease shall be covered")


def test_hyphen_break_with_keep_prefix_has_no_space():
    # Real corpus: Bajaj "co- payment", ABHI "Self- inflicted", ICICI "Non- Network".
    out = _text_pipeline("subject to a co-\npayment of 20% and Self-\ninflicted injury in a Non-\nNetwork Hospital")
    assert "co-payment" in out and "Self-inflicted" in out and "Non-Network" in out


def test_c2_removes_every_line_of_a_six_line_footer():
    # Real corpus: ICICI's footer is 6 lines; only the last 3 were removed.
    footer = [
        "ICICI Lombard General Insurance Company Limited",
        "IRDA Reg. No. 115 CIN: L67200MH2000PLC129408 UIN: ICIHLIP25039V022425",
        "Mailing Address: Registered Office Address: Toll free no: 1800 2666",
        "601 & 602, 6th Floor, Interface 16, ICICI Lombard House",
        "New Linking Road, Malad (West) Off Veer Savarkar Road",
        "Mumbai - 400 064 Prabhadevi, Mumbai 400 025 Website : www.icicilombard.com",
    ]
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
    pages = [f"Clause {w} covers room rent for {w} cases.\nMore body about {w} benefits here." + "\n" + "\n".join(footer) for w in words]
    cleaned, _ = c2_remove_repeated_headers_footers(pages)
    for page in cleaned:
        assert "ICICI Lombard General Insurance" not in page
        assert "IRDA Reg. No." not in page
        assert "Clause" in page


def test_c2_keeps_repeated_line_that_only_appears_mid_page():
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
    pages = ["\n".join([f"{w} line {k}" for k in "abcdefg"] + ["Not Applicable"] + [f"{w} tail {k}" for k in "abcdefg"]) for w in words]
    cleaned, _ = c2_remove_repeated_headers_footers(pages)
    assert all("Not Applicable" in p for p in cleaned)


def test_text_pipeline_is_idempotent():
    text = "Claims within\n30 days.\n\n22. Hospital: means an institution\n(a) has 10 beds;\n(b) has a doctor"
    once = _text_pipeline(text)
    assert _text_pipeline(once) == once


# ---------------------------------------------------------------------------
# Corpus tests
# ---------------------------------------------------------------------------


@needs_corpus
def test_every_ok_document_processed_with_manifest_page_count():
    for row in _ok_rows():
        pages = _pages(row.policy_id, row.doc_type)
        assert len(pages) == row.pages, f"{row.policy_id}/{row.doc_type}: {len(pages)} pages vs manifest {row.pages}"


@needs_corpus
def test_no_repeated_boilerplate_line_survives():
    """A long line that recurs on >= 40% of pages after cleaning is boilerplate we missed."""
    problems = []
    for row in _ok_rows():
        pages = _pages(row.policy_id, row.doc_type)
        if len(pages) < 5:
            continue
        per_page: Counter[str] = Counter()
        for p in pages:
            for norm in {normalize_hf_line(ln) for ln in p["text_clean"].splitlines()}:
                if len(norm) >= 30:
                    per_page[norm] += 1
        for norm, count in per_page.items():
            if count >= 0.4 * len(pages):
                problems.append(f"{row.policy_id}/{row.doc_type} ({count}/{len(pages)}): {norm[:90]}")
    assert not problems, "\n".join(problems[:15])


@needs_corpus
def test_no_line_starts_with_a_wrapped_quantity():
    pat = re.compile(r"^\d{1,3}\s+(days?|months?|years?|hours?|consecutive|lakhs?)\b", re.I)
    hits = []
    for row in _ok_rows():
        for p in _pages(row.policy_id, row.doc_type):
            hits += [f"{row.policy_id} p{p['page']}: {ln[:80]}" for ln in p["text_clean"].splitlines() if pat.match(ln)]
    assert len(hits) <= 5, f"{len(hits)} lines start with a quantity (S4 would make them clauses):\n" + "\n".join(hits[:12])


@needs_corpus
def test_no_space_after_hyphenated_prefix():
    pat = re.compile(r"\b(pre|post|co|non|self|sub|day|in|toll)- [a-z]", re.I)
    hits = []
    for row in _ok_rows():
        for p in _pages(row.policy_id, row.doc_type):
            hits += [f"{row.policy_id} p{p['page']}: ...{m.group(0)}..." for m in pat.finditer(p["text_clean"])]
    assert not hits, f"{len(hits)} hyphen artifacts:\n" + "\n".join(hits[:12])


@needs_corpus
def test_two_column_pages_keep_each_block_contiguous():
    """On pages with side-by-side text blocks, each block's opening words must appear contiguously.

    Real corpus: ABHI wording prints the policy text next to a 'Simpler version' column (8 pages);
    sort=True interleaves their lines ('legal represen- If the Company pays ... tative or assignee').
    """
    failures = []
    for row in _ok_rows():
        if row.doc_type != "wording":
            continue
        pages = {p["page"]: p["text_clean"] for p in _pages(row.policy_id, row.doc_type)}
        with pymupdf.open(DATA / row.file) as doc:
            for idx, pg in enumerate(doc, start=1):
                width = pg.rect.width
                blocks = [b for b in pg.get_text("blocks") if b[6] == 0 and len(b[4].split()) >= 12]
                left = [b for b in blocks if b[2] < width * 0.55]
                right = [b for b in blocks if b[0] > width * 0.45]
                side_by_side = any(min(l[3], r[3]) - max(l[1], r[1]) > 5 for l in left for r in right)
                if not side_by_side:
                    continue
                if "Ombudsman" in pg.get_text():
                    continue  # annexure address tables: not claim content, interleaving tolerated
                clean_norm = " ".join(c1_normalize_unicode(pages.get(idx, "")).split())
                height = pg.rect.height
                for b in left + right:
                    if b[1] < 0.08 * height or b[3] > 0.90 * height:
                        continue  # header/footer zone: removed by C2 on purpose
                    opening = " ".join(c1_normalize_unicode(b[4]).split()[:10])
                    if opening and opening not in clean_norm:
                        failures.append(f"{row.policy_id} p{idx}: '{opening[:70]}'")
    assert len(failures) <= 3, f"{len(failures)} interleaved blocks:\n" + "\n".join(failures[:12])


@needs_corpus
def test_exclusion_codes_and_numbers_survive_cleaning():
    for row in _ok_rows():
        with pymupdf.open(DATA / row.file) as doc:
            raw = c1_normalize_unicode("".join(pg.get_text() for pg in doc))
        clean = "\n".join(p["text_clean"] for p in _pages(row.policy_id, row.doc_type))
        raw_excl = len(re.findall(r"Excl\s?\d{2}", raw))
        clean_excl = len(re.findall(r"Excl\s?\d{2}", clean))
        assert clean_excl >= raw_excl, f"{row.policy_id}/{row.doc_type}: Excl codes {raw_excl} -> {clean_excl}"
        raw_pct, clean_pct = raw.count("%"), clean.count("%")
        assert clean_pct >= 0.97 * raw_pct, f"{row.policy_id}/{row.doc_type}: '%' {raw_pct} -> {clean_pct}"


@needs_corpus
def test_cleaning_is_deterministic():
    row = next(r for r in _ok_rows() if r.policy_id == "bajaj-health-guard" and r.doc_type == "wording")
    doc = extract_pdf(DATA / row.file, row.policy_id, row.doc_type, row.uin)
    a, _ = clean_document(doc)
    b, _ = clean_document(doc)
    assert [p.text_clean for p in a] == [p.text_clean for p in b]


# ---------------------------------------------------------------------------
# Rule compliance (Prompt 0 hard rules)
# ---------------------------------------------------------------------------


def test_forbidden_dependencies_absent():
    deps = " ".join(tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]).lower()
    for banned in ("langchain", "llama-index", "llama_index", "tiktoken", "chromadb", "faiss", "pinecone"):
        assert banned not in deps, banned


def test_python_pinned_to_312():
    assert (ROOT / ".python-version").read_text().strip().startswith("3.12")


def test_raw_and_processed_data_are_git_ignored():
    for path in ("data/raw/hdfc-optima-secure_pw.pdf", "data/processed/cleaning_report.md"):
        res = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT)
        assert res.returncode == 0, f"{path} is not git-ignored"
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout
    assert ".pdf" not in tracked
