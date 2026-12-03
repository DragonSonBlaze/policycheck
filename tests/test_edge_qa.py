"""E2 edge QA tools: stats table, sample CSV format, precision from a filled toy CSV, one clause's edges."""

from __future__ import annotations

import csv
from pathlib import Path

from policycheck.ingest import edge_qa
from policycheck.ingest.link import Edge
from policycheck.ingest.segment import Clause


def _clause(local: str, heading: str) -> Clause:
    return Clause(
        clause_id=f"pol:wording:{local}",
        policy_id="pol",
        doc_type="wording",
        section_no=local,
        section_path=local,
        heading=heading,
        text="Body.",
        page_start=1,
        page_end=1,
        clause_type="benefit",
    )


def _edge(src: str, dst: str, edge_type: str, method: str = "rule") -> Edge:
    return Edge(src=f"pol:wording:{src}", dst=f"pol:wording:{dst}", type=edge_type, evidence=f"{src} cites {dst}", method=method)  # type: ignore[arg-type]


def test_stats_table_splits_counts_by_method() -> None:
    edges = [_edge("A", "B", "REFERS_TO"), _edge("A", "C", "REFERS_TO"), _edge("A", "D", "EXCEPTION_OF", "llm")]
    table = edge_qa.stats_table(edges)
    assert "| type | llm | rule | total |" in table
    assert "| REFERS_TO | 0 | 2 | 2 |" in table
    assert "| EXCEPTION_OF | 1 | 0 | 1 |" in table
    assert "| PARENT_CONTEXT | 0 | 0 | 0 |" in table  # every edge type is listed


def test_sample_is_reproducible_and_capped() -> None:
    edges = [_edge("A", f"X{i}", "SUBJECT_TO") for i in range(10)] + [_edge("A", "Y", "REFERS_TO")]
    first = edge_qa.sample_edges(edges, "SUBJECT_TO", 4, seed=7)
    again = edge_qa.sample_edges(edges, "SUBJECT_TO", 4, seed=7)
    assert [e.dst for e in first] == [e.dst for e in again]
    assert len(first) == 4 and all(e.type == "SUBJECT_TO" for e in first)
    assert len(edge_qa.sample_edges(edges, "SUBJECT_TO", 50, seed=7)) == 10


def test_qa_csv_has_the_expected_columns_and_an_empty_correct_column(tmp_path: Path) -> None:
    clauses = {"pol:wording:A": _clause("A", "Room rent"), "pol:wording:B": _clause("B", "Excl")}
    rows = edge_qa.qa_rows([_edge("A", "B", "EXCEPTION_OF", "llm")], clauses)
    path = tmp_path / "edge_qa_EXCEPTION_OF.csv"
    edge_qa.write_qa_csv(rows, path)
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == edge_qa.QA_COLUMNS
        record = next(reader)
    assert record["src_heading"] == "Room rent" and record["dst_heading"] == "Excl"
    assert record["method"] == "llm"
    assert record["correct"] == ""


def test_precision_counts_only_y_and_n_and_skips_blank_rows(tmp_path: Path) -> None:
    header = ",".join(edge_qa.QA_COLUMNS)
    body = [
        "pol:wording:A,pol:wording:B,SUBJECT_TO,rule,a,b,e1,y",
        "pol:wording:A,pol:wording:C,SUBJECT_TO,rule,a,c,e2,n",
        "pol:wording:A,pol:wording:D,SUBJECT_TO,rule,a,d,e3,",
        "pol:wording:A,pol:wording:E,SUBJECT_TO,rule,a,e,e4,Y",
        "pol:wording:A,pol:wording:F,OVERRIDES,llm,a,f,e5,n",
    ]
    path = tmp_path / "edge_qa_SUBJECT_TO.csv"
    path.write_text(header + "\n" + "\n".join(body) + "\n", encoding="utf-8")
    results = edge_qa.precision_by_type([path])
    assert results["SUBJECT_TO"] == (2, 3)  # y, n and Y; the blank row is skipped
    assert results["OVERRIDES"] == (0, 1)
    table = edge_qa.precision_table(results)
    assert "| SUBJECT_TO | 2 | 3 | 0.67 |" in table
    assert "| EXCEPTION_OF | 0 | 0 | - |" in table


def test_describe_clause_lists_in_and_out_edges() -> None:
    clauses = {"pol:wording:A": _clause("A", "Benefit"), "pol:wording:B": _clause("B", "Exclusion")}
    edges = [_edge("A", "B", "EXCEPTION_OF", "llm")]
    text = edge_qa.describe_clause("pol:wording:A", edges, clauses)
    assert "Out-edges (1):" in text and "EXCEPTION_OF [llm] -> A" not in text
    assert "EXCEPTION_OF [llm] -> " in text
    back = edge_qa.describe_clause("pol:wording:B", edges, clauses)
    assert "In-edges (1):" in back and "Benefit" in back
