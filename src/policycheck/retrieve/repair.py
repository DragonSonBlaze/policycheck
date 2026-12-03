"""S2: the typed repair round of setup s. Each clause gap found by the sufficiency check is answered by one route:

  definition  term_index lookup on the terms of `what` / `search_query`; else USES_DEFINITION out-neighbours of the
              context clauses whose defined term appears in the gap text
  exception   the gap's hint clauses; OVERRIDES / EXCEPTION_OF in-edges of every context clause; then a hybrid + rerank
              search (top 3) restricted to exclusion, benefit and condition clauses
  table       LIMITED_BY_TABLE and PART_OF out-neighbours of the context clauses; then a hybrid + rerank search (top 3)
              restricted to table_row and list_item clauses
  list_item   PART_OF in-edges of the context clauses (the list items of each rule), ranked by the reranker against the
              query when there are more than 3
  primary     the gap's hint clauses (graph); then a hybrid + rerank search (top 3) with no type restriction

Hybrid + rerank is the existing setup-c path: dense search, BM25 fused by RRF, then the cross-encoder (pipeline helpers).
Repair only adds clauses (via REPAIR:<type>, evidence = the gap's `what`). It never removes context. The budget is
suff.repair_max_clauses and suff.repair_max_tokens, counted with the embedding model's tokenizer.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import psycopg

from policycheck.answer.context import ClauseRow, fetch_clauses
from policycheck.answer.sufficiency import Missing, RepairOutcome, RepairRecord, Repairer
from policycheck.config import Settings
from policycheck.index.graph import Graph, load_graph
from policycheck.index.embed import embed_query
from policycheck.retrieve.dense import search_dense
from policycheck.retrieve.expand import OVERRIDE_TYPES, PART_OF
from policycheck.retrieve.pipeline import _clause_types, _fuse_facet, _rerank_facet, _token_fn, rerank_texts
from policycheck.retrieve.rerank import CacheStats, rerank

LIMITED_BY_TABLE = "LIMITED_BY_TABLE"
USES_DEFINITION = "USES_DEFINITION"
SEARCH_K = 3
EXCEPTION_TYPES: tuple[str, ...] = ("exclusion", "benefit", "condition")
TABLE_TYPES: tuple[str, ...] = ("table_row", "list_item")
TERM_STOPWORDS = frozenset(
    {"a", "an", "and", "be", "definition", "for", "in", "is", "meaning", "of", "or", "term", "the", "to", "their", "its"}
)
MAX_TERM_WORDS = 4


class RepairSource(Protocol):
    """What a repair route reads: the term index, clause rows, token counts, and hybrid + rerank search. The database
    implementation is DbRepairSource; tests pass a fake."""

    def term_clause_ids(self, terms: Sequence[str]) -> list[str]: ...

    def fetch(self, clause_ids: Sequence[str]) -> dict[str, ClauseRow]: ...

    def token_count(self, clause_id: str) -> int: ...

    def search(self, query: str, clause_types: Sequence[str] | None, k: int) -> list[str]: ...

    def rank(self, query: str, clause_ids: Sequence[str]) -> list[str]: ...


@dataclass
class Budget:
    """The repair round's caps: clauses added and tokens added. fits() is checked before each clause is taken."""

    max_clauses: int
    max_tokens: int
    clauses: int = 0
    tokens: int = 0

    def has_slot(self) -> bool:
        return self.clauses < self.max_clauses

    def fits(self, tokens: int) -> bool:
        return self.has_slot() and self.tokens + tokens <= self.max_tokens

    def take(self, tokens: int) -> None:
        self.clauses += 1
        self.tokens += tokens


Candidate = tuple[str, str]  # (clause_id, route label)


def candidate_terms(*texts: str) -> list[str]:
    """Lookup keys for term_index: every run of up to MAX_TERM_WORDS words (hyphenated words are one word), lower
    case, that does not start or end with a stopword. Longest first."""
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", " ".join(texts).lower())
    terms: list[str] = []
    for size in range(min(MAX_TERM_WORDS, len(tokens)), 0, -1):
        for start in range(len(tokens) - size + 1):
            gram = tokens[start:start + size]
            if gram[0] in TERM_STOPWORDS or gram[-1] in TERM_STOPWORDS:
                continue
            terms.append(" ".join(gram))
    return list(dict.fromkeys(terms))


def _in_context(clause_id: str, context: set[str]) -> bool:
    return clause_id in context


def _definition(gap: Missing, rows: Sequence[ClauseRow], graph: Graph, source: RepairSource) -> list[Candidate]:
    terms = candidate_terms(gap.what, gap.search_query)
    found: list[Candidate] = [(cid, "term_index") for cid in source.term_clause_ids(terms)]
    if found:
        return found
    text = f"{gap.what} {gap.search_query}".lower()
    edges = [e for row in rows for e in graph.out_edges(row.clause_id, [USES_DEFINITION])]
    headings = {cid: row.heading.lower() for cid, row in source.fetch(sorted({e.dst for e in edges})).items()}
    return [(e.dst, f"out-edge {USES_DEFINITION}") for e in edges if headings.get(e.dst, "") and headings[e.dst] in text]


def _exception(gap: Missing, rows: Sequence[ClauseRow], graph: Graph, source: RepairSource) -> list[Candidate]:
    out: list[Candidate] = [(cid, "hint") for cid in gap.hint_clause_ids]
    for row in rows:
        out.extend((e.src, f"in-edge {e.type}") for e in graph.in_edges(row.clause_id, list(OVERRIDE_TYPES)))
    if gap.search_query:
        out.extend((cid, "search") for cid in source.search(gap.search_query, EXCEPTION_TYPES, SEARCH_K))
    return out


def _table(gap: Missing, rows: Sequence[ClauseRow], graph: Graph, source: RepairSource) -> list[Candidate]:
    out: list[Candidate] = []
    for row in rows:
        out.extend((e.dst, f"out-edge {e.type}") for e in graph.out_edges(row.clause_id, [LIMITED_BY_TABLE, PART_OF]))
    if gap.search_query:
        out.extend((cid, "search") for cid in source.search(gap.search_query, TABLE_TYPES, SEARCH_K))
    return out


def _list_item(gap: Missing, rows: Sequence[ClauseRow], graph: Graph, source: RepairSource) -> list[Candidate]:
    items = list(dict.fromkeys(e.src for row in rows for e in graph.in_edges(row.clause_id, [PART_OF])))
    if len(items) > SEARCH_K and gap.search_query:
        items = source.rank(gap.search_query, items)[:SEARCH_K]
    return [(cid, f"in-edge {PART_OF}") for cid in items]


def _primary(gap: Missing, rows: Sequence[ClauseRow], graph: Graph, source: RepairSource) -> list[Candidate]:
    out: list[Candidate] = [(cid, "hint") for cid in gap.hint_clause_ids]
    if gap.search_query:
        out.extend((cid, "search") for cid in source.search(gap.search_query, None, SEARCH_K))
    return out


CandidateFn = Callable[[Missing, Sequence[ClauseRow], Graph, RepairSource], list[Candidate]]
ROUTES: dict[str, CandidateFn] = {
    "definition": _definition,
    "exception": _exception,
    "table": _table,
    "list_item": _list_item,
    "primary": _primary,
}


def repair_gaps(
    gaps: Sequence[Missing],
    rows: Sequence[ClauseRow],
    graph: Graph,
    source: RepairSource,
    budget: Budget,
) -> RepairOutcome:
    """One repair round over the clause gaps. Candidates are taken in route order, skipping clauses already in the
    context, unknown clauses, and clauses that do not fit the budget. Returns the rows to add, in order, with records."""
    context = {row.clause_id for row in rows}
    records: list[RepairRecord] = []
    added: list[ClauseRow] = []
    for gap in gaps:
        route_fn = ROUTES.get(gap.type)
        if route_fn is None:
            continue  # fact gaps are reported, never repaired
        for clause_id, route in route_fn(gap, [*rows, *added], graph, source):
            if not budget.has_slot():
                return RepairOutcome(rows=added, records=records, tokens=budget.tokens)
            if _in_context(clause_id, context):
                continue
            row = source.fetch([clause_id]).get(clause_id)
            if row is None:
                continue
            tokens = source.token_count(clause_id)
            if not budget.fits(tokens):
                continue
            budget.take(tokens)
            context.add(clause_id)
            via = f"REPAIR:{gap.type}"
            added.append(row.model_copy(update={"via": via, "evidence": gap.what}))
            records.append(
                RepairRecord(
                    type=gap.type,
                    clause_id=clause_id,
                    route=route,
                    via=via,
                    tokens=tokens,
                    query=gap.search_query,
                    what=gap.what,
                )
            )
    return RepairOutcome(rows=added, records=records, tokens=budget.tokens)


class DbRepairSource:
    """RepairSource over the database. Search is the setup-c path: dense, BM25 fused by RRF, cross-encoder rerank,
    reusing the pipeline helpers."""

    def __init__(
        self,
        conn: psycopg.Connection,
        settings: Settings,
        policy_id: str,
        embed_model: Any | None = None,
    ) -> None:
        self.conn = conn
        self.settings = settings
        self.policy_id = policy_id
        self.embed_model = embed_model
        self._count: Callable[[str], int] | None = None
        self._types: dict[str, str] | None = None
        self._stats = CacheStats()
        self._timings: dict[str, float] = {"sparse": 0.0, "fuse": 0.0, "rerank": 0.0}

    def term_clause_ids(self, terms: Sequence[str]) -> list[str]:
        if not terms:
            return []
        rows = self.conn.execute(
            "select clause_id from term_index where policy_id = %s and term_norm = any(%s) order by clause_id",
            (self.policy_id, list(terms)),
        ).fetchall()
        return list(dict.fromkeys(str(row[0]) for row in rows))

    def fetch(self, clause_ids: Sequence[str]) -> dict[str, ClauseRow]:
        return fetch_clauses(self.conn, list(clause_ids))

    def token_count(self, clause_id: str) -> int:
        if self._count is None:
            self._count = _token_fn(self.conn, self.settings, self.embed_model)
        return self._count(clause_id)

    def search(self, query: str, clause_types: Sequence[str] | None, k: int) -> list[str]:
        vector = embed_query(query, self.settings, model=self.embed_model)
        hits = search_dense(self.conn, vector, self.policy_id, self.settings.retrieval.pool_k)
        fused = _fuse_facet(self.conn, self.settings, query, self.policy_id, hits, self._timings, {}, {})
        if clause_types is not None:
            if self._types is None:
                self._types = _clause_types(self.conn, self.policy_id)
            fused = [hit for hit in fused if self._types.get(hit.clause_id) in clause_types]
        reranked = _rerank_facet(self.conn, self.settings, query, fused, self._timings, self._stats)
        return [hit.clause_id for hit in reranked[:k]]

    def rank(self, query: str, clause_ids: Sequence[str]) -> list[str]:
        ids = list(clause_ids)
        texts = rerank_texts(self.conn, ids)
        scored = rerank(query, ids, [texts.get(cid, "") for cid in ids], settings=self.settings, stats=self._stats)
        return [cid for cid, _score in scored]


def make_db_repairer(
    conn: psycopg.Connection,
    settings: Settings,
    policy_id: str,
    embed_model: Any | None = None,
) -> Repairer:
    """The repair hook for answer_claim: one round per call, budget from suff.repair_*, graph and source bound here."""
    graph = load_graph(conn, policy_id)
    source = DbRepairSource(conn, settings, policy_id, embed_model)

    def repairer(gaps: Sequence[Missing], rows: Sequence[ClauseRow]) -> RepairOutcome:
        budget = Budget(settings.suff.repair_max_clauses, settings.suff.repair_max_tokens)
        return repair_gaps(gaps, rows, graph, source, budget)

    return repairer
