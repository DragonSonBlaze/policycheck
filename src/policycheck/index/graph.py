"""E1: in-memory view of clause_edge for one policy: out-edges, in-edges and hub in-degree.

Loaded once per process (E3 expansion reads it). In-degree counts USES_DEFINITION and REFERS_TO edges,
the same definition as data/processed/clause_indegree.json.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

import psycopg

from policycheck.ingest.link import HUB_TYPES, Edge


@dataclass
class Graph:
    """Adjacency maps for one policy. Lists keep the order of the clause_edge rows (sorted by src, type, dst)."""

    policy_id: str
    out: dict[str, list[Edge]] = field(default_factory=lambda: defaultdict(list))
    inc: dict[str, list[Edge]] = field(default_factory=lambda: defaultdict(list))
    indegree: dict[str, int] = field(default_factory=dict)

    def add(self, edge: Edge) -> None:
        self.out[edge.src].append(edge)
        self.inc[edge.dst].append(edge)
        if edge.type in HUB_TYPES:
            self.indegree[edge.dst] = self.indegree.get(edge.dst, 0) + 1

    def out_edges(self, clause_id: str, types: Iterable[str] | None = None) -> list[Edge]:
        return _filter(self.out.get(clause_id, []), types)

    def in_edges(self, clause_id: str, types: Iterable[str] | None = None) -> list[Edge]:
        return _filter(self.inc.get(clause_id, []), types)


def _filter(edges: list[Edge], types: Iterable[str] | None) -> list[Edge]:
    if types is None:
        return list(edges)
    wanted = set(types)
    return [e for e in edges if e.type in wanted]


# P2 (Part 0b): the loaded graph per policy, reused while the policy's edge set is unchanged. The version is the edge
# count and the total text length of the edges, read with one cheap query per call.
_GRAPH_CACHE: dict[str, tuple[tuple[int, int], Graph]] = {}


def clear_graph_cache() -> None:
    """Drop every cached graph (tests, and after a re-index in the same process)."""
    _GRAPH_CACHE.clear()


def graph_version(conn: psycopg.Connection, policy_id: str) -> tuple[int, int]:
    """(edge count, total length of the edge fields) for the policy's source clauses."""
    row = conn.execute(
        "select count(*), coalesce(sum(length(e.src) + length(e.dst) + length(e.type) + length(e.evidence)), 0) "
        "from clause_edge e join clause c on c.clause_id = e.src where c.policy_id = %s",
        (policy_id,),
    ).fetchone()
    return int(row[0]), int(row[1])


def load_graph(conn: psycopg.Connection, policy_id: str) -> Graph:
    """Edges whose source belongs to policy_id (the table holds same-policy edges only, CIS -> wording included).
    Cached per policy_id; a changed edge count or text length reloads it."""
    version = graph_version(conn, policy_id)
    cached = _GRAPH_CACHE.get(policy_id)
    if cached is not None and cached[0] == version:
        return cached[1]
    graph = _build_graph(conn, policy_id)
    _GRAPH_CACHE[policy_id] = (version, graph)
    return graph


def _build_graph(conn: psycopg.Connection, policy_id: str) -> Graph:
    graph = Graph(policy_id=policy_id)
    rows = conn.execute(
        "select e.src, e.dst, e.type, e.evidence, e.method, e.confidence "
        "from clause_edge e join clause c on c.clause_id = e.src "
        "where c.policy_id = %s order by e.src, e.type, e.dst",
        (policy_id,),
    ).fetchall()
    for src, dst, edge_type, evidence, method, confidence in rows:
        graph.add(
            Edge(src=src, dst=dst, type=edge_type, evidence=evidence, method=method, confidence=float(confidence))
        )
    return graph
