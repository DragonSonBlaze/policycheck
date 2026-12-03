"""P2 Part 0b: the loaded graph is reused per policy while its edge version is unchanged (fake connection)."""

from __future__ import annotations

from typing import Any

from policycheck.index import graph as graph_mod


class FakeCursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.rows = rows

    def fetchone(self) -> tuple[Any, ...]:
        return self.rows[0]

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self.rows


class FakeConn:
    """Answers the version query with (count, length) and the edge query with the edge rows."""

    def __init__(self, edges: list[tuple[Any, ...]]) -> None:
        self.edges = edges
        self.edge_queries = 0

    def execute(self, sql: str, params: Any = None) -> FakeCursor:  # noqa: ANN401
        if "count(*)" in sql:
            total = sum(len(e[0]) + len(e[1]) + len(e[2]) + len(e[3]) for e in self.edges)
            return FakeCursor([(len(self.edges), total)])
        self.edge_queries += 1
        return FakeCursor(list(self.edges))


EDGE = ("pol:wording:C1", "pol:wording:P1", "OVERRIDES", "shall not apply", "rule", 1.0)


def test_the_graph_is_built_once_and_reused_while_the_version_is_unchanged() -> None:
    graph_mod.clear_graph_cache()
    conn = FakeConn([EDGE])
    first = graph_mod.load_graph(conn, "pol")
    second = graph_mod.load_graph(conn, "pol")
    assert second is first
    assert conn.edge_queries == 1
    assert [e.dst for e in first.in_edges("pol:wording:P1")] == ["pol:wording:P1"]


def test_a_changed_edge_set_reloads_the_graph() -> None:
    graph_mod.clear_graph_cache()
    conn = FakeConn([EDGE])
    graph_mod.load_graph(conn, "pol")
    conn.edges = [EDGE, ("pol:wording:C2", "pol:wording:P1", "PART_OF", "item text", "structure", 0.9)]
    reloaded = graph_mod.load_graph(conn, "pol")
    assert conn.edge_queries == 2
    assert len(reloaded.in_edges("pol:wording:P1")) == 2


def test_each_policy_has_its_own_cache_entry() -> None:
    graph_mod.clear_graph_cache()
    a = graph_mod.load_graph(FakeConn([EDGE]), "pol")
    b = graph_mod.load_graph(FakeConn([]), "other")
    assert a.policy_id == "pol" and b.policy_id == "other"
    assert graph_mod.load_graph(FakeConn([EDGE]), "pol") is a
