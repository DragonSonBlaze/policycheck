"""E3: dependency-closed expansion of the primary clauses over the clause graph (setup d).

Hop 1: every enabled edge type out of a primary clause, plus in-edges of OVERRIDES / EXCEPTION_OF that point INTO
a primary. USES_DEFINITION is never followed FROM a definition clause.
Hop 2: only along OVERRIDES / EXCEPTION_OF out of a hop-1 clause (an exception of an exception). Never definitions.
Score = w_type * shared_bonus * damp * (0.5 + 0.5 * rel). damp = 1/log2(2 + in-degree) so hubs sink. shared_bonus
(x1.3) applies to a definition referenced by two or more primary clauses. rel is a min-max normalised cosine over
this case's candidates, per facet query, max over queries. Up to must_include_max override/exception candidates are
reserved, then the rest by score within max_clauses, max_tokens and the per-type caps (config expansion.type_caps).
Weak types (REFERS_TO, LIMITED_BY_TABLE, USES_DEFINITION) below weak_min_rel are dropped. Every expansion carries the
full path from its primary clause, so a via attribute never names a clause without showing how it is reached.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

from policycheck.config import ExpansionConfig
from policycheck.index.graph import Graph
from policycheck.ingest.link import CUE_PATTERNS

OVERRIDE_TYPES: tuple[str, ...] = ("OVERRIDES", "EXCEPTION_OF")
PART_OF = "PART_OF"
# P2 (Part 0): PART_OF in-edges into a primary are its list items (a governing rule's list, e.g. the joint replacement
# surgeries under the specified-disease waiting period). They are capped per primary (part_of_in_cap), by relevance.
PART_OF_IN_TYPES: tuple[str, ...] = (*OVERRIDE_TYPES, PART_OF)
DEFINITION = "definition"
USES_DEFINITION = "USES_DEFINITION"
SHARED_DEFINITION_BONUS = 1.3
SHARED_MIN_PRIMARIES = 2
NEUTRAL_REL = 0.5  # used when no relevance function is given, or all candidates score the same

RelevanceFn = Callable[[str, str], float]  # (query text, clause_id) -> raw cosine, roughly [-1, 1]
TokenFn = Callable[[str], int]  # clause_id -> tokens of the clause text


class Expansion(BaseModel):
    """One clause added to the context because a retrieved clause depends on it.

    path runs from the primary clause to this clause (primary -> ... -> clause_id). via_clause is the anchor
    (the primary, or the hop-1 clause for hop 2). direction "out": anchor -> clause; "in": clause -> anchor.
    """

    clause_id: str
    via_type: str
    via_clause: str
    direction: Literal["out", "in"]
    evidence: str
    score: float
    hop: int
    rel: float
    tokens: int = 0
    path: list[str] = []

    def via_label(self) -> str:
        """The via attribute: the type and the chain up to (not including) this clause, e.g. "OVERRIDES P -> M"."""
        chain = self.path[:-1] if len(self.path) >= 2 else [self.via_clause]
        return f"{self.via_type} " + " -> ".join(chain)


class InlineNote(BaseModel):
    """A primary clause whose own text carries an exception cue. It needs no expansion, but is reported."""

    clause_id: str
    sentence: str

    def label(self) -> str:
        return f"inline exception in {self.clause_id}: {self.sentence}"


@dataclass
class _Cand:
    clause_id: str
    via_type: str
    anchor: str
    direction: str
    evidence: str
    weight: float
    hop: int
    path: list[str]
    reached_from: set[str] = field(default_factory=set)


def _offer(cands: dict[str, _Cand], primary: set[str], cfg: ExpansionConfig, cand: _Cand) -> None:
    """Keep the best edge per candidate: higher type weight wins; on a tie, the nearer hop."""
    if cand.clause_id in primary or cand.clause_id == cand.anchor:
        return
    cand.weight = cfg.weights.get(cand.via_type, 0.0)
    current = cands.get(cand.clause_id)
    if current is None:
        cands[cand.clause_id] = cand
    elif (cand.weight, -cand.hop) > (current.weight, -current.hop):
        cand.reached_from = current.reached_from
        cands[cand.clause_id] = cand


def collect_candidates(
    primary_ids: Sequence[str],
    graph: Graph,
    cfg: ExpansionConfig,
    clause_types: Mapping[str, str] | None = None,
) -> dict[str, _Cand]:
    """Hop 1 (all enabled out-edges; in-edges into primaries when enabled), then hop 2 along OVERRIDES/EXCEPTION_OF."""
    types_of = clause_types or {}
    primary = set(primary_ids)
    enabled = set(cfg.types_enabled)
    cands: dict[str, _Cand] = {}
    reached: dict[str, set[str]] = defaultdict(set)
    for pid in primary_ids:
        from_definition = types_of.get(pid) == DEFINITION
        for edge in graph.out_edges(pid):
            if edge.type not in enabled:
                continue
            if edge.type == USES_DEFINITION and from_definition:
                continue  # a definition does not expand into the definitions it uses
            reached[edge.dst].add(pid)
            _offer(cands, primary, cfg, _Cand(edge.dst, edge.type, pid, "out", edge.evidence, 0.0, 1, [pid, edge.dst]))
        if cfg.use_in_edges:
            for edge in graph.in_edges(pid, types=[t for t in PART_OF_IN_TYPES if t in enabled]):
                reached[edge.src].add(pid)
                _offer(cands, primary, cfg, _Cand(edge.src, edge.type, pid, "in", edge.evidence, 0.0, 1, [pid, edge.src]))
    second = [t for t in cfg.second_hop_types if t in enabled and t in OVERRIDE_TYPES]
    for mid in [c for c in cands.values() if c.hop == 1]:
        for edge in graph.out_edges(mid.clause_id, types=second):
            _offer(
                cands,
                primary,
                cfg,
                _Cand(edge.dst, edge.type, mid.clause_id, "out", edge.evidence, 0.0, 2, [*mid.path, edge.dst]),
            )
    for cid, cand in cands.items():
        cand.reached_from = reached.get(cid, set())
    return cands


HUB_PERCENTILE = 0.9


def _hub_cutoff(graph: Graph) -> float:
    """In-degree above which a definition counts as a background hub (top decile of linked clauses)."""
    values = sorted(v for v in graph.indegree.values() if v > 0)
    if len(values) < 10:
        return float("inf")
    return float(values[int(HUB_PERCENTILE * (len(values) - 1))])


def damping(graph: Graph, clause_id: str) -> float:
    """1 / log2(2 + in-degree): generic definitions with hundreds of in-links score low."""
    return 1.0 / math.log2(2 + graph.indegree.get(clause_id, 0))


def normalised_relevance(
    clause_ids: Sequence[str], query_texts: Sequence[str], relevance: RelevanceFn | None
) -> dict[str, float]:
    """rel in [0, 1]: per query, min-max normalise the raw cosines over this case's candidates; take the max over
    queries. A flat set (or no relevance function) gives NEUTRAL_REL."""
    if relevance is None or not query_texts or not clause_ids:
        return {cid: NEUTRAL_REL for cid in clause_ids}
    best = {cid: 0.0 for cid in clause_ids}
    for query in query_texts:
        raw = {cid: float(relevance(query, cid)) for cid in clause_ids}
        lo, hi = min(raw.values()), max(raw.values())
        for cid in clause_ids:
            norm = NEUTRAL_REL if hi - lo < 1e-9 else (raw[cid] - lo) / (hi - lo)
            best[cid] = max(best[cid], norm)
    return best


def is_part_of_in(cand: _Cand) -> bool:
    """A list item (PART_OF in-edge into a primary). Its relevance is scored on its own name (see pipeline)."""
    return cand.via_type == PART_OF and cand.direction == "in"


def _part_of_in_keep(cands: Mapping[str, _Cand], rel: Mapping[str, float], cap: int) -> set[str]:
    """The PART_OF in-candidates kept: per anchor primary, the `cap` most relevant (ties by clause_id)."""
    by_anchor: dict[str, list[str]] = defaultdict(list)
    for cid, cand in cands.items():
        if is_part_of_in(cand):
            by_anchor[cand.anchor].append(cid)
    kept: set[str] = set()
    for ids in by_anchor.values():
        ranked = sorted(ids, key=lambda cid: (-rel.get(cid, 0.0), cid))
        kept.update(ranked[: max(cap, 0)])
    return kept


def expand(
    primary_ids: Sequence[str],
    graph: Graph,
    query_texts: Sequence[str],
    cfg: ExpansionConfig,
    *,
    relevance: RelevanceFn | None = None,
    token_count: TokenFn | None = None,
    clause_types: Mapping[str, str] | None = None,
) -> list[Expansion]:
    """The expansions for one case, highest score first. Primary clauses are never returned."""
    primary = list(dict.fromkeys(primary_ids))
    types_of = clause_types or {}
    cands = collect_candidates(primary, graph, cfg, types_of)
    rel = normalised_relevance(list(cands), query_texts, relevance)
    part_of_kept = _part_of_in_keep(cands, rel, cfg.part_of_in_cap)

    hub_cutoff = _hub_cutoff(graph)
    scored: list[tuple[float, _Cand, float]] = []
    for cand in cands.values():
        r = rel[cand.clause_id]
        if cand.via_type in cfg.weak_types and r < cfg.weak_min_rel:
            continue
        if is_part_of_in(cand) and cand.clause_id not in part_of_kept:
            continue
        is_shared_definition = types_of.get(cand.clause_id) == DEFINITION and len(cand.reached_from) >= SHARED_MIN_PRIMARIES
        # Background terms ("Sum Insured", "Insured Person") are used everywhere: damping alone
        # still let them fill the definition cap, so drop top-decile hubs. Generic terms are "shared" by
        # many primaries precisely because they are generic, so sharing does not exempt them.
        if cand.via_type == USES_DEFINITION and graph.indegree.get(cand.clause_id, 0) > hub_cutoff:
            continue
        bonus = SHARED_DEFINITION_BONUS if is_shared_definition else 1.0
        score = cand.weight * bonus * damping(graph, cand.clause_id) * (0.5 + 0.5 * r)
        scored.append((score, cand, r))
    scored.sort(key=lambda item: (-item[0], item[1].clause_id))

    def tokens_of(cid: str) -> int:
        return int(token_count(cid)) if token_count is not None else 0

    chosen: list[tuple[float, _Cand, float, int]] = []
    per_type: Counter[str] = Counter()
    used_tokens = 0

    def fits(item: tuple[float, _Cand, float]) -> bool:
        cap = cfg.type_caps.get(item[1].via_type)
        if cap is not None and per_type[item[1].via_type] >= cap:
            return False
        return len(chosen) < cfg.max_clauses and used_tokens + tokens_of(item[1].clause_id) <= cfg.max_tokens

    def take(item: tuple[float, _Cand, float]) -> None:
        nonlocal used_tokens
        n = tokens_of(item[1].clause_id)
        chosen.append((item[0], item[1], item[2], n))
        per_type[item[1].via_type] += 1
        used_tokens += n

    reserved = [item for item in scored if item[1].via_type in OVERRIDE_TYPES][: cfg.must_include_max]
    for item in reserved:
        if fits(item):
            take(item)
    taken = {item[1].clause_id for item in chosen}
    for item in scored:
        if item[1].clause_id in taken:
            continue
        if fits(item):
            take(item)
            taken.add(item[1].clause_id)

    return [
        Expansion(
            clause_id=cand.clause_id,
            via_type=cand.via_type,
            via_clause=cand.anchor,
            direction=cand.direction,  # type: ignore[arg-type]
            evidence=cand.evidence,
            score=round(score, 6),
            hop=cand.hop,
            rel=round(r, 6),
            tokens=n,
            path=cand.path,
        )
        for score, cand, r, n in sorted(chosen, key=lambda item: (-item[0], item[1].clause_id))
    ]


def inline_exception_notes(
    primary_ids: Sequence[str], texts: Mapping[str, str], flags: Mapping[str, bool]
) -> list[InlineNote]:
    """One note per primary clause flagged has_inline_exception: the first sentence with an exception or override cue."""
    notes: list[InlineNote] = []
    for cid in dict.fromkeys(primary_ids):
        if not flags.get(cid) or cid not in texts:
            continue
        sentences = re.split(r"(?<=[.!?])\s+", " ".join(texts[cid].split()))
        cued = [s for s in sentences if any(pattern.search(s) for _, pattern in CUE_PATTERNS)]
        notes.append(InlineNote(clause_id=cid, sentence=(cued or sentences)[0][:300]))
    return notes
