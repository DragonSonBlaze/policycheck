"""E1: the typed clause dependency graph, built deterministically after `ingest refs`.

Passes (docs/LINKING.md, "How edges are built"):
  A. rule pass: a wording sentence with a cue and a resolved reference becomes a typed edge; a resolved
     reference without a cue becomes REFERS_TO. A cue with no resolved reference is written to
     unresolved_cues.jsonl (E2 input) and marks the clause has_inline_exception.
  B. structure pass: HAS_NOTE (parent body text, sibling notes), LIMITED_BY_TABLE (annexure / table phrases),
     SUMMARISED_BY (CIS clause -> wording clause).
  C. term pass: USES_DEFINITION from R4 references; each target's in-degree (USES_DEFINITION + REFERS_TO)
     is stored for hub damping.

References are never re-resolved here: they come from clause.refs_raw, written by the S5 resolver in
ingest/refs.py. Edges never cross policies, never point to self, and are unique per (src, dst, type).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, Field

from rapidfuzz import fuzz

from policycheck.ingest.refs import NAME_MATCH_MIN, R1_RE, clause_keys, normalize_key
from policycheck.ingest.segment import Clause, RawRef

EdgeType = Literal[
    "OVERRIDES",
    "EXCEPTION_OF",
    "SUBJECT_TO",
    "USES_DEFINITION",
    "HAS_NOTE",
    "PARENT_CONTEXT",
    "LIMITED_BY_TABLE",
    "REFERS_TO",
    "SUMMARISED_BY",
    "PART_OF",
]
EDGE_TYPES: tuple[str, ...] = get_args(EdgeType)
Method = Literal["rule", "structure", "term", "llm"]
CueType = Literal["OVERRIDES", "EXCEPTION_OF", "SUBJECT_TO"]

CUE_PATTERNS: tuple[tuple[CueType, re.Pattern[str]], ...] = (
    ("OVERRIDES", re.compile(r"\b(?:shall|will|does|do) not apply\b|\b(?:shall|will) not be applicable\b|\bnotwithstanding\b|\bin lieu of\b|\bshall be waived\b", re.IGNORECASE)),
    ("EXCEPTION_OF", re.compile(r"\bexcept(?:ing)?\b|\bunless\b|\bother than\b|\bsave as\b", re.IGNORECASE)),
    ("SUBJECT_TO", re.compile(r"\bsubject to\b|\bprovided that\b|\bprovided always\b", re.IGNORECASE)),
)
SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'\[])")
LIST_MARKER_RE = re.compile(r"^\(?[A-Za-z0-9]{1,4}[.)]$")
# A lowercase sub-item marker ending a piece ("... excluded. ii.") belongs to the text that follows it.
LOWER_MARKER_TAIL_RE = re.compile(r"(?:^|\s)\(?(?:[a-z]|[ivx]{1,4})[.)]$")
TABLE_PHRASE_RE = re.compile(
    r"\bas (?:specified|mentioned|stated|given) in the (?:Policy )?(?:Schedule|Annexure|Table)\b"
    r"|\bas per (?:the )?(?:table|annexure)\b|\btable below\b",
    re.IGNORECASE,
)
ANNEXURE_NAME_RE = re.compile(r"\bAnnexure\s+([IVXLC]+|[A-Z]|\d+)\b")
# A true note: a heading starting Note(s), Special Condition(s) or Proportionate Deduction, or a heading that is
# exactly "Condition(s)" with an optional colon. "Condition Precedent ..." is a general condition, never a note.
NOTE_HEADING_RE = re.compile(r"^(?:Note|Notes|Special Conditions?|Proportionate Deduction)\b")
BARE_CONDITION_RE = re.compile(r"^Conditions?:?$")
NOT_A_NOTE_RE = re.compile(r"^Condition Precedent", re.IGNORECASE)
HAS_NOTE_CAP = 3
LIMITED_BY_TABLE_CAP = 5
NAME_MATCH_MIN_TABLE = 85
# R1: a typed cue (or SUMMARISED_BY) reference that resolves to a container never fans out to every child. A plain
# REFERS_TO may fan out, capped here.
REFERS_TO_FANOUT_CAP = 3
# R1: a sentence names a specific child of a container by its sub-letter "(k)" or by its heading (token_set_ratio).
CHILD_NAME_MIN_SCORE = 85
NOTE_PARENT_MIN_CHARS = 80
EVIDENCE_MAX = 300
SAMPLE_SEED = 20251129
SAMPLE_PER_TYPE = 15
HUB_TYPES = ("USES_DEFINITION", "REFERS_TO")
NON_CLAUSE_TYPES = ("table_row", "cis_row", "list_item")
TYPED_CUE_TYPES = ("OVERRIDES", "EXCEPTION_OF", "SUBJECT_TO")
SUB_LETTER_RE = re.compile(r"\(([a-z]|[ivx]{1,4})\)")
NUMBERING_PREFIX_RE = re.compile(r"^\s*(?:[A-H]\.)?\d+(?:\.\d+)*\.?\s*")
TABLE_GROUP_RE = re.compile(r"^(.*\.t\d+)r\d+$")
TABLE_ROW_WORDS = 2


class Edge(BaseModel):
    """One typed edge of data/processed/edges.jsonl."""

    src: str
    dst: str
    type: EdgeType
    evidence: str = Field(max_length=EVIDENCE_MAX)
    method: Method
    confidence: float = 1.0


class UnresolvedCue(BaseModel):
    """A cue sentence with no resolved reference (data/processed/unresolved_cues.jsonl)."""

    clause_id: str
    sentence: str
    cue_type: CueType


@dataclass
class LinkStats:
    sources: int = 0
    sentences: int = 0
    cue_resolved: int = 0
    cue_unresolved: int = 0
    refers_to: int = 0
    orphan_refs: int = 0
    self_dropped: int = 0
    duplicate_dropped: int = 0
    has_note: int = 0
    limited_sentences: int = 0
    limited_no_table: int = 0
    summarised_by: int = 0
    uses_definition: int = 0
    container_no_target: int = 0
    part_of: int = 0
    unresolved_reasons: Counter[str] = field(default_factory=Counter)


@dataclass
class LinkResult:
    clauses: list[Clause]
    edges: list[Edge]
    cues: list[UnresolvedCue]
    indegree: dict[str, int]
    stats: LinkStats = field(default_factory=LinkStats)


def classify_cue(sentence: str) -> CueType | None:
    """The first cue type whose pattern matches: OVERRIDES, then EXCEPTION_OF, then SUBJECT_TO."""
    for cue_type, pattern in CUE_PATTERNS:
        if pattern.search(sentence):
            return cue_type
    return None


def split_sentences(text: str) -> list[str]:
    """Sentences of a clause: lines first, then sentence breaks after . ! ? ; list markers such as "i." are merged."""
    pieces: list[str] = []
    for line in text.split("\n"):
        for part in SENTENCE_BREAK_RE.split(line.strip()):
            part = part.strip()
            if not part:
                continue
            if pieces and (LIST_MARKER_RE.match(pieces[-1]) or LOWER_MARKER_TAIL_RE.search(pieces[-1])):
                pieces[-1] = f"{pieces[-1]} {part}"
            else:
                pieces.append(part)
    return pieces


def _squash(text: str) -> str:
    return " ".join(text.split())


def evidence_of(sentence: str) -> str:
    return _squash(sentence)[:EVIDENCE_MAX]


def _refs_by_sentence(sentences: list[str], refs: list[RawRef]) -> tuple[dict[int, list[RawRef]], list[RawRef]]:
    """Map each reference to the sentences that contain its raw text. Returns (map, refs found in no sentence)."""
    by_sentence: dict[int, list[RawRef]] = defaultdict(list)
    orphans: list[RawRef] = []
    squashed = [_squash(s) for s in sentences]
    for ref in refs:
        needle = _squash(ref.raw)
        hits = [i for i, s in enumerate(squashed) if needle and needle in s]
        if not hits:
            orphans.append(ref)
        for i in hits:
            by_sentence[i].append(ref)
    return by_sentence, orphans


def _edge(src: str, dst: str, edge_type: EdgeType, sentence: str, method: Method) -> Edge:
    return Edge(src=src, dst=dst, type=edge_type, evidence=evidence_of(sentence), method=method)


def _ref_key(ref: RawRef) -> str | None:
    """The section key a container reference names ("Section D.1." -> "D.1")."""
    m = R1_RE.search(ref.raw)
    return normalize_key(m.group(1)) if m else None


def _name_span(sentence: str) -> str:
    """The words before the first cue of a sentence, without section codes: the name the sentence gives its subject
    ("Excluded Providers: (Code- Excl11) of Section D.1. shall not apply" -> "Excluded Providers")."""
    cue = next((m for _, pattern in CUE_PATTERNS for m in [pattern.search(sentence)] if m), None)
    span = sentence[: cue.start()] if cue else sentence
    span = re.sub(r"\(?\s*(?:Code[\s-]*)?Excl\s?\d{2}\s*\)?", " ", span, flags=re.IGNORECASE)
    span = re.sub(r"\bSection\s+[A-H]?[.\-]?\d+(?:\.\d+)*", " ", span, flags=re.IGNORECASE)
    span = NUMBERING_PREFIX_RE.sub("", span)
    return " ".join(span.split()).strip(" :,.-()")


def _heading_name(heading: str) -> str:
    """A clause heading without its printed number ("D.1.11. Excluded Providers" -> "Excluded Providers")."""
    return " ".join(NUMBERING_PREFIX_RE.sub("", heading).split())


def _specific_children(sentence: str, children: list[Clause]) -> list[Clause]:
    """The child a sentence names: by sub-letter "(k)", else by heading (token_set_ratio >= CHILD_NAME_MIN_SCORE)."""
    letter = SUB_LETTER_RE.search(sentence)
    if letter:
        token = letter.group(1)
        named = [
            c
            for c in children
            if c.heading.lower().startswith(f"({token})") or c.section_no.lower().endswith(f".{token}")
        ]
        if named:
            return named[:REFERS_TO_FANOUT_CAP]
    name = _name_span(sentence)
    if len(name) < 3:
        return []
    scored = [c for c in children if _heading_name(c.heading) and fuzz.token_set_ratio(_heading_name(c.heading).lower(), name.lower()) >= CHILD_NAME_MIN_SCORE]
    return scored[:REFERS_TO_FANOUT_CAP]


def _typed_targets(ref: RawRef, sentence: str, src: Clause, lookup: ClauseLookup | None) -> list[str]:
    """Targets of a typed cue (or SUMMARISED_BY) reference. A clause target is used as is. A container gives one
    specific child the sentence names, else the container clause itself, else nothing (R1: no fan-out)."""
    if ref.target:
        return [ref.target]
    if not ref.children or lookup is None:
        return []
    key = _ref_key(ref)
    children = [c for c in lookup.children_of(src.policy_id, key, ref.children) if c.clause_id != src.clause_id]
    specific = _specific_children(sentence, children)
    if specific:
        return [c.clause_id for c in specific]
    own = lookup.container_clause(src.policy_id, key, src.clause_id)
    return [own.clause_id] if own is not None else []


def _plain_targets(ref: RawRef, src: Clause, lookup: ClauseLookup | None) -> list[str]:
    """Targets of a plain REFERS_TO reference: a clause, or up to REFERS_TO_FANOUT_CAP children of a container."""
    if ref.target:
        return [ref.target]
    return list(ref.children[:REFERS_TO_FANOUT_CAP])


def _secondary_targets(ref: RawRef, src: Clause, lookup: ClauseLookup | None) -> list[str]:
    """A section reference inside a sentence that already has a specific typed target: at most the container clause."""
    if ref.target:
        return [ref.target]
    if lookup is None:
        return []
    own = lookup.container_clause(src.policy_id, _ref_key(ref), src.clause_id)
    return [own.clause_id] if own is not None else []


def rule_pass(clause: Clause, stats: LinkStats, lookup: ClauseLookup | None = None) -> tuple[list[Edge], list[UnresolvedCue]]:
    """Typed edges from cue sentences, REFERS_TO from plain references (A).

    A cue sentence with an ExclNN code (R2) sends its typed edge to that clause only; other section references in
    the sentence become REFERS_TO at most. A typed reference to a container never fans out (R1): it goes to a
    specific child the sentence names, else to the container clause, else the cue is left unresolved."""
    sentences = split_sentences(clause.text)
    by_sentence, orphans = _refs_by_sentence(sentences, clause.refs_raw)
    stats.orphan_refs += len(orphans)
    edges: list[Edge] = []
    cues: list[UnresolvedCue] = []
    for idx, sentence in enumerate(sentences):
        stats.sentences += 1
        cue = classify_cue(sentence)
        # Explicit clause references only (R1-R3). A defined term (R4) is a dependency, not the target a cue
        # switches off, so a cue sentence whose only resolved reference is a term counts as unresolved.
        resolved = [ref for ref in by_sentence.get(idx, []) if ref.type != "R4" and (ref.target or ref.children)]
        if cue is None:
            for ref in resolved:
                for dst in _plain_targets(ref, clause, lookup):
                    edges.append(_edge(clause.clause_id, dst, "REFERS_TO", sentence, "rule"))
                    stats.refers_to += 1
            continue
        code_refs = [ref for ref in resolved if ref.type == "R2" and ref.target]
        typed_refs = code_refs or resolved
        typed: list[tuple[RawRef, str]] = []
        for ref in typed_refs:
            targets = _typed_targets(ref, sentence, clause, lookup)
            if not targets and ref.children:
                stats.container_no_target += 1
                stats.unresolved_reasons["container_no_specific_target"] += 1
            typed.extend((ref, dst) for dst in targets)
        if not typed:
            stats.cue_unresolved += 1
            cues.append(UnresolvedCue(clause_id=clause.clause_id, sentence=_squash(sentence), cue_type=cue))
            continue
        stats.cue_resolved += 1
        for ref, dst in typed:
            edges.append(_edge(clause.clause_id, dst, cue, sentence, "rule"))
        for ref in resolved:
            if ref in typed_refs:
                continue
            for dst in _secondary_targets(ref, clause, lookup):
                edges.append(_edge(clause.clause_id, dst, "REFERS_TO", sentence, "rule"))
                stats.refers_to += 1
    return edges, cues


class ClauseLookup:
    """Per-corpus lookups for the structure and term passes."""

    def __init__(self, clauses: list[Clause]) -> None:
        self.by_id = {c.clause_id: c for c in clauses}
        self.wording = [c for c in clauses if c.doc_type == "wording"]
        self.by_key: dict[tuple[str, str], list[Clause]] = defaultdict(list)
        self.siblings: dict[tuple[str, str], list[Clause]] = defaultdict(list)
        self.table_rows: dict[str, list[Clause]] = defaultdict(list)
        self.children: dict[tuple[str, str], list[Clause]] = defaultdict(list)
        for clause in self.wording:
            for key in clause_keys(clause.section_no, clause.text):
                self.by_key[(clause.policy_id, key)].append(clause)
            for ancestor in clause.section_path.split(" > ")[:-1]:
                bucket = self.children[(clause.policy_id, normalize_key(ancestor))]
                if clause not in bucket:
                    bucket.append(clause)
            if " > " in clause.section_path:
                parent_path = clause.section_path.rsplit(" > ", 1)[0]
                self.siblings[(clause.policy_id, parent_path)].append(clause)
            if clause.clause_type == "table_row":
                self.table_rows[clause.policy_id].append(clause)


    def children_of(self, policy_id: str, key: str | None, fallback: list[str]) -> list[Clause]:
        """Every wording child of a container key (not capped); the resolver's capped list when the key is unknown."""
        kids = self.children.get((policy_id, key), []) if key else []
        if not kids:
            kids = [self.by_id[c] for c in fallback if c in self.by_id]
        return [c for c in kids if _is_prose(c)]

    def container_clause(self, policy_id: str, key: str | None, exclude: str) -> Clause | None:
        """The prose clause that carries this section key itself (the container's own text), if there is one."""
        if not key:
            return None
        for clause in self.by_key.get((policy_id, key), []):
            if clause.clause_id != exclude and _is_prose(clause):
                return clause
        return None


def _is_prose(clause: Clause) -> bool:
    return clause.clause_type not in NON_CLAUSE_TYPES


def is_note_heading(heading: str) -> bool:
    """True for a heading that marks a note (see NOTE_HEADING_RE); "Condition Precedent ..." is never a note."""
    text = " ".join(heading.split())
    if NOT_A_NOTE_RE.match(text):
        return False
    if BARE_CONDITION_RE.match(text) and len(text.split()) <= 3:
        return True
    return NOTE_HEADING_RE.match(text) is not None


NOTE_STOPWORDS = frozenset({
    "that", "this", "with", "from", "under", "shall", "will", "have", "been", "into", "such", "when", "where",
    "than", "also", "only", "other", "more", "each", "any", "are", "for", "not", "per", "its", "their", "which",
    "there", "they", "these", "those", "unless", "subject", "applicable", "following", "against",
    "means", "made", "like", "were", "must", "even", "some", "upon", "about", "under", "within", "after",
    "before", "which", "whose", "whom", "while", "being", "does", "doing", "done", "said", "same", "must",
})
TITLE_WORDS = 4  # a clause title is its first words; definitions carry their body text on the same line
GENERIC_NOTE_WORDS = frozenset({
    "policy", "insured", "person", "company", "cover", "benefit", "expenses", "claim", "claims", "schedule",
    "treatment", "clause", "section", "note", "notes", "condition", "conditions",
    # Domain words that appear in most wordings and do not identify what a note concerns.
    "hospital", "hospitalisation", "hospitalization", "admission", "admitted", "medical",
})


def content_words(text: str) -> set[str]:
    """Lowercased words of at least 4 letters, minus stopwords and the generic words of the wording."""
    words = re.findall(r"[a-z]{4,}", text.lower())
    return {w for w in words if w not in NOTE_STOPWORDS and w not in GENERIC_NOTE_WORDS}


def is_relevant_to_note(clause: Clause, note: Clause) -> bool:
    """A note concerns a clause when the note text names the clause's section number, or the clause heading
    shares a content word with the note."""
    if clause.section_no and len(clause.section_no) >= 2:
        if re.search(rf"(?<![\w.]){re.escape(clause.section_no)}(?!\w)", note.text):
            return True
    title = " ".join(clause.heading.split()[:TITLE_WORDS])
    return bool(content_words(title) & content_words(note.heading + " " + note.text))


def has_note_edges(clause: Clause, lookup: ClauseLookup) -> list[Edge]:
    """Structure edges for one clause (C.2):
    HAS_NOTE to the parent or a sibling whose heading is a note heading (cap 3);
    PARENT_CONTEXT to the parent clause when it carries its own body text (>= 80 characters) and is not a note."""
    if clause.doc_type != "wording" or not _is_prose(clause) or " > " not in clause.section_path:
        return []
    parts = clause.section_path.split(" > ")
    parent_path = " > ".join(parts[:-1])
    notes: list[Edge] = []
    context: list[Edge] = []
    for parent in lookup.by_key.get((clause.policy_id, normalize_key(parts[-2])), []):
        if parent.clause_id == clause.clause_id or not _is_prose(parent):
            continue
        if is_note_heading(parent.heading):
            if is_relevant_to_note(clause, parent):
                notes.append(_edge(clause.clause_id, parent.clause_id, "HAS_NOTE", parent.heading + ": " + parent.text, "structure"))
        elif len(parent.text) >= NOTE_PARENT_MIN_CHARS:
            context.append(_edge(clause.clause_id, parent.clause_id, "PARENT_CONTEXT", parent.text, "structure"))
        break
    siblings = [s for s in lookup.siblings.get((clause.policy_id, parent_path), []) if _is_prose(s)]
    for idx, sibling in enumerate(siblings):
        if sibling.clause_id == clause.clause_id or not is_note_heading(sibling.heading):
            continue
        # (ii) a note follows the clause it qualifies; (i) or the note names it or shares a content word with it.
        follows = idx > 0 and siblings[idx - 1].clause_id == clause.clause_id
        if follows or is_relevant_to_note(clause, sibling):
            notes.append(_edge(clause.clause_id, sibling.clause_id, "HAS_NOTE", sibling.heading + ": " + sibling.text, "structure"))
    return _dedupe_ids(notes)[:HAS_NOTE_CAP] + _dedupe_ids(context)


def _dedupe_ids(edges: list[Edge]) -> list[Edge]:
    seen: set[str] = set()
    out: list[Edge] = []
    for edge in edges:
        if edge.dst not in seen:
            seen.add(edge.dst)
            out.append(edge)
    return out


def _table_groups(rows: list[Clause]) -> dict[str, list[Clause]]:
    """Table rows grouped by their table (section_no without the row part: "C.t7r4" -> "C.t7")."""
    groups: dict[str, list[Clause]] = defaultdict(list)
    for row in rows:
        m = TABLE_GROUP_RE.match(row.section_no)
        groups[m.group(1) if m else row.section_no].append(row)
    return groups


def _under_of(rows: list[Clause]) -> str:
    """The "Under:" line of a table group: the heading the table sits under, plus its title."""
    first = rows[0].text.split("\n", 1)[0]
    return first[len("Under:"):].strip() if first.startswith("Under:") else ""


def _rank_rows(rows: list[Clause], sentence: str) -> list[Clause]:
    """Rows whose text shares the most content words with the sentence come first (then document order)."""
    wanted = content_words(sentence)
    return sorted(rows, key=lambda r: -len(content_words(r.text) & wanted))[:LIMITED_BY_TABLE_CAP]


def _table_targets(sentence: str, src: Clause, lookup: ClauseLookup) -> tuple[list[Clause], str | None]:
    """Table rows a LIMITED_BY_TABLE sentence points to. Returns (rows, reason when none: why it is unresolved).

    A named annexure or table ("Annexure II") needs a table group whose heading matches it (a row labelled with that
    heading, or an "Under:" line with fuzzy >= 85). "Table below" / "as per the table" needs a group under the same
    root section whose heading or first row shares >= 2 content words with the source heading or sentence. The
    page-proximity fallback is gone: a table that is not named is not linked."""
    rows = [r for r in lookup.table_rows.get(src.policy_id, []) if r.clause_id != src.clause_id]
    named = ANNEXURE_NAME_RE.search(sentence)
    if named is not None:
        token = named.group(1)
        phrase = f"Annexure {token}"
        pattern = re.compile(rf"\bannexure\s+{re.escape(token)}\b", re.IGNORECASE)
        matched = [r for r in rows if r.heading.strip().lower() == phrase.lower() or pattern.search(r.text.split("\n", 1)[0])]
        for group in _table_groups(rows).values():
            under = _under_of(group)
            if under and fuzz.token_set_ratio(phrase.lower(), under.lower()) >= NAME_MATCH_MIN_TABLE:
                matched.extend(r for r in group if r not in matched)
        if not matched:
            return [], "table_not_named"
        unique = {r.clause_id: r for r in matched}
        return _rank_rows(list(unique.values()), sentence), None
    if re.search(r"\bschedule\b", sentence, re.IGNORECASE):
        return [], "schedule_not_in_wording"  # the Policy Schedule is not in the wording corpus
    root = src.section_path.split(" > ")[0]
    wanted = content_words(src.heading) | content_words(sentence)
    matched = []
    for group in _table_groups(rows).values():
        if group[0].section_path.split(" > ")[0] != root:
            continue
        table_words = content_words(_under_of(group) + " " + group[0].heading)
        if len(table_words & wanted) >= TABLE_ROW_WORDS:
            matched.extend(group)
    if not matched:
        return [], "table_not_named"
    return _rank_rows(matched, sentence), None


def limited_by_table_edges(clause: Clause, lookup: ClauseLookup, stats: LinkStats) -> list[Edge]:
    """LIMITED_BY_TABLE: sentences that send the reader to a table or annexure (B). At most LIMITED_BY_TABLE_CAP rows."""
    if clause.doc_type != "wording" or not _is_prose(clause):
        return []
    found: list[Edge] = []
    for sentence in split_sentences(clause.text):
        if not TABLE_PHRASE_RE.search(sentence):
            continue
        stats.limited_sentences += 1
        rows, reason = _table_targets(sentence, clause, lookup)
        if reason is not None:
            stats.limited_no_table += 1
            stats.unresolved_reasons[reason] += 1
        for row in rows:
            found.append(_edge(clause.clause_id, row.clause_id, "LIMITED_BY_TABLE", sentence, "structure"))
    return _dedupe_ids(found)[:LIMITED_BY_TABLE_CAP]


def summarised_by_edges(clause: Clause, stats: LinkStats, lookup: ClauseLookup | None = None) -> list[Edge]:
    """SUMMARISED_BY: a CIS clause to the wording clauses it cites (B)."""
    if clause.doc_type != "cis":
        return []
    sentences = split_sentences(clause.text) or [clause.text]
    edges: list[Edge] = []
    for ref in clause.refs_raw:
        sentence = next((s for s in sentences if _squash(ref.raw) in _squash(s)), clause.text)
        for dst in _typed_targets(ref, sentence, clause, lookup):
            edges.append(_edge(clause.clause_id, dst, "SUMMARISED_BY", sentence, "structure"))
            stats.summarised_by += 1
    return edges


def term_pass(clause: Clause, stats: LinkStats) -> list[Edge]:
    """USES_DEFINITION from R4 references of a wording clause (C)."""
    if clause.doc_type != "wording":
        return []
    sentences = split_sentences(clause.text) or [clause.text]
    edges: list[Edge] = []
    for ref in clause.refs_raw:
        if ref.type != "R4" or not ref.target:
            continue
        sentence = next((s for s in sentences if _squash(ref.raw) in _squash(s)), clause.text)
        edges.append(_edge(clause.clause_id, ref.target, "USES_DEFINITION", sentence, "term"))
        stats.uses_definition += 1
    return edges


def _unique(edges: Iterable[Edge], stats: LinkStats) -> list[Edge]:
    """Drop self-edges and keep the first edge per (src, dst, type)."""
    seen: set[tuple[str, str, str]] = set()
    out: list[Edge] = []
    for edge in edges:
        if edge.src == edge.dst:
            stats.self_dropped += 1
            continue
        key = (edge.src, edge.dst, edge.type)
        if key in seen:
            stats.duplicate_dropped += 1
            continue
        seen.add(key)
        out.append(edge)
    return out


def _check_edges(edges: list[Edge], by_id: dict[str, Clause]) -> None:
    """Every endpoint exists and shares the source's policy (CIS -> wording only for SUMMARISED_BY)."""
    for edge in edges:
        src, dst = by_id[edge.src], by_id.get(edge.dst)
        if dst is None:
            raise ValueError(f"edge to unknown clause {edge.dst}")
        if src.policy_id != dst.policy_id:
            raise ValueError(f"edge crosses policies: {edge.src} -> {edge.dst}")
        if src.doc_type == "cis" and edge.type != "SUMMARISED_BY":
            raise ValueError(f"CIS clause with non-SUMMARISED_BY edge: {edge.src} {edge.type}")


def indegree_of(edges: list[Edge]) -> dict[str, int]:
    """In-degree counting USES_DEFINITION and REFERS_TO edges only (the damping input for E3)."""
    counts: Counter[str] = Counter(e.dst for e in edges if e.type in HUB_TYPES)
    return dict(sorted(counts.items()))


def build_graph(clauses: list[Clause]) -> LinkResult:
    """Run passes A to C over the clauses. Sets has_inline_exception on each clause (in place)."""
    lookup = ClauseLookup(clauses)
    stats = LinkStats()
    edges: list[Edge] = []
    cues: list[UnresolvedCue] = []
    last_prose: dict[str, Clause] = {}  # R4: the nearest preceding prose clause of each policy (document order)
    for clause in clauses:
        clause.has_inline_exception = False
        if clause.doc_type == "wording" and _is_prose(clause):
            stats.sources += 1
            rule_edges, clause_cues = rule_pass(clause, stats, lookup)
            edges.extend(rule_edges)
            cues.extend(clause_cues)
            clause.has_inline_exception = bool(clause_cues)
            last_prose[clause.policy_id] = clause
        if clause.doc_type == "wording" and clause.clause_type == "list_item":
            governing = last_prose.get(clause.policy_id)
            if governing is not None:
                edges.append(_edge(clause.clause_id, governing.clause_id, "PART_OF", clause.text, "structure"))
                stats.part_of += 1
        edges.extend(has_note_edges(clause, lookup))
        edges.extend(limited_by_table_edges(clause, lookup, stats))
        edges.extend(summarised_by_edges(clause, stats, lookup))
        edges.extend(term_pass(clause, stats))
    stats.has_note = sum(1 for e in edges if e.type == "HAS_NOTE")
    unique = sorted(_unique(edges, stats), key=lambda e: (e.src, e.type, e.dst))
    _check_edges(unique, lookup.by_id)
    return LinkResult(
        clauses=clauses,
        edges=unique,
        cues=cues,
        indegree=indegree_of(unique),
        stats=stats,
    )


def write_edges(edges: list[Edge], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for edge in edges:
            fh.write(edge.model_dump_json() + "\n")


def write_cues(cues: list[UnresolvedCue], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for cue in cues:
            fh.write(json.dumps(cue.model_dump(), ensure_ascii=False) + "\n")


def write_indegree(indegree: dict[str, int], path: Path) -> None:
    path.write_text(json.dumps(indegree, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _policy_of(clause_id: str) -> str:
    return clause_id.split(":", 1)[0]


def render_edge_report(result: LinkResult) -> str:
    """Markdown for data/processed/edge_report.md: counts, cue gaps, hubs, samples and all HDFC OVERRIDES."""
    by_id = {c.clause_id: c for c in result.clauses}
    policies = sorted({c.policy_id for c in result.clauses})
    lines = ["# Edge QA report (E1)", "", f"Sample seed: {SAMPLE_SEED}. Edge method counts and stats follow.", ""]
    lines.append("## Edges per type and policy")
    lines.append("")
    lines.append("| policy | " + " | ".join(EDGE_TYPES) + " | total |")
    lines.append("|---|" + "---|" * (len(EDGE_TYPES) + 1))
    for policy in policies:
        counts = Counter(e.type for e in result.edges if _policy_of(e.src) == policy)
        total = sum(counts.values())
        lines.append(f"| {policy} | " + " | ".join(str(counts.get(t, 0)) for t in EDGE_TYPES) + f" | {total} |")
    lines.append("")
    lines.append("## Unresolved cue sentences and inline exceptions per policy")
    lines.append("")
    lines.append("| policy | unresolved cues | OVERRIDES | EXCEPTION_OF | SUBJECT_TO | clauses with has_inline_exception |")
    lines.append("|---|---|---|---|---|---|")
    for policy in policies:
        cue_counts = Counter(c.cue_type for c in result.cues if _policy_of(c.clause_id) == policy)
        inline = sum(1 for c in result.clauses if c.policy_id == policy and c.has_inline_exception)
        lines.append(
            f"| {policy} | {sum(cue_counts.values())} | {cue_counts.get('OVERRIDES', 0)} | "
            f"{cue_counts.get('EXCEPTION_OF', 0)} | {cue_counts.get('SUBJECT_TO', 0)} | {inline} |"
        )
    lines.append("")
    lines.append("## Top 10 in-degree clauses per policy (USES_DEFINITION + REFERS_TO)")
    lines.append("")
    for policy in policies:
        ranked = [(cid, n) for cid, n in result.indegree.items() if _policy_of(cid) == policy][:10]
        ranked.sort(key=lambda item: -item[1])
        lines.append(f"### {policy}")
        for cid, n in ranked[:10]:
            lines.append(f"- {n}: {by_id[cid].section_path} :: {by_id[cid].heading[:80]} (`{cid}`)")
        lines.append("")
    lines.append(f"## {SAMPLE_PER_TYPE} random edges per type (seed {SAMPLE_SEED})")
    lines.append("")
    rng = random.Random(SAMPLE_SEED)
    for edge_type in EDGE_TYPES:
        pool = [e for e in result.edges if e.type == edge_type]
        lines.append(f"### {edge_type} ({len(pool)} edges)")
        for edge in rng.sample(pool, min(SAMPLE_PER_TYPE, len(pool))):
            src, dst = by_id[edge.src], by_id[edge.dst]
            lines.append(f"- {src.heading[:60]} -> {dst.heading[:60]} [{edge.method}]: {edge.evidence}")
        lines.append("")
    lines.append("## All OVERRIDES edges for hdfc-optima-secure")
    lines.append("")
    hdfc = [e for e in result.edges if e.type == "OVERRIDES" and _policy_of(e.src) == "hdfc-optima-secure"]
    for edge in hdfc:
        src, dst = by_id[edge.src], by_id[edge.dst]
        lines.append(f"- `{edge.src}` ({src.heading[:40]}) -> `{edge.dst}` ({dst.heading[:40]}): {edge.evidence}")
    if not hdfc:
        lines.append("- none")
    lines.append("")
    stats = result.stats
    lines.append("## Pass statistics")
    lines.append("")
    lines.append(
        f"Wording sources: {stats.sources}. Sentences: {stats.sentences}. Cue sentences with a resolved ref: "
        f"{stats.cue_resolved}. Cue sentences without one: {stats.cue_unresolved}. REFERS_TO emitted: {stats.refers_to}. "
        f"Refs in no sentence: {stats.orphan_refs}. Self edges dropped: {stats.self_dropped}. "
        f"Duplicates dropped: {stats.duplicate_dropped}. LIMITED_BY_TABLE sentences: {stats.limited_sentences}, "
        f"of which named no table: {stats.limited_no_table}. SUMMARISED_BY: {stats.summarised_by}. "
        f"USES_DEFINITION: {stats.uses_definition}."
    )
    return "\n".join(lines) + "\n"
