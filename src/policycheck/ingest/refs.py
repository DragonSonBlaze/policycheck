"""S5: cross-reference extraction and resolution, and the defined-term index.

Raw patterns (per clause text):
  R1  "Section 2.9", "clause 3", "Sr. No. 4", "point 2"  -> section number
  R2  "Excl03", "Code-Excl 07"                            -> exclusion code ExclNN
  R3  "as defined in <X>"                                  -> defined term named in X
  R4  a defined term of the same policy, matched case-sensitively as a whole word

Resolution targets are always the WORDING clauses of the same policy (a CIS clause cites the wording).
Nothing resolves across policies, and a clause never resolves to itself.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel
from rapidfuzz import fuzz

from policycheck.ingest.segment import Clause, RawRef

# Name anchor: the name written after a reference ("Section B-1 (Base Coverage)", "Section C.2 - Specific Exclusions").
NAME_PAREN_RE = re.compile(r"^\s*\(((?:[^()]|\([^()]*\)){3,120})\)")  # one nesting level: "(Pre-Existing Disease (PED))"
NAME_DASH_RE = re.compile(r"^\s*[-–:]\s*([^\n]{3,200})")
NAME_PUNCT_SPLIT_RE = re.compile(r"[.,;:()\[\]]")
NAME_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'&/]*")
NAME_MAX_WORDS = 6
NAME_MATCH_MIN = 85  # rapidfuzz token_set_ratio, 0-100

# A section number: optional letter with "." or "-" ("B.1", "B-1", "B1"), or a bare number. "B-1.1(Hospitalization)" stops at "(".
R1_RE = re.compile(r"\b(?:Section|section|Clause|clause|Sr\.?\s?No\.?|point)\s+((?:[A-H][.\-]?|\.)?\d+(?:\.\d+){0,3})")
R2_RE = re.compile(r"\b(?:Code[\s-]*)?Excl\s?(\d{2})\b")
R3_RE = re.compile(r"\bas defined (?:in|under) ([^,.;]{3,60})")
# Text that follows an R1 match and makes it a reference to a law, not to a clause of this policy.
EXTERNAL_FOLLOWERS = ("of the Insurance Act", "Income Tax", "IRDAI", "Act,", "Act ")
EXTERNAL_WINDOW_CHARS = 40
# Statute context around an R1 match: 80 characters after and 30 before. Any of these marks a law, not a clause.
STATUTE_AFTER_CHARS = 80
STATUTE_BEFORE_CHARS = 30
STATUTE_CONTEXT_RE = re.compile(r"\bact\b|regulation|code of|u/s|\brules\b|income tax", re.IGNORECASE)
TEXT_ALIAS_RE = re.compile(r"^([A-Z]{1,2}\d{1,2})\.\s")
TABLE_LABEL_RE = re.compile(r"[A-Z]{1,2}\d{1,2}")
GROUP_FORM_RE = re.compile(r"^([A-H])\.g(\d+)\.(.+)$")
LETTERS = "ABCDEFGH"
TERM_MIN_CHARS = 4
STOP_TERMS = frozenset({"policy", "company", "insured", "we", "you"})
TERM_BOUNDARY = r"(?<![A-Za-z0-9])"
CONTAINER_MAX_CHILDREN = 5
GROUP_SEGMENT_RE = re.compile(r"\.g\d+(?=\.|$)")
LETTER_DIGIT_RE = re.compile(r"^([A-H])(?=\d)")
LETTER_HYPHEN_RE = re.compile(r"^([A-H])-(?=\d)")  # "B-1.1" reads as "B.1.1"
ROOT_RE = re.compile(r"^([A-H])(?=[.\-]|$)")
NON_CLAUSE_TYPES = ("table_row", "cis_row", "list_item")
ACRONYM_STOPWORDS = frozenset({"of", "and", "the", "in", "for", "to", "a", "an", "on", "or"})


class TermEntry(BaseModel):
    """One row of data/processed/term_index.jsonl."""

    policy_id: str
    term_norm: str
    term: str
    clause_id: str


def normalize_key(section_no: str) -> str:
    """Lookup key for a section number: drop "#N", drop ".gN" group segments, and read "B1" as "B.1"."""
    key = GROUP_SEGMENT_RE.sub("", section_no.split("#")[0])
    key = LETTER_HYPHEN_RE.sub(r"\1.", key)
    key = LETTER_DIGIT_RE.sub(r"\1.", key)
    return key.strip().lstrip(".")


def clause_keys(section_no: str, text: str = "") -> list[str]:
    """Every key a clause answers to. "A.g2.9" answers "A.9" (stripped), "2.9" (its printed number) and "A.2.9".
    A clause whose text opens with a printed label ("B13. In-patient ...") also answers to that label ("B.13")."""
    keys = [normalize_key(section_no)]
    alias = TEXT_ALIAS_RE.match(text.lstrip())
    if alias:
        keys.append(normalize_key(alias.group(1)))
    m = GROUP_FORM_RE.match(section_no.split("#")[0])
    if m:
        letter, group, rest = m.groups()
        keys += [f"{group}.{rest}", f"{letter}.{group}.{rest}"]
    return list(dict.fromkeys(keys))


def statute_context(text: str, start: int, end: int) -> bool:
    """True when the 80 characters after or 30 before a match name a statute, rule or regulation."""
    window = text[max(0, start - STATUTE_BEFORE_CHARS) : end + STATUTE_AFTER_CHARS]
    return STATUTE_CONTEXT_RE.search(window) is not None


def _root(key: str) -> str | None:
    """Top-level letter of a normalised key ("C.2.9" -> "C"); None for Excl/front/row keys."""
    m = ROOT_RE.match(key)
    return m.group(1) if m else None


def normalize_term(term: str) -> str:
    """Lowercase, with runs of hyphens and spaces collapsed to one space."""
    return re.sub(r"[\s\-]+", " ", term.lower()).strip()


def build_term_index(clauses: Iterable[Clause]) -> list[TermEntry]:
    """Defined terms from wording definition clauses, one entry per (policy, term, clause)."""
    entries: list[TermEntry] = []
    seen: set[tuple[str, str, str]] = set()
    for clause in clauses:
        if clause.doc_type != "wording" or clause.clause_type != "definition" or not clause.defines_term:
            continue
        key = (clause.policy_id, clause.defines_term, clause.clause_id)
        if key in seen:
            continue
        seen.add(key)
        entries.append(
            TermEntry(
                policy_id=clause.policy_id,
                term_norm=normalize_term(clause.defines_term),
                term=clause.defines_term,
                clause_id=clause.clause_id,
            )
        )
    return entries


@dataclass
class Stats:
    """Counts behind the S5 report and the gate."""

    # (policy_id, source doc_type, ref type, status) -> count; status: resolved | container | unresolved
    found: Counter[tuple[str, str, str, str]] = field(default_factory=Counter)
    dropped_external: int = 0
    dropped_self: int = 0
    tie_broken: int = 0
    unresolved_raw: Counter[str] = field(default_factory=Counter)
    cross_policy: int = 0
    self_refs_out: int = 0
    name_mismatch: int = 0  # R3: section refs whose captured name matches no candidate, left unresolved

    def pct(self, policy_id: str | None, doc_type: str, types: tuple[str, ...]) -> tuple[int, int, float]:
        """(resolved, total, percent). Resolved counts clause and container resolutions."""
        total = resolved = 0
        for (pol, dt, typ, status), n in self.found.items():
            if (policy_id is not None and pol != policy_id) or dt != doc_type or typ not in types:
                continue
            total += n
            if status != "unresolved":
                resolved += n
        return resolved, total, (100.0 * resolved / total if total else 0.0)

    def policies(self) -> list[str]:
        return sorted({pol for pol, _, _, _ in self.found})


class ClauseIndex:
    """Lookups over the wording clauses of each policy: section keys, container children, defined terms."""

    def __init__(self, clauses: list[Clause], terms: list[TermEntry]) -> None:
        self.by_clause_id: dict[str, Clause] = {c.clause_id: c for c in clauses}
        self.by_key: dict[tuple[str, str], list[Clause]] = defaultdict(list)
        self.children: dict[tuple[str, str], list[Clause]] = defaultdict(list)
        wording = [c for c in clauses if c.doc_type == "wording"]
        # Name anchor (step 1): every wording clause of a policy that can carry a heading match.
        self.named_by_policy: dict[str, list[Clause]] = defaultdict(list)
        for clause in wording:
            if clause.clause_type not in NON_CLAUSE_TYPES:
                self.named_by_policy[clause.policy_id].append(clause)
        for clause in wording:
            for key in clause_keys(clause.section_no, clause.text):
                if clause not in self.by_key[(clause.policy_id, key)]:
                    self.by_key[(clause.policy_id, key)].append(clause)
        for clause in wording:  # document order: each heading collects its descendants in that order
            for ancestor in clause.section_path.split(" > ")[:-1]:
                key = (clause.policy_id, normalize_key(ancestor))
                if key not in self.by_key and clause not in self.children[key]:
                    self.children[key].append(clause)
        # Table rows whose first cell is a label ("B10", "B32"): used only when no prose clause has the key.
        self.table_alias: dict[tuple[str, str], list[Clause]] = defaultdict(list)
        for clause in wording:
            if clause.clause_type == "table_row" and TABLE_LABEL_RE.fullmatch(clause.heading.strip()):
                self.table_alias[(clause.policy_id, normalize_key(clause.heading.strip()))].append(clause)
        self.terms_by_norm: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.term_strings: dict[str, list[str]] = defaultdict(list)
        for entry in terms:
            ids = self.terms_by_norm[(entry.policy_id, entry.term_norm)]
            if entry.clause_id not in ids:
                ids.append(entry.clause_id)
            if entry.term not in self.term_strings[entry.policy_id]:
                self.term_strings[entry.policy_id].append(entry.term)
        self._patterns: dict[str, list[tuple[str, re.Pattern[str]]]] = {}

    def s_prefixed(self, policy_id: str) -> bool:
        return any(
            re.fullmatch(r"S\d+(?:\.\d+)*", key) for (pol, key) in self.by_key if pol == policy_id
        )

    def term_patterns(self, policy_id: str) -> list[tuple[str, re.Pattern[str]]]:
        if policy_id not in self._patterns:
            patterns = []
            for term in self.term_strings.get(policy_id, []):
                if len(term) < TERM_MIN_CHARS or term.lower() in STOP_TERMS:
                    continue
                patterns.append((term, re.compile(TERM_BOUNDARY + re.escape(term) + r"(?![A-Za-z0-9])")))
            self._patterns[policy_id] = patterns
        return self._patterns[policy_id]


@dataclass(frozen=True)
class Resolution:
    """Outcome of one lookup. kind: clause | container | self | ambiguous | none."""

    kind: str
    targets: tuple[str, ...] = ()
    reason: str = ""
    tie_broken: bool = False


def pick_clause(cands: list[Clause], src: Clause, ref_type: str) -> Resolution:
    """Choose one clause among candidates that share a key. Tie-breaks, in order: same top-level letter as the
    referring clause; not table_row/cis_row; (R2) exclusion type; un-suffixed id; longest text."""
    cands = [c for c in cands if c.clause_id != src.clause_id]
    if not cands:
        return Resolution("self")
    if len(cands) == 1:
        return Resolution("clause", (cands[0].clause_id,))
    original = len(cands)

    def narrow(keep: Callable[[Clause], bool]) -> None:
        nonlocal cands
        kept = [c for c in cands if keep(c)]
        if kept:
            cands = kept

    own = _root(normalize_key(src.section_no))
    if own is not None:
        narrow(lambda c: _root(normalize_key(c.section_no)) == own)
    narrow(lambda c: c.clause_type not in NON_CLAUSE_TYPES)
    if ref_type == "R2":
        narrow(lambda c: c.clause_type == "exclusion")
    narrow(lambda c: "#" not in c.clause_id)
    if len(cands) > 1:
        longest = max(len(c.text) for c in cands)
        top = [c for c in cands if len(c.text) == longest]
        if len(top) == 1:
            cands = top
    if len(cands) == 1:
        return Resolution("clause", (cands[0].clause_id,), tie_broken=original > 1)
    return Resolution("ambiguous", reason=f"ambiguous: {len(cands)} clauses share this section")


def extract_name(text: str, end: int) -> str | None:
    """The name written right after a reference ending at `end`: a parenthesised name, or the words after a dash
    or colon (up to NAME_MAX_WORDS, stopping at punctuation). Lettered sub-items like "(k)" are not names."""
    rest = text[end : end + 200]
    paren = NAME_PAREN_RE.match(rest)
    if paren and re.search(r"[A-Za-z]{3}", paren.group(1)):
        return " ".join(paren.group(1).split())
    dash = NAME_DASH_RE.match(rest)
    if dash:
        head = NAME_PUNCT_SPLIT_RE.split(dash.group(1), maxsplit=1)[0]
        words = NAME_WORD_RE.findall(head)[:NAME_MAX_WORDS]
        if words:
            return " ".join(words)
    return None


def name_score(name: str, heading: str) -> float:
    """token_set_ratio of a referenced name against a clause heading, case-insensitive (0-100)."""
    if not heading.strip():
        return 0.0
    return float(fuzz.token_set_ratio(name.lower(), heading.lower()))


def is_acronym_of(name: str, text: str) -> bool:
    """True when the name is the initials of the words of text ("PED" for "Pre-Existing Disease")."""
    letters = re.sub(r"[^A-Za-z]", "", name)
    if len(letters) < 2 or not name.strip().isupper() and len(name.strip()) > 6:
        return False
    words = [w for w in re.split(r"[\s\-/]+", re.sub(r"[()]", " ", text)) if w and w.lower() not in ACRONYM_STOPWORDS]
    initials = "".join(w[0] for w in words if w[0].isalpha()).upper()
    return len(words) >= 2 and initials == letters.upper()


def clause_name_hit(name: str, clause: Clause) -> bool:
    """A referenced name matches a clause when it fuzzy-matches the heading or the defined term (token_set_ratio
    >= NAME_MATCH_MIN), or when it is the acronym of the heading or the defined term."""
    texts = [clause.heading] + ([clause.defines_term] if clause.defines_term else [])
    for text in texts:
        if name_score(name, text) >= NAME_MATCH_MIN or is_acronym_of(name.strip(), text):
            return True
    return False


def _is_exact(clause: Clause, key: str) -> bool:
    """The clause's own printed number is the key ("B.1"), not a group-form alias ("B.g2.1" answers to "B.1")."""
    return GROUP_SEGMENT_RE.search(clause.section_no.split("#")[0]) is None and normalize_key(clause.section_no) == key


def name_anchor(index: ClauseIndex, src: Clause, key: str, name: str) -> Resolution | None:
    """Step 1. A candidate whose heading fuzzy-matches the name wins over every other rule. Key candidates are
    tried first; when none matches, all clauses of the policy are searched by heading. None when nothing matches."""
    pol = src.policy_id
    key_cands = [c for c in index.by_key.get((pol, key), []) if c.clause_id != src.clause_id]
    hits = [c for c in key_cands if clause_name_hit(name, c)]
    if not hits:
        hits = [c for c in index.named_by_policy.get(pol, []) if c.clause_id != src.clause_id and clause_name_hit(name, c)]
    if not hits:
        return None
    res = pick_clause(hits, src, "R1")
    return res if res.kind == "clause" else None


def _lettered_variants(key: str) -> list[str]:
    """Prefixes a bare number may carry: a lettered section ("C.2.9") or an S-prefixed one ("S1", "S1.17")."""
    return [f"{letter}.{key}" for letter in LETTERS] + [f"S{key}"]


def resolve_section(index: ClauseIndex, src: Clause, ref_type: str, raw_no: str, name: str | None = None) -> Resolution:
    """Resolve an R1 or R2 section key inside the source policy's wording.
    Order: name anchor (step 1), exact printed number over alias keys (step 2), then the tie-break chain (step 3)."""
    key = normalize_key(raw_no)
    pol = src.policy_id
    if name and ref_type == "R1":
        named = name_anchor(index, src, key, name)
        if named is not None:
            return named
        # R3: the key has candidates, but the captured name matches none of them (or any clause of the policy).
        # Resolving to the key candidate would cite the wrong clause ("B.1.49 (PED)" -> Portability), so: unresolved.
        if any(c.clause_id != src.clause_id for c in index.by_key.get((pol, key), [])):
            return Resolution("none", reason="name_mismatch")
    direct = index.by_key.get((pol, key), [])
    exact = [c for c in direct if c.clause_id != src.clause_id and _is_exact(c, key)]
    if exact:
        direct = exact
    if direct:
        return pick_clause(direct, src, ref_type)
    if index.table_alias.get((pol, key)):
        return pick_clause(index.table_alias[(pol, key)], src, ref_type)
    if key[:1].isdigit() and index.s_prefixed(pol):
        # Policies that number top-level sections "S1", "S2" (Tata): a bare "Section N" means SN first.
        s_hits = index.by_key.get((pol, f"S{key}"), [])
        if s_hits:
            return pick_clause(s_hits, src, ref_type)
    kids = index.children.get((pol, key), [])
    if kids:
        return _container(kids, src)
    if key[:1].isdigit():  # a bare number: try each lettered prefix
        hits = {v: index.by_key[(pol, v)] for v in _lettered_variants(key) if index.by_key.get((pol, v))}
        if len(hits) == 1:
            (group,) = hits.values()
            return pick_clause(group, src, ref_type)
        if len(hits) > 1:
            union = [c for group in hits.values() for c in group if c.clause_id != src.clause_id]
            own = _root(normalize_key(src.section_no))
            narrowed = [c for c in union if own and _root(normalize_key(c.section_no)) == own]
            if len(narrowed) == 1:
                return Resolution("clause", (narrowed[0].clause_id,), tie_broken=True)
            return Resolution("ambiguous", reason=f"ambiguous lettered prefix for {key}: {', '.join(sorted(hits))}")
        letter_kids = {v: index.children[(pol, v)] for v in _lettered_variants(key) if index.children.get((pol, v))}
        if len(letter_kids) == 1:
            (group,) = letter_kids.values()
            return _container(group, src)
    return Resolution("none", reason=f"section {key} not found in the wording of this policy")


def _container(kids: list[Clause], src: Clause) -> Resolution:
    children = [c for c in kids if c.clause_id != src.clause_id][:CONTAINER_MAX_CHILDREN]
    if not children:
        return Resolution("self")
    return Resolution("container", tuple(c.clause_id for c in children))


def resolve_term(index: ClauseIndex, src: Clause, term_norm: str) -> Resolution:
    ids = index.terms_by_norm.get((src.policy_id, term_norm), [])
    if not ids:
        return Resolution("none", reason=f"no defined term '{term_norm}' in this policy")
    return pick_clause([index.by_clause_id[i] for i in ids], src, "R4")


def _is_external(window: str) -> bool:
    return any(token in window for token in EXTERNAL_FOLLOWERS)


@dataclass(frozen=True)
class _Match:
    ref_type: str
    raw: str
    resolution: Resolution


def _matches(src: Clause, index: ClauseIndex, stats: Stats) -> list[_Match]:
    out: list[_Match] = []
    for m in R1_RE.finditer(src.text):
        if _is_external(src.text[m.end() : m.end() + EXTERNAL_WINDOW_CHARS]) or statute_context(
            src.text, m.start(), m.end()
        ):
            stats.dropped_external += 1
            continue
        name = extract_name(src.text, m.end())
        out.append(_Match("R1", m.group(0), resolve_section(index, src, "R1", m.group(1), name)))
    for m in R2_RE.finditer(src.text):
        out.append(_Match("R2", m.group(0), resolve_section(index, src, "R2", f"Excl{m.group(1)}")))
    for m in R3_RE.finditer(src.text):
        named = m.group(1).strip()
        if _is_external(named) or re.search(r"\bAct\b|\bIRDAI", named):
            continue
        norm = normalize_term(re.sub(r"^(?:the|our|a|an)\s+", "", named, flags=re.IGNORECASE))
        out.append(_Match("R3", m.group(0), resolve_term(index, src, norm)))
    for term, pattern in index.term_patterns(src.policy_id):
        if src.defines_term and normalize_term(term) == normalize_term(src.defines_term):
            continue  # a definition naming its own term is not a reference
        if pattern.search(src.text):
            out.append(_Match("R4", term, resolve_term(index, src, normalize_term(term))))
    return out


def resolve_clause(src: Clause, index: ClauseIndex, stats: Stats) -> tuple[list[RawRef], list[str], list[tuple[str, str, str]]]:
    """refs_raw, refs_out and unresolved (type, raw, reason) for one clause. Self-matches are dropped and counted."""
    raw_refs: list[RawRef] = []
    unresolved: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, tuple[str, ...]]] = set()
    for match in _matches(src, index, stats):
        res = match.resolution
        if res.kind == "self":
            stats.dropped_self += 1
            continue
        if res.tie_broken:
            stats.tie_broken += 1
        if res.reason == "name_mismatch":
            stats.name_mismatch += 1
        for target in res.targets:
            if not target.startswith(f"{src.policy_id}:wording:"):
                stats.cross_policy += 1  # guard: should stay 0 by construction
                break
        if res.kind in ("clause", "container"):
            ref = RawRef(
                type=match.ref_type,  # type: ignore[arg-type]
                raw=match.raw,
                target=res.targets[0] if res.kind == "clause" else None,
                target_type=res.kind,  # type: ignore[arg-type]
                children=list(res.targets) if res.kind == "container" else [],
            )
            status = "resolved" if res.kind == "clause" else "container"
        else:
            ref = RawRef(type=match.ref_type, raw=match.raw)  # type: ignore[arg-type]
            status = "unresolved"
        sig = (ref.type, ref.raw, res.targets)
        if sig in seen:
            continue
        seen.add(sig)
        raw_refs.append(ref)
        stats.found[(src.policy_id, src.doc_type, ref.type, status)] += 1
        if status == "unresolved":
            stats.unresolved_raw[match.raw] += 1
            unresolved.append((ref.type, ref.raw, res.reason))
    refs_out = sorted({t for r in raw_refs for t in ([r.target] if r.target else r.children)})
    stats.self_refs_out += sum(1 for t in refs_out if t == src.clause_id)
    return raw_refs, refs_out, unresolved


@dataclass(frozen=True)
class Unresolved:
    clause_id: str
    policy_id: str
    doc_type: str
    ref_type: str
    raw: str
    reason: str


def run_refs(clauses: list[Clause]) -> tuple[list[Clause], list[TermEntry], list[Unresolved], Stats]:
    """Resolve references for every clause (in place) and build the term index."""
    terms = build_term_index(clauses)
    index = ClauseIndex(clauses, terms)
    stats = Stats()
    unresolved: list[Unresolved] = []
    for clause in clauses:
        clause.refs_raw, clause.refs_out, rows = resolve_clause(clause, index, stats)
        for ref_type, raw, reason in rows:
            unresolved.append(Unresolved(clause.clause_id, clause.policy_id, clause.doc_type, ref_type, raw, reason))
    return clauses, terms, unresolved, stats


GATE_MIN_REFS = 10


def gate_status(stats: Stats, threshold: float) -> tuple[list[tuple[str, float]], float, bool]:
    """Gate: every wording with >= GATE_MIN_REFS R1+R2 refs must reach `threshold`, and the overall wording
    rate must reach it too. Wordings with fewer refs count toward the overall rate only.
    Returns (failing policies with their rate, overall rate, overall ok)."""
    failing = []
    for policy in stats.policies():
        _, total, pct = stats.pct(policy, "wording", ("R1", "R2"))
        if total >= GATE_MIN_REFS and pct < threshold:
            failing.append((policy, pct))
    _, _, overall = _overall(stats, "wording")
    return failing, overall, overall >= threshold


def gate_passes(stats: Stats, threshold: float) -> bool:
    failing, _, overall_ok = gate_status(stats, threshold)
    return not failing and overall_ok


def write_clauses(clauses: list[Clause], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for clause in clauses:
            fh.write(clause.model_dump_json() + "\n")


def write_term_index(terms: list[TermEntry], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for entry in terms:
            fh.write(json.dumps(entry.model_dump(), ensure_ascii=False) + "\n")


def write_unresolved(rows: list[Unresolved], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["clause_id", "policy_id", "doc_type", "ref_type", "raw", "reason"])
        for row in rows:
            writer.writerow([row.clause_id, row.policy_id, row.doc_type, row.ref_type, row.raw, row.reason])


REPORT_KEY = "S5-refs"


def render_refs_section(terms: list[TermEntry], unresolved: list[Unresolved], stats: Stats, threshold: float) -> str:
    """Markdown for the S5 references part of segmentation_report.md."""
    lines = ["## S5: References and term index", ""]
    lines.append(
        "Targets are wording clauses of the same policy (CIS clauses resolve against the wording). "
        "Keys: `.gN` groups and `#N` suffixes stripped, `B1` read as `B.1`. Ties: own letter, not table/CIS row, "
        "exclusion type (R2), un-suffixed id, longest text."
    )
    lines.append(
        f"External-Act R1 matches dropped: {stats.dropped_external}. Self-matches dropped: {stats.dropped_self}. "
        f"Ties broken by rule: {stats.tie_broken}. Cross-policy refs: {stats.cross_policy}. "
        f"Self refs in refs_out: {stats.self_refs_out}. Term index entries: {len(terms)}. "
        f"Refs left unresolved by the name-mismatch guard (R3): {stats.name_mismatch}."
    )
    lines.append("")
    lines.append("| policy | doc_type | type | resolved (clause) | container | unresolved |")
    lines.append("|---|---|---|---|---|---|")
    for policy in stats.policies():
        for doc_type in ("wording", "cis"):
            for ref_type in ("R1", "R2", "R3", "R4"):
                counts = {s: stats.found.get((policy, doc_type, ref_type, s), 0) for s in ("resolved", "container", "unresolved")}
                if sum(counts.values()):
                    lines.append(
                        f"| {policy} | {doc_type} | {ref_type} | {counts['resolved']} | {counts['container']} | {counts['unresolved']} |"
                    )
    lines.append("")
    lines.append("R1+R2 resolution (resolved clause or container / all):")
    lines.append("")
    lines.append("| policy | wording | CIS -> wording |")
    lines.append("|---|---|---|")
    for policy in stats.policies():
        _, wt, wp = stats.pct(policy, "wording", ("R1", "R2"))
        _, ct, cp = stats.pct(policy, "cis", ("R1", "R2"))
        lines.append(f"| {policy} | {wp:.1f}% (of {wt}) | {cp:.1f}% (of {ct}) |")
    _, ow, op = _overall(stats, "wording")
    _, oc, ocp = _overall(stats, "cis")
    lines.append(f"| **overall** | **{op:.1f}% (of {ow})** | **{ocp:.1f}% (of {oc})** |")
    failing, overall, overall_ok = gate_status(stats, threshold)
    verdict = "PASS" if gate_passes(stats, threshold) else "FAIL"
    detail = ", ".join(f"{p} {pct:.1f}%" for p, pct in failing) or "none"
    lines.append("")
    lines.append(
        f"**Gate ({GATE_MIN_REFS}+ refs per wording >= {threshold:.0f}%, and overall wording >= {threshold:.0f}%): "
        f"{verdict}. Per-wording failures: {detail}. Overall {overall:.1f}% ({'ok' if overall_ok else 'below'}).**"
    )
    lines.append("")
    lines.append("Top 10 unresolved raw strings (all types):")
    for raw, count in stats.unresolved_raw.most_common(10):
        lines.append(f"- `{raw}`: {count}")
    lines.append("")
    return "\n".join(lines) + "\n"


def _overall(stats: Stats, doc_type: str) -> tuple[int, int, float]:
    total = resolved = 0
    for (_, dt, typ, status), n in stats.found.items():
        if dt == doc_type and typ in ("R1", "R2"):
            total += n
            if status != "unresolved":
                resolved += n
    return resolved, total, (100.0 * resolved / total if total else 0.0)


def upsert_report_section(path: Path, key: str, body: str) -> None:
    """Replace the block between <!-- key:start --> and <!-- key:end --> markers, or append it."""
    start, end = f"<!-- {key}:start -->", f"<!-- {key}:end -->"
    block = f"{start}\n{body.rstrip()}\n{end}\n"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if start in text and end in text:
        pre = text[: text.index(start)]
        post = text[text.index(end) + len(end) :].lstrip("\n")
        text = pre + block + (f"\n{post}" if post else "")
    else:
        text = text.rstrip() + "\n\n" + block
    path.write_text(text, encoding="utf-8")
