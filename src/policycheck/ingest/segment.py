"""S4: split cleaned page text into clauses with IDs, section paths, clause types and defined terms.

Markers come from ingest/markers.py (M1 exclusion code, M2 lettered section, M3 numbered item).
Per-insurer overrides live in ingest/rules/<policy_id>.yaml and are applied on top of the markers.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from policycheck.ingest.clean import PageRecord, c1_normalize_unicode
from policycheck.ingest.tables import WordingTable, is_list_grid, is_numeric_cell
from policycheck.ingest.markers import (
    EXCLUSION_CODE_RE,
    LABELLED_CLAUSE_RE,
    split_section_label,
    LETTERED_SECTION_RES,
    NUMBERED_ITEM_RES,
    SIMPLER_VERSION_TAG,
    is_sub_item,
)

RULES_DIR = Path(__file__).resolve().parent / "rules"
HEADING_MAX_CHARS = 120
SHORT_CLAUSE_CHARS = 40
MAX_TOKENS = 1500
DEFINITION_TERM_MAX_WORDS = 6
SPLIT_TARGET_TOKENS = 1200
EXCLUSION_HEADING_MAX_PREFIX = 60
# A quoted defined term that starts a definition ("Accident" or "Accidental" means, "Insured" / "Insured
# Person" means): a line break is put in front of it even when the PDF text joined it to the line above.
DEFINITION_BREAK_RE = re.compile(
    r'(?<!\bor)(?<!/)(?<=\S)\s+(?="[^"]{2,100}"(?=(?:\s*\([^)]*\))?(?:\s*(?:or|/)\s*"[^"]+")*\s*means\b))'
)
SENTENCE_BREAK_RE = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")

ClauseType = Literal[
    "definition",
    "benefit",
    "exclusion",
    "waiting_period",
    "sublimit",
    "copay",
    "condition",
    "claims_process",
    "cis_row",
    "table_row",
    "list_item",
    "other",
]


class RawRef(BaseModel):
    """One reference found in a clause (S5).

    `target_type` is "clause" (target = clause_id), "container" (a heading with child clauses; `children`
    lists up to 5 child clause_ids in document order) or None (unresolved).
    """

    type: Literal["R1", "R2", "R3", "R4"]
    raw: str
    target: str | None = None
    target_type: Literal["clause", "container"] | None = None
    children: list[str] = Field(default_factory=list)


class Clause(BaseModel):
    """One clause as written to data/processed/clauses.jsonl."""

    clause_id: str
    policy_id: str
    doc_type: Literal["wording", "cis"]
    section_no: str
    section_path: str
    heading: str
    text: str
    page_start: int
    page_end: int
    clause_type: ClauseType
    defines_term: str | None = None
    refs_raw: list[RawRef] = Field(default_factory=list)
    refs_out: list[str] = Field(default_factory=list)
    # E1: a sentence in this clause carries an exception/override cue but no resolved reference (set by ingest link).
    has_inline_exception: bool = False


class ExtraMarker(BaseModel):
    """A per-insurer marker added on top of M1-M3.

    `pattern` needs the named group used by `id_template` ("{no}" by default), or a literal template.
    `slug_group` turns that group into a lowercase slug ("Pre-existing Disease" -> "pre-existing-disease")
    for term-led definitions, and `heading_group` takes the clause heading from a named group.
    """

    pattern: str
    kind: Literal["container", "item"]
    id_template: str = "{no}"
    slug_group: str | None = None
    heading_group: str | None = None


class SegmentRules(BaseModel):
    """Overrides from ingest/rules/<policy_id>.yaml."""

    extra_markers: list[ExtraMarker] = Field(default_factory=list)
    disable_markers: list[Literal["M1", "M2", "M3"]] = Field(default_factory=list)
    skip_pages: list[int] = Field(default_factory=list)
    other_pages: list[int] = Field(default_factory=list)


def load_rules(policy_id: str, rules_dir: Path = RULES_DIR) -> SegmentRules:
    """Load the YAML overrides for one policy; a missing or empty file means no overrides."""
    path = rules_dir / f"{policy_id}.yaml"
    if not path.is_file():
        return SegmentRules()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return SegmentRules.model_validate(data)


@dataclass
class _Line:
    """One logical line of page text. A line joined across a page break spans two pages."""

    text: str
    page_start: int
    page_end: int


@dataclass(frozen=True)
class _Hit:
    """A marker found at the start of a line."""

    kind: Literal["container", "item", "excl"]
    section: str
    rest: str
    heading: str | None = None
    sequence: str | None = None  # numbering namespace for numbered items ("m3", "extra")


@dataclass(frozen=True)
class _Frame:
    """An open lettered (or override) section on the stack."""

    section_no: str
    heading: str

    @property
    def root(self) -> str:
        return self.section_no.split(".")[0]

    @property
    def depth(self) -> int:
        return self.section_no.count(".") + 1


@dataclass
class _Draft:
    """A clause under construction."""

    section_no: str
    heading: str
    rest: str
    ancestors: tuple[_Frame, ...]
    origin: Literal["front", "container", "leaf", "excl", "simpler", "table_row", "cis_row", "list_item"]
    lines: list[_Line] = field(default_factory=list)
    has_body: bool = False
    forced_other: bool = False
    path_override: str | None = None
    display_heading: str | None = None  # stored heading (see _heading_display); heading is used by the rules


# Words that start a body sentence. A heading that runs straight into one of them ("Aggregate Deductible The
# Insured Person shall ...") is cut before it, once the heading already has at least two words.
SENTENCE_STARTERS = ("The", "We", "Our", "You", "Your", "In", "If", "This", "Any", "All", "Such", "It", "Where",
                     "When", "Subject", "Expenses")
SENTENCE_STARTER_RE = re.compile(r"(?:%s)[,.;]?" % "|".join(SENTENCE_STARTERS))
HEADING_MIN_WORDS_BEFORE_STARTER = 2


def _cut_at_sentence_starter(rest: str) -> str:
    """Cut the heading at the start of `rest` before the first sentence-starter word after two heading words.

    A definition heading ("Pre-hospitalization Medical Expenses means Medical Expenses incurred ...") is left
    alone: its term contains starter words such as "Expenses", and the word "means" marks the end of the term.
    `rest` starts with the heading; the returned heading is a prefix of it.
    """
    heading = rest.split(":", 1)[0].strip()
    if re.search(r"\bmeans\b", heading):
        return heading
    for index, match in enumerate(re.finditer(r"\S+", heading)):
        if index >= HEADING_MIN_WORDS_BEFORE_STARTER and SENTENCE_STARTER_RE.fullmatch(match.group()):
            return heading[: match.start()].rstrip()
    return heading


def _heading_of(rest: str) -> str:
    """Heading = text after the marker, up to the first ':' or line end (max 120 chars).

    Used for the rules (clause type, defined term, context). The stored heading is `_heading_display`.
    """
    text = rest.lstrip(" .:-–)\t").split(":", 1)[0].strip()
    return text[:HEADING_MAX_CHARS]


def _heading_display(rest: str) -> str:
    """Heading as stored on the clause: `_heading_of`, but cut before a body sentence starter when the heading
    has no ':' in its first 120 characters ("Aggregate Deductible The Insured Person shall ..." -> "Aggregate
    Deductible"). Only the stored heading changes: clause type and defined terms keep using `_heading_of`.
    """
    stripped = rest.lstrip(" .:-–)\t")
    if ":" in stripped[:HEADING_MAX_CHARS]:
        return _heading_of(rest)
    return _cut_at_sentence_starter(stripped)[:HEADING_MAX_CHARS]


class _MarkerMatcher:
    """Matches M1-M3 plus per-policy extra markers at the start of a line."""

    def __init__(self, rules: SegmentRules) -> None:
        self._extra = [(re.compile(spec.pattern), spec) for spec in rules.extra_markers]
        self._disabled = set(rules.disable_markers)

    def match(self, text: str) -> _Hit | None:
        for pattern, spec in self._extra:
            m = pattern.match(text)
            if m:
                groups = {k: (v or "") for k, v in m.groupdict().items()}
                if spec.slug_group:
                    groups[spec.slug_group] = _slug(groups[spec.slug_group])
                section = spec.id_template.format(**groups)
                heading = m.group(spec.heading_group) if spec.heading_group else None
                return _Hit(spec.kind, section, text[m.end() :], heading, "extra")
        if "M1" not in self._disabled:
            hit = self._match_exclusion(text)
            if hit:
                return hit
        if "M2" not in self._disabled:
            for pattern in LETTERED_SECTION_RES:
                m = pattern.match(text)
                if m:
                    return _Hit("container", m.group(1), text[m.end(1) :])
        if "M2" not in self._disabled:
            m = LABELLED_CLAUSE_RE.match(text)
            if m:
                return _Hit("item", m.group(1), text[m.end(1) :], None, "label")
        if "M3" not in self._disabled:
            for pattern in NUMBERED_ITEM_RES:
                m = pattern.match(text)
                if m:
                    return _Hit("item", m.group(1), text[m.end(1) :], None, "m3")
        return None

    @staticmethod
    def _match_exclusion(text: str) -> _Hit | None:
        """M1, but only when the code sits in a heading ("... (Code-Excl03)") rather than mid-sentence."""
        m = EXCLUSION_CODE_RE.match(text)
        if not m:
            return None
        prefix = text[: m.start(1)]
        # A heading such as "Pre-existing Diseases (Excl01):" is short; a code after a long run of words
        # is a cross-reference inside a sentence ("... as set out in Excl02") and is not a marker.
        if prefix.strip() and len(prefix) > EXCLUSION_HEADING_MAX_PREFIX and not re.search(
            r"code", prefix, re.IGNORECASE
        ):
            return None
        return _Hit("excl", m.group(1).replace(" ", ""), text)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _pop_for(stack: list[_Frame], section: str) -> None:
    """Close open sections that a new container at `section` ends (other root, or same or deeper level)."""
    root = section.split(".")[0]
    depth = section.count(".") + 1
    while stack and (stack[-1].root != root or stack[-1].depth >= depth):
        stack.pop()


def build_lines(
    pages: Sequence[PageRecord], starts_marker: Callable[[str], bool]
) -> list[_Line]:
    """Flatten page text to logical lines, joining a sentence that breaks across a page boundary."""
    out: list[_Line] = []
    prev_page: int | None = None
    prev_has_simpler = False
    for page in pages:
        source = page.text_prose if page.text_prose is not None else page.text_clean
        texts = [
            piece.strip()
            for ln in source.splitlines()
            for part in DEFINITION_BREAK_RE.split(ln)
            for piece in split_section_label(part)
        ]
        nonblank = [i for i, t in enumerate(texts) if t]
        if not nonblank:
            prev_page = None
            continue
        first = nonblank[0]
        joinable = (
            bool(out)
            and prev_page == page.page - 1
            and not prev_has_simpler
            and bool(out[-1].text)
            and not out[-1].text.endswith((".", ":", ";"))
            and not starts_marker(texts[first])
            and not is_sub_item(texts[first])
            and not texts[first].startswith(("- ", SIMPLER_VERSION_TAG))
        )
        start_index = 0
        if joinable:
            out[-1].text = f"{out[-1].text} {texts[first]}"
            out[-1].page_end = page.page
            start_index = first + 1
        for text in texts[start_index:]:
            out.append(_Line(text=text, page_start=page.page, page_end=page.page))
        prev_has_simpler = any(t.startswith(SIMPLER_VERSION_TAG) for t in texts)
        prev_page = page.page
    return out


class _Segmenter:
    """Walks the logical lines and produces clause drafts; keeps a stack of open lettered sections."""

    def __init__(self, rules: SegmentRules) -> None:
        self.matcher = _MarkerMatcher(rules)
        self.stack: list[_Frame] = []
        self.drafts: list[_Draft] = []
        self.cur: _Draft | None = None
        self.saved: _Draft | None = None
        self.simpler: _Draft | None = None
        self.snapshots: dict[int, tuple[_Frame, ...]] = {}
        self._numbering: dict[str, tuple[int, tuple[int, ...]]] = {}

    def run(self, lines: Sequence[_Line]) -> list[_Draft]:
        for line in lines:
            self._feed(line)
        self._close_simpler()
        self._flush_current()
        return self.drafts

    def snapshot_for(self, page: int) -> tuple[_Frame, ...]:
        """Open sections at the start of `page` (or the nearest earlier page that has text)."""
        earlier = [p for p in self.snapshots if p <= page]
        return self.snapshots[max(earlier)] if earlier else ()

    def _feed(self, line: _Line) -> None:
        self.snapshots.setdefault(line.page_start, tuple(self.stack))
        if self.simpler is not None and line.page_start != self.simpler.lines[0].page_start:
            self._close_simpler()
        if self.simpler is not None:
            if not line.text:
                self._close_simpler()
            else:
                self.simpler.lines.append(line)
            return
        if not line.text:
            return
        if line.text.startswith(SIMPLER_VERSION_TAG):
            self._open_simpler(line)
            return
        hit = self.matcher.match(line.text)
        if hit is not None:
            self._start(hit, line)
        else:
            self._body(line)

    def _open_simpler(self, line: _Line) -> None:
        self.saved, self.cur = self.cur, None
        self.simpler = _Draft(
            section_no=f"simpler-p{line.page_start}",
            heading="Simpler version",
            rest="",
            ancestors=tuple(self.stack),
            origin="simpler",
            lines=[line],
        )

    def _close_simpler(self) -> None:
        if self.simpler is None:
            return
        self.drafts.append(self.simpler)
        self.simpler = None
        self.cur, self.saved = self.saved, None

    def _flush_current(self) -> None:
        if self.cur is None:
            return
        # A container heading with no body of its own is only context for its children.
        if not (self.cur.origin == "container" and not self.cur.has_body):
            self.drafts.append(self.cur)
        self.cur = None

    def _start(self, hit: _Hit, line: _Line) -> None:
        self._flush_current()
        if hit.kind == "container":
            _pop_for(self.stack, hit.section)
            ancestors = tuple(self.stack)
            heading = _heading_of(hit.rest)
            self.stack.append(_Frame(hit.section, heading))
            self.cur = _Draft(
                hit.section, heading, hit.rest, ancestors, "container", [line], display_heading=_heading_display(hit.rest)
            )
            return
        if hit.kind == "excl":
            self.cur = _Draft(
                hit.section,
                _heading_of(line.text),
                line.text,
                tuple(self.stack),
                "excl",
                [line],
                display_heading=_heading_display(line.text),
            )
            return
        if hit.sequence == "label":
            number = hit.section  # a printed label is its own section number ("B2"), not nested under a parent
        else:
            number = self._item_id(hit.section, hit.sequence) if hit.sequence else self._prefixed(hit.section)
        heading = hit.heading if hit.heading is not None else _heading_of(hit.rest)
        display = hit.heading if hit.heading is not None else _heading_display(hit.rest)
        self.cur = _Draft(number, heading, hit.rest, tuple(self.stack), "leaf", [line], display_heading=display)

    def _prefixed(self, section: str) -> str:
        """Item ID under the innermost open section (no numbering-group logic)."""
        parent = self.stack[-1].section_no if self.stack else ""
        return f"{parent}.{section}" if parent else section

    def _item_id(self, section: str, sequence: str) -> str:
        """ID of a numbered item under the innermost open section.

        A bare number that does not go up (1, 2, ... 1) starts a new numbering group under the same
        parent, so that group gets "g2" in its ID (e.g. "3.g2.1" instead of a second "3.1").
        """
        parent = self.stack[-1].section_no if self.stack else ""
        prefix = f"{parent}." if parent else ""
        if not re.fullmatch(r"\d+(?:\.\d+)*", section):
            return f"{prefix}{section}"
        key = tuple(int(part) for part in section.split("."))
        # Numbering is tracked per namespace, parent and shape ("22" and "4.2" are different sequences).
        state_key = f"{sequence}|{parent}|{len(key)}"
        group, last = self._numbering.get(state_key, (1, ()))
        if last and key <= last:
            group += 1
        self._numbering[state_key] = (group, key)
        return f"{prefix}{'' if group == 1 else f'g{group}.'}{section}"

    def _body(self, line: _Line) -> None:
        if self.cur is None:
            self.cur = _Draft("front", "", "", (), "front", [])
        if self.cur.origin == "container":
            self.cur.has_body = True
        self.cur.lines.append(line)


_COLON_DEFINITION = re.compile(r"^(?P<t>[^:]{2,70}?)\s*:\s*(?:means|shall\s+mean)\b", re.IGNORECASE)
_INLINE_DEFINITION = re.compile(r'^["“]?(?P<t>[A-Z][^:.;()"”]{1,70}?)["”]?\s+(?:means|shall\s+mean)\b')
_INLINE_DEFINITION_IN_SECTION = re.compile(
    r'^["“]?(?P<t>[A-Z][^:.;()"”]{1,70}?)["”]?\s+(?:means|shall\s+mean|is|are|refers\s+to|includes?)\b'
)
_TERM_NUMBERING = re.compile(r"^(?:Def\.\s*)?\d+(?:\.\d+)*\.?\s+")
_MEANS_LEAD = re.compile(r"^(?:means|shall\s+mean)\b")
_ARTICLES = frozenset({"a", "an", "the", "any", "or", "and"})


def _definition_term(lead: str, in_definitions: bool) -> str | None:
    """The term before ':' or 'means' at the start of a clause, or None."""
    m = _COLON_DEFINITION.match(lead)
    if m:
        return m.group("t")
    pattern = _INLINE_DEFINITION_IN_SECTION if in_definitions else _INLINE_DEFINITION
    m = pattern.match(lead)
    if m and len(m.group("t").split()) <= DEFINITION_TERM_MAX_WORDS:
        return m.group("t")
    return None


def _clean_term(term: str) -> str:
    """Strip numbering, and drop a term that repeats itself ("Accident An accident" -> "Accident")."""
    cleaned = _TERM_NUMBERING.sub("", term.strip().lstrip(" .:-–)")).strip(" :,-")
    words = cleaned.split()
    first = words[0].lower() if words else ""
    for k in range(1, len(words)):
        if words[k].lower() == first:
            words = words[:k]
            while len(words) > 1 and words[-1].lower() in _ARTICLES:
                words = words[:-1]
            break
    return " ".join(words)[:80]


def _classify(draft: _Draft, context: str) -> tuple[ClauseType, str | None]:
    """Rule-based clause type (precedence: definition > exclusion > waiting_period > copay > sublimit
    > claims_process > benefit > condition > other) and defined term."""
    if draft.origin == "table_row":
        return "table_row", None
    if draft.origin == "list_item":
        return "list_item", None
    if draft.origin == "cis_row":
        return "cis_row", None
    if draft.forced_other or draft.origin == "simpler":
        return "other", None
    text = "\n".join(ln.text for ln in draft.lines)
    rest = draft.rest.strip(" .:-–)\t")
    next_line = draft.lines[1].text if len(draft.lines) > 1 else ""
    lead = rest or next_line
    in_definitions = bool(re.search(r"definition", context, re.IGNORECASE))
    term = _definition_term(lead, in_definitions)
    if draft.origin == "leaf" and _MEANS_LEAD.match(rest) and draft.heading:
        # Term-led marker: the heading is the term, the text starts with "means".
        return "definition", _clean_term(draft.heading)
    if in_definitions or term is not None:
        if term is None and draft.origin == "leaf" and 0 < len(draft.heading) <= 60:
            if "means" not in draft.heading.lower():
                term = draft.heading
        return "definition", _clean_term(term) if term else None
    if draft.section_no.startswith("Excl") or re.search(r"exclusion", context, re.IGNORECASE):
        return "exclusion", None
    if re.search(r"waiting period", f"{draft.heading} {text[:200]}", re.IGNORECASE):
        return "waiting_period", None
    if re.search(r"co-?\s?pay", text, re.IGNORECASE):
        return "copay", None
    if re.search(r"sub-?limit|limit of", text, re.IGNORECASE) and re.search(
        r"room|\bicu\b|cataract|%", text, re.IGNORECASE
    ):
        return "sublimit", None
    if re.search(r"claim", draft.heading, re.IGNORECASE) and re.search(
        r"procedure|process|intimation|documents", draft.heading, re.IGNORECASE
    ):
        return "claims_process", None
    if re.search(r"benefit|cover|expenses", context, re.IGNORECASE):
        return "benefit", None
    if re.search(r"condition|terms", context, re.IGNORECASE):
        return "condition", None
    return "other", None


def _merge_list_entries(drafts: list[_Draft]) -> list[_Draft]:
    """A one-line numbered entry under 40 characters ("3) Severe sleep apnoea") is a list item of the
    clause above it, not a clause of its own, so it is appended to that clause."""
    out: list[_Draft] = []
    for draft in drafts:
        is_list_entry = (
            draft.origin == "leaf"
            and len(draft.lines) == 1
            and len(draft.lines[0].text) < SHORT_CLAUSE_CHARS
            and draft.section_no.split(".")[-1].isdigit()
            and not re.search(r"means|shall mean|:", draft.lines[0].text, re.IGNORECASE)
        )
        previous = out[-1] if out else None
        if (
            is_list_entry
            and previous is not None
            and previous.origin in ("leaf", "container")
            and previous.ancestors == draft.ancestors
        ):
            previous.lines.extend(draft.lines)
            previous.has_body = True
            continue
        out.append(draft)
    return out


def _split_long_line(line: _Line, count_tokens: Callable[[str], int]) -> list[_Line]:
    """Cut one over-long line (no line breaks in the source) at sentence ends, then at word groups."""
    if count_tokens(line.text) <= MAX_TOKENS:
        return [line]
    out: list[_Line] = []
    for sentence in (p for p in SENTENCE_BREAK_RE.split(line.text) if p):
        if count_tokens(sentence) <= MAX_TOKENS:
            out.append(_Line(sentence, line.page_start, line.page_end))
            continue
        words = sentence.split(" ")
        chunk: list[str] = []
        for word in words:
            if chunk and count_tokens(" ".join(chunk + [word])) > SPLIT_TARGET_TOKENS:
                out.append(_Line(" ".join(chunk), line.page_start, line.page_end))
                chunk = []
            chunk.append(word)
        if chunk:
            out.append(_Line(" ".join(chunk), line.page_start, line.page_end))
    return out


def _split_oversize(
    draft: _Draft, count_tokens: Callable[[str], int]
) -> list[_Draft]:
    """A clause over MAX_TOKENS is cut at line boundaries into parts ("<id>-part2", ...).

    Only used for prose with no marker for a long stretch (e.g. a wording preamble); the parts keep
    their own page range. Table and CIS rows are never split.
    """
    if draft.origin in ("table_row", "cis_row", "list_item"):
        return [draft]
    if count_tokens("\n".join(ln.text for ln in draft.lines)) <= MAX_TOKENS:
        return [draft]
    lines = [piece for ln in draft.lines for piece in _split_long_line(ln, count_tokens)]
    parts: list[list[_Line]] = [[]]
    for line in lines:
        candidate = parts[-1] + [line]
        if parts[-1] and count_tokens("\n".join(ln.text for ln in candidate)) > SPLIT_TARGET_TOKENS:
            parts.append([line])
        else:
            parts[-1].append(line)
    out: list[_Draft] = []
    for idx, lines in enumerate(parts, start=1):
        section = draft.section_no if idx == 1 else f"{draft.section_no}-part{idx}"
        out.append(
            _Draft(
                section_no=section,
                heading=draft.heading,
                rest=draft.rest if idx == 1 else "",
                ancestors=draft.ancestors,
                origin=draft.origin,
                lines=lines,
                has_body=True,
                forced_other=draft.forced_other,
                display_heading=draft.display_heading,
            )
        )
    return out


def _to_clause(draft: _Draft, policy_id: str, doc_type: Literal["wording", "cis"]) -> Clause:
    """Build a Clause (ID not yet unique) from a draft."""
    section_path = draft.path_override or " > ".join(
        [f.section_no for f in draft.ancestors] + [draft.section_no]
    )
    context = " ".join([f.heading for f in draft.ancestors] + [draft.heading])
    clause_type, term = _classify(draft, context)
    return Clause(
        clause_id=f"{policy_id}:{doc_type}:{draft.section_no}",
        policy_id=policy_id,
        doc_type=doc_type,
        section_no=draft.section_no,
        section_path=section_path,
        heading=(draft.display_heading if draft.display_heading is not None else draft.heading)[:HEADING_MAX_CHARS],
        text="\n".join(ln.text for ln in draft.lines),
        page_start=min(ln.page_start for ln in draft.lines),
        page_end=max(ln.page_end for ln in draft.lines),
        clause_type=clause_type,
        defines_term=term,
    )


def assign_unique_ids(clauses: list[Clause]) -> list[Clause]:
    """Append '#2', '#3', ... to repeated clause IDs (same section number in one document)."""
    seen: Counter[str] = Counter()
    for clause in clauses:
        base = clause.clause_id
        seen[base] += 1
        if seen[base] > 1:
            clause.clause_id = f"{base}#{seen[base]}"
    return clauses


def is_ombudsman_address_page(text: str) -> bool:
    """Insurance Ombudsman office-address annexure (N4): many office names with phone or e-mail lines."""
    offices = len(re.findall(r"Insurance Ombudsman", text, re.IGNORECASE))
    contacts = len(re.findall(r"\bTel\b|\bE-?mail\b|\bPhone\b", text, re.IGNORECASE))
    return offices >= 2 and contacts >= 2


def _table_drafts(
    segmenter: _Segmenter,
    tables_by_page: dict[int, list[WordingTable]],
    other_pages: set[int],
) -> list[_Draft]:
    """Each wording table row becomes a table_row clause.

    The row text carries its context: "Under:" (the heading the table sits under, plus its title row),
    "Columns:" (the header row, when there is one) and "Row:". The section_path ends with that heading.
    Table numbers are counted across the document so IDs stay unique ("A.t7r3"). Ombudsman annexure
    tables are typed `other` (N4); their text was removed from the prose, so the rows are kept here.
    """
    drafts: list[_Draft] = []
    table_no = 0
    for page, tables in sorted(tables_by_page.items()):
        frames = segmenter.snapshot_for(page)
        parent = frames[-1].section_no if frames else f"p{page}"
        for table in tables:
            table_no += 1
            rows = table.rows
            title = ""
            if rows and len([c for c in rows[0] if c]) == 1:
                title = next(c for c in rows[0] if c)
                rows = rows[1:]
            if not rows:
                continue
            header = [c for c in rows[0] if c]
            has_header = len(header) >= 2 and len(rows) > 1
            body = rows[1:] if has_header else rows
            under = " > ".join(x for x in [table.heading, title] if x)
            path = " > ".join([f.section_no for f in frames] + [table.heading[:80]]) if table.heading else None
            if is_list_grid(rows):
                drafts.extend(_list_item_drafts(rows, parent, table_no, frames, path, page, page in other_pages))
                continue
            for r_idx, cells in enumerate(body, start=1):
                values = [c for c in cells if c]
                if not values:
                    continue
                lines = [f"Under: {under}"] if under else []
                if has_header:
                    lines.append(f"Columns: {' | '.join(header)}")
                if all(is_numeric_cell(v) for v in values):
                    # A row of numbers only: name its row label (first cell, or blank) and the table it belongs to.
                    lines.append(f"Row label: {cells[0] or '(blank)'} | Values: {' | '.join(values)}")
                    heading = " > ".join(x for x in [table.heading, cells[0] or "(blank)"] if x)
                else:
                    lines.append(f"Row: {' | '.join(values)}")
                    heading = values[0]
                drafts.append(
                    _Draft(
                        section_no=f"{parent}.t{table_no}r{r_idx}",
                        heading=heading[:HEADING_MAX_CHARS],
                        rest="",
                        ancestors=frames,
                        origin="table_row",
                        lines=[_Line("\n".join(lines), page, page)],
                        path_override=path,
                        forced_other=page in other_pages,
                    )
                )
    return drafts


def _list_item_drafts(
    rows: list[list[str]],
    parent: str,
    table_no: int,
    frames: Sequence[_Frame],
    path: str | None,
    page: int,
    forced_other: bool,
) -> list[_Draft]:
    """R4: a list printed as a grid gives one list_item clause per non-empty cell, numbered across the table.
    Its text is completed later by _attach_list_governing."""
    drafts: list[_Draft] = []
    n = 0
    for cells in rows:
        for cell in cells:
            if not cell:
                continue
            n += 1
            drafts.append(
                _Draft(
                    section_no=f"{parent}.t{table_no}i{n}",
                    heading=cell[:HEADING_MAX_CHARS],
                    rest="",
                    ancestors=tuple(frames),
                    origin="list_item",
                    lines=[_Line(cell, page, page)],
                    path_override=path,
                    forced_other=forced_other,
                )
            )
    return drafts


def _attach_list_governing(drafts: list[_Draft]) -> list[_Draft]:
    """R4: a list item reads "<governing heading>: <cell>". The governing heading is the nearest preceding prose
    clause in document order (never a grid cell); with none, the table's own heading."""
    governing: _Draft | None = None
    for draft in drafts:
        if draft.origin == "list_item":
            cell = draft.lines[0].text
            if governing is not None:
                head = governing.display_heading if governing.display_heading is not None else governing.heading
            else:
                head = (draft.path_override or "").split(" > ")[-1]
            text = f"{head.strip()}: {cell}" if head.strip() else cell
            draft.lines = [_Line(text, draft.lines[0].page_start, draft.lines[0].page_end)]
            continue
        if draft.origin not in ("table_row", "cis_row"):
            governing = draft
    return drafts


def _cis_row_drafts(pages: Sequence[PageRecord]) -> list[_Draft]:
    """CIS: one cis_row clause per table row, numbered row1, row2, ... across the document."""
    drafts: list[_Draft] = []
    counter = 0
    for page in pages:
        for cells in page.tables or []:
            values = [c for c in cells if c]
            if not values:
                continue
            counter += 1
            drafts.append(
                _Draft(
                    section_no=f"row{counter}",
                    heading=values[0][:HEADING_MAX_CHARS],
                    rest="",
                    ancestors=(),
                    origin="cis_row",
                    lines=[_Line(" | ".join(values), page.page, page.page)],
                )
            )
    return drafts


def _text_drafts(
    pages: Sequence[PageRecord], rules: SegmentRules, other_pages: set[int]
) -> tuple[list[_Draft], _Segmenter]:
    """Segment text pages into drafts (markers, sub-items, cross-page joins, Simpler version)."""
    matcher = _MarkerMatcher(rules)
    lines = build_lines(pages, lambda t: matcher.match(t) is not None)
    segmenter = _Segmenter(rules)
    drafts = segmenter.run(lines)
    for draft in drafts:
        if draft.lines and draft.lines[0].page_start in other_pages:
            draft.forced_other = True
    return drafts, segmenter


def segment_document(
    policy_id: str,
    doc_type: Literal["wording", "cis"],
    pages: Sequence[PageRecord],
    rules: SegmentRules,
    wording_tables: dict[int, list[list[list[str]]]] | None = None,
    count_tokens: Callable[[str], int] | None = None,
) -> list[Clause]:
    """Segment one document into clauses.

    wording: marker-based clauses for every page, plus table_row clauses from wording_tables.
    cis: one cis_row per table row; pages without tables fall back to text markers.
    """
    skipped = set(rules.skip_pages)
    kept = [p for p in pages if p.page not in skipped]
    other_pages = set(rules.other_pages) | {
        p.page for p in kept if is_ombudsman_address_page(p.text_clean)
    }
    drafts: list[_Draft] = []
    if doc_type == "cis":
        drafts.extend(_cis_row_drafts(kept))
        text_drafts, _ = _text_drafts([p for p in kept if not p.tables], rules, other_pages)
        drafts.extend(text_drafts)
    else:
        text_drafts, segmenter = _text_drafts(kept, rules, other_pages)
        drafts.extend(text_drafts)
        if wording_tables:
            tables = {page: t for page, t in wording_tables.items() if page not in skipped}
            drafts.extend(_table_drafts(segmenter, tables, other_pages))
    drafts.sort(key=lambda d: min((ln.page_start for ln in d.lines), default=0))
    drafts = _merge_list_entries(drafts)
    if count_tokens is not None:
        drafts = [part for d in drafts for part in _split_oversize(d, count_tokens)]
    drafts = _attach_list_governing(drafts)
    clauses = [_to_clause(d, policy_id, doc_type) for d in drafts]
    return assign_unique_ids(clauses)


def bge_token_counter() -> tuple[Callable[[str], int], str]:
    """Token counts with the BAAI/bge-base-en-v1.5 tokenizer; falls back to words * 1.3 if unavailable."""
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
    except Exception as exc:  # offline or missing cache: documented fallback
        return (lambda text: int(len(text.split()) * 1.3)), f"words*1.3 fallback ({type(exc).__name__})"

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=True))

    return count, "BAAI/bge-base-en-v1.5 tokenizer"
