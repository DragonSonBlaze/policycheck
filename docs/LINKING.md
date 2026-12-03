# Clause Dependency Graph: Design

## The edge, stated plainly
**A policy wording is a dependency graph, not a bag of passages.** Whether a claim is payable depends on a *rule* plus everything that rule depends on:
- the definitions it uses
- the clauses it refers to
- its notes
- above all, the **exceptions and overrides that flip it** ("Exclusion (k) of Section C.2 shall not apply to this Cover", HDFC B.2.3)

Plain RAG retrieves what looks *similar to the question*. Dependent clauses often share no words with the question, so they never surface. Then the model answers from an incomplete rule. The failure is silent and sounds confident.

PolicyCheck builds a **typed clause dependency graph** at index time and retrieves the **dependency-closed context**: the matched clauses plus the dependencies they need, under a budget, exceptions first. It measures that with a metric plain RAG never reports: **dependency-closure recall**, and **exception recall** on cases a missing exception would flip.

Target resume claim, once measured: *"Built a typed clause-dependency graph (definitions, references, exceptions, overrides) over N insurance policies; dependency-closed retrieval cut missing-exception verdict errors from A% to B% and raised verdict accuracy from X% to Y% over hybrid retrieval with reranking."* Only report numbers that a real run produced.

Why this is defensible and not "GraphRAG again":
- GraphRAG/HippoRAG build *entity* graphs with LLM extraction, mainly for broad summarisation. Here the edges are **document-native and typed**: numbering, defined terms and legal cue phrases, extracted mostly deterministically. They are precise, cheap and auditable, and the LLM is used only for ambiguous exception targets.
- It generalises to any contract-like document: insurance, loan agreements, terms of service, compliance policies. That's a fintech/insurtech/legal-tech story.

## Grounding numbers (from the V1 corpus, 2026-11-29)
- 1,295 non-table wording clauses. **317 contain exception/condition cues**: "subject to" 182, "except" 96, "unless" 74, "provided that" 57, "notwithstanding" 11, "shall not apply" 11.
- 239 of those 317 also contain a resolved reference, so a typed edge can be built deterministically for most of them.
- refs_out exists on 1,091 clauses; the term index has 420 terms.
- **Hub trap:** the most-referenced clauses are generic definitions ("Sum Insured" in ICICI with 75 in-links; ABHI B.1.26 with 108). A high in-degree means *background*, not *important*. Expansion priority must be **damped** for ubiquitous targets (see the scoring section).
- Only 14 "Note"-headed clauses were detected. Notes are often inline sub-items, so parent-note linking also uses section structure, not headings alone.

## Graph schema

Table `clause_edge` (Postgres, rebuilt with the index; loaded into an in-memory adjacency map at process start):

| column | meaning |
|---|---|
| src, dst | clause_ids, same policy only (CIS → wording allowed) |
| type | see the edge types below |
| evidence | the sentence or phrase that created the edge (shown in reports) |
| method | `rule` / `llm` / `structure` |
| confidence | 1.0 for rule/structure; the LLM score for llm edges |

### Edge types (src → dst), in expansion priority order

| type | meaning | built from | example |
|---|---|---|---|
| `OVERRIDES` | src switches off or modifies dst | "X shall not apply to this Cover", "notwithstanding X", "in lieu of X" + a resolved ref | HDFC B.2.3 OVERRIDES C.2 exclusion (k) |
| `EXCEPTION_OF` | src is an exception or carve-out to dst | "except as provided in X", "unless … X", "this exclusion does not apply to …" | an exclusion → the benefit that re-covers it |
| `SUBJECT_TO` | src only holds under conditions in dst | "subject to X", "provided that … X" | a benefit SUBJECT_TO a sub-limit table |
| `USES_DEFINITION` | src uses a term defined in dst | the term index (R4), with ubiquitous terms damped | a waiting-period clause → Pre-Existing Disease |
| `REFERS_TO` | a plain explicit reference | R1/R2/R3 refs without a cue | "as per Section 4.2" |
| `HAS_NOTE` | true notes that govern src | a sibling or parent block headed Note/Notes/Special Conditions/Proportionate Deduction, or exactly "Conditions" (never "Condition Precedent") | HDFC B.1.1 → the B.1 note on proportionate deduction |
| `PARENT_CONTEXT` | the parent section's own body text | section_path parent with ≥80 chars of body | "Critical Illness" → "E. Health Events" intro |
| `LIMITED_BY_TABLE` | src's amounts or limits live in a table | "as specified in the Schedule/Annexure/Table", "per the table below" | a benefit → its plan-variant table rows |
| `PART_OF` | a list item belongs to its governing rule (added 2026-12-02) | list grids split into one `list_item` clause per cell | "Joint replacement surgeries" → Excl02 (24-month specified-disease waiting period) |
| `SUMMARISED_BY` | CIS row ↔ wording clause | resolved CIS refs (94%) | CIS row "PED 36 months" → Excl01 |

**Inline exceptions** (the cue and the exception in the same clause: "time limit shall not apply in respect of Day Care Treatment") need no edge. They set `clause.has_inline_exception = true`, which the verdict prompt is told to read closely.

### How edges are built (`policycheck ingest link`, after `ingest refs`)
1. **Rule pass (deterministic):** for each sentence containing a cue *and* a resolved reference, emit the typed edge for that cue → ref. Cue → type map: "shall not apply" / "notwithstanding" / "in lieu of" → OVERRIDES; "except" / "unless" / "does not apply to" → EXCEPTION_OF; "subject to" / "provided that" → SUBJECT_TO. Refs with no cue → REFERS_TO.
2. **Structure pass:** HAS_NOTE from section_path (parent container text, plus siblings whose heading or first word is Note/Notes/Conditions/Proportionate). LIMITED_BY_TABLE from table-reference phrases → the table_row group under the named annexure or table. SUMMARISED_BY from CIS refs.
3. **Term pass:** USES_DEFINITION from the term index, storing each target's in-degree for damping.
4. **LLM pass (only for ambiguous cases):** sentences with an OVERRIDES/EXCEPTION cue but **no resolved reference** ("this exclusion shall not apply to accident cases"). Offline, with Haiku: give it the sentence + its clause + candidate targets (same section, the exclusions list, benefits whose heading shares nouns) and ask for `{target_clause_id | none, type, confidence}`. Keep edges with confidence ≥ 0.7, method=`llm`. Cached; a one-time cost of cents.
5. **Edge QA report:** counts per type and policy; 20 random edges per type printed with evidence for hand-checking. Edge precision per type is a reported number.

## Retrieval: dependency-closed context
Inputs: the primary clauses P (top-k after fusion/rerank, merged across facets) and the graph. Output: P + expansions E, with |E| ≤ budget.

```
candidates = neighbours of P along out-edges (1 hop)
           + 2nd hop ONLY along OVERRIDES / EXCEPTION_OF / USES_DEFINITION chains
also add IN-edges of type OVERRIDES / EXCEPTION_OF pointing INTO P   ← "who switches my rule off?"
for each candidate e:
    w_type  = {OVERRIDES 1.0, EXCEPTION_OF 1.0, SUBJECT_TO 0.9, USES_DEFINITION 0.8,
               HAS_NOTE 0.7, REFERS_TO 0.6, LIMITED_BY_TABLE 0.6, PARENT_CONTEXT 0.4, SUMMARISED_BY 0.2}
    damp    = 1 / log2(2 + in_degree(e))            # generic hubs sink
    rel     = reranker(query_facet, e) in [0,1]    # V2 reranker; 0.5 if no reranker yet
    score   = w_type * damp * (0.5 + 0.5 * rel)
must-include: every OVERRIDES / EXCEPTION_OF neighbour of P (reserved slots, up to 3)
fill the rest of the budget (default 8 clauses or 3,000 tokens) by score
drop LIMITED_BY_TABLE / REFERS_TO candidates with rel < 0.2   (keeps precision)
```

**Refinements after the first demo (2026-11-30).** The first run filled 6 of 8 slots with generic definitions reached through definition-of-a-definition chains. Fixes:
- **Hop 2 only along OVERRIDES/EXCEPTION_OF.** Never expand from a definition through USES_DEFINITION.
- **Per-type caps** inside the budget: USES_DEFINITION 3, PARENT_CONTEXT 1, HAS_NOTE 2, LIMITED_BY_TABLE 3, REFERS_TO 3, SUMMARISED_BY off; exception types uncapped.
- **`rel` is min-max normalised** over the candidate set, because raw bge cosines cluster at 0.65–0.8. The rel < 0.2 drop also applies to definitions.
- **Shared-dependency bonus:** a definition used by two or more primary clauses gets ×1.3.
- **Unused budget stays empty.** Filling it isn't a goal; precision is.

The key detail is the **in-edge lookup**: the clause that cancels an exclusion usually points *at* the exclusion, not the other way round. So retrieving the exclusion must also pull in the clauses that override it.

Prompt tagging: `<clause id="hdfc…:B.2.3" via="OVERRIDES hdfc…:C.2" evidence="Exclusion (k) … shall not apply">`. A verdict-prompt rule is added: *"Before concluding not_covered from an exclusion or limit, check every clause tagged OVERRIDES or EXCEPTION_OF that targets it."*

## Evaluation (extends the existing harness)
New optional case fields (**add these before labelling starts**):
- `gold_dependency_ids`: the clauses needed to decide besides the primary ones (definitions, exceptions, notes)
- `decided_by_exception: bool`: true if an override/exception flips the naive answer
- `failure_hint`: free text

New metrics:
- **dependency-closure recall** = |gold_dependency_ids ∩ final context| / |gold_dependency_ids|
- **exception recall**: the same, over `decided_by_exception` cases
- verdict accuracy on the `decided_by_exception` subset
- tokens added per case; citation precision (to watch for dilution)
- a **failure taxonomy** for wrong verdicts: missing_primary / missing_definition / missing_exception / missing_table / misread (auto-classified from the rank log + context, spot-checked)

Ablation rows: c (no graph) · c + REFERS_TO · c + definitions · c + full typed graph · c + full graph without in-edges · LC (whole policy in the prompt). Aim for at least **15 `decided_by_exception` cases** in the 120, or the exception numbers won't mean anything.

## Build order
1. **Now (before labelling):** add the 3 case fields to the schema and validator; label with them.
2. **Index side:** `ingest link` (rule + structure + term passes), the clause_edge table, the edge QA report. Hand-check 20 edges per type.
3. **LLM pass** for unresolved exception cues; measure how many edges it adds and their precision.
4. **Retrieval side:** the dependency-closed expansion as setup **d** (needs the V2 reranker for `rel`; uses 0.5 until then), plus prompt tagging and the verdict rule.
5. **Metrics:** closure recall, exception recall, failure taxonomy, ablation table.
