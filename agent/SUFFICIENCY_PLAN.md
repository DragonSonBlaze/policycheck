# Plan: Sufficiency-Guided Typed Repair (the #1 idea from agent/EVAL_NOVELTY.md)

## Idea
Joren et al. (*Sufficient Context*, ICLR 2025, arXiv 2411.06037) show that an LLM rater can judge whether the retrieved context is **sufficient** to answer, and that using this signal for abstention cuts hallucinated answers. CRAG (arXiv 2401.15884) and Self-RAG (arXiv 2310.11511) critique retrieval and fetch more when it's weak, using **untyped** web search or re-retrieval.

**What's new here:** the sufficiency check returns a **typed diagnosis**: *which kind* of clause is missing (primary rule, definition, exception/override, table/limit, list item). Each missing type maps onto **one edge type of the clause dependency graph**, so the repair is a targeted graph hop or a targeted search, not a blind re-retrieval. If the context is still insufficient after one repair round, the system abstains and names exactly what's missing.

```
retrieve (setup d) ─► SUFFICIENCY CHECK ──sufficient──────────────► verdict
                              │ insufficient + missing[{type, query}]
                              ▼
                     TYPED REPAIR (1 round, budgeted)
                       definition  → term_index / USES_DEFINITION
                       exception   → in-edges OVERRIDES/EXCEPTION_OF (+ targeted hybrid search)
                       table/limit → LIMITED_BY_TABLE / PART_OF (+ targeted search)
                       list_item   → PART_OF in-edges of the rule
                       primary     → hybrid+rerank on the generated query
                              ▼
                     RE-CHECK ──sufficient──► verdict
                              └─insufficient──► abstain("missing: <type>: <what>")
```

## Phases (each is one Haiku agent run, reviewed before the next)

### S1: Sufficiency check (signal only)
- `answer/sufficiency.py`:
  - **Deterministic pre-checks:** every facet has ≥ 1 primary clause with reranker score ≥ `suff.min_rerank`; every exclusion in context whose graph has OVERRIDES/EXCEPTION_OF in-edges has those sources in context; every list_item in context has its PART_OF rule in context.
  - **LLM rater** (new role `sufficiency`, default `claude-haiku-5-5`, configurable): input = facts + facets + the context clauses (ids + text). Structured output `SufficiencyOutput {sufficient: bool, missing: [{type: primary|definition|exception|table|list_item|fact, what: str (≤ 25 words), search_query: str}], reason: str}`. `fact` = a missing *user* fact (e.g. "was the PED declared?"), which can't be repaired by retrieval and goes to missing_facts.
  - Prompt file `llm/prompts/sufficiency.md`, versioned via prompt_files.
- Gate 4 in `abstain.py`: config `suff.mode: off | signal | gate`. In `signal` mode, record only. In `gate` mode, abstain when insufficient, before the verdict call.
- The trace records pre-check results, the rater output and its latency/tokens.

### S2: Typed repair loop
- `retrieve/repair.py`: `repair(missing, context, graph, policy_id, budget) -> added clauses with via="REPAIR:<type>"`, one round only.
  - definition: term_index lookup on the noun phrase in `what`, else USES_DEFINITION neighbours of context clauses matching `what`.
  - exception: in-edges OVERRIDES/EXCEPTION_OF of context clauses, then the hybrid+rerank top 3 for `search_query` restricted to exclusion/benefit/condition clauses.
  - table: LIMITED_BY_TABLE / PART_OF neighbours, then hybrid+rerank top 3 restricted to table_row/list_item.
  - list_item: PART_OF in-edges of context rules, ranked by reranker against `search_query`.
  - primary: the hybrid+rerank top 3 for `search_query`.
  - Budget: config `suff.repair_max_clauses: 4`, `suff.repair_max_tokens: 1500`. Never removes context.
- Re-check sufficiency once on the repaired context. New **setup `s`** = d + sufficiency + repair (with `suff.mode` set to gate).
- Abstain message format: "Insufficient: missing <type>: <what>". Missing *facts* still allow an answer (partly_covered / insufficient, with missing_facts) per the existing verdict rules.

### S3: Evaluation
- Metrics (eval/metrics.py + report):
  - **unsupported-answer rate** and **false-abstention rate**
  - **selective accuracy curve:** accuracy vs coverage while sweeping the gates
  - **repair success rate:** insufficient → sufficient after repair
  - **repair precision:** the share of repaired clauses that are in gold_clause_ids ∪ gold_dependency_ids
  - context recall before and after repair; added tokens; latency; cost
  - **rater agreement** with human labels: reuse `eval judge-sample` / `agreement` for the sufficiency field
- Ablation rows: d · d + suff gate (no repair) · s (gate + repair) · s with deterministic pre-checks only · s with the LLM rater only · plus the token-matched baseline sized to s's tokens.
- **Gap link:** report what share of Phase-0 "recoverable" misses the repair actually recovered.
- `eval table` gets the new columns.

## Success bar (to be checked once ≥ 40 labelled dev cases exist)
`s` beats d (gate 1 only) on unsupported-answer rate, with a paired bootstrap CI that excludes 0, at a false-abstention rate no worse than +5 points, and beats the token-matched baseline at equal tokens.

## Constraints
No API key on the build machine: every LLM path is mocked, with one `live` test each. Prompt 0 hard rules apply. No production tooling. Enrichment and generated text never replace the original clause text the verdict reads.
