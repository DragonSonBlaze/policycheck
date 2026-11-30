# Edge Plan: Clause Dependency Graph (3 phases)

The design is in `docs/LINKING.md`; read it first. This file breaks it into 3 phases, each with an agent prompt. **Prompt 0 (Master) from `agent/V1_PLAN.md` applies to every phase.** Each phase ends with a review gate.

| Phase | Builds | Done when |
|---|---|---|
| **E1: Graph build (deterministic)** | case schema fields; `ingest link` with rule + structure + term passes; `clause_edge` table; edge QA report | Edges exist for all 6 policies, QA report written, tests pass |
| **E2: LLM exception pass + edge quality** | Haiku pass for exception cues without a resolved reference (mocked in tests; live run by Manav); edge QA sampling CLI; precision bookkeeping | Pass works with a mock, cache-backed; `policycheck edges` CLI works |
| **E3: Dependency-closed retrieval + metrics** | setup `d` expansion (out-edges, in-edges for overrides, hub damping, budget), prompt tagging, verdict rule, closure/exception recall, failure taxonomy, ablation flags | `policycheck ask --setup d` and `eval --setup d` work (mocked LLM); metrics unit-tested |

---

## E1 prompt: graph build

```
STEP E1: Clause dependency graph, deterministic build. Read docs/LINKING.md fully, plus Prompt 0 in agent/V1_PLAN.md (hard rules apply).
Read existing code first: src/policycheck/ingest/refs.py (resolution + lookup keys; REUSE its resolver, don't duplicate), segment.py, markers.py, index/schema.sql, index/load.py, eval/cases.py, cli.py, and a few lines of data/processed/clauses.jsonl (refs_raw, refs_out, section_path, defines_term).

PART 1: case schema (do first, small):
- eval/cases.py: add optional fields gold_dependency_ids: list[str] = [], decided_by_exception: bool = False, failure_hint: str = "". The validator checks gold_dependency_ids exist in the clause table (like gold_clause_ids) and are not also in gold_clause_ids. Update tests. Draft cases keep these empty.

PART 2: src/policycheck/ingest/link.py + CLI `policycheck ingest link` (runs after `ingest refs`):
Edge model (pydantic): src, dst, type, evidence (<=300 chars, the sentence), method ('rule'|'structure'|'term'), confidence (1.0).
Types: OVERRIDES, EXCEPTION_OF, SUBJECT_TO, USES_DEFINITION, HAS_NOTE, LIMITED_BY_TABLE, REFERS_TO, SUMMARISED_BY.
Rules:
- Same policy only; CIS -> wording allowed (only SUMMARISED_BY); never self-edges; dedupe (src,dst,type), keeping the highest-priority evidence.
A) Rule pass: split each non-table clause into sentences. For each sentence with a RESOLVED reference (from refs_raw targets / refs.py resolver), choose the type by cue in that sentence:
   OVERRIDES: r"\b(shall|will|does|do) not apply\b|\bnotwithstanding\b|\bin lieu of\b|\bshall be waived\b"
   EXCEPTION_OF: r"\bexcept(?:ing)?\b|\bunless\b|\bother than\b|\bsave as\b"
   SUBJECT_TO: r"\bsubject to\b|\bprovided that\b|\bprovided always\b"
   none of the above -> REFERS_TO
   Direction: src = the clause containing the sentence, dst = the referenced clause. (Example: HDFC B.2.3 "Exclusion (k) of Section C.2 ... shall not apply to this Cover" -> B.2.3 OVERRIDES the C.2 clause.) If a sentence has a cue but the ref resolves to a container (several children), emit edges to each child, max 5.
   Also: a sentence with a cue and NO resolved ref -> write it to data/processed/unresolved_cues.jsonl {clause_id, sentence, cue_type} (E2 input). Count these.
   Inline exceptions: if a clause has a cue sentence and no ref, set has_inline_exception=True on the clause (add the field to clauses.jsonl output / Clause model, default False).
B) Structure pass:
   HAS_NOTE: for clause X with section_path parent P: (i) if P exists as a clause with its own body text (>= 80 chars) -> X HAS_NOTE P; (ii) siblings of X (same parent) whose heading or first word matches r"^(Note|Notes|Special Conditions?|Conditions?|Proportionate)" -> X HAS_NOTE sibling. Skip table_row/cis_row sources. Cap 3 per source.
   LIMITED_BY_TABLE: sentences matching r"\bas (?:specified|mentioned|stated|given) in the (?:Policy )?(?:Schedule|Annexure|Table)\b|\bas per (?:the )?(?:table|annexure)\b|\btable below\b" -> link to table_row clauses whose section_path/Under heading names that annexure/table (if the sentence names "Annexure X", match it; "table below" -> table_row clauses on the same or next page under the same parent). Cap 10 per source; record how many sentences found no table.
   SUMMARISED_BY: for each CIS clause with resolved wording refs -> cis_clause SUMMARISED_BY wording_clause.
C) Term pass: USES_DEFINITION from refs_raw entries of type term (R4) / term_index. Store each dst's in-degree (count of USES_DEFINITION + REFERS_TO edges into it) in a separate data/processed/clause_indegree.json.
Outputs: data/processed/edges.jsonl; update clauses.jsonl only for has_inline_exception (keep everything else identical; verify the clause count is unchanged).

PART 3: index:
- schema.sql: table clause_edge(src text references clause, dst text references clause, type text check (...8 types), evidence text, method text, confidence real, primary key (src,dst,type)); indexes on src and on dst (needed for in-edge lookups). Add clause.has_inline_exception boolean default false.
- load.py loads edges.jsonl; the rebuild stays idempotent.
- index/graph.py: load_graph(policy_id) -> adjacency {src: [Edge]}, reverse {dst: [Edge]}, indegree; functions out_edges(clause_id, types=None), in_edges(clause_id, types=None).

PART 4: edge QA report: data/processed/edge_report.md:
- counts per type per policy; the number of unresolved cue sentences per policy; has_inline_exception count
- the top 10 in-degree clauses per policy (should be generic definitions; this validates hub damping)
- 15 random edges per type (fixed seed): src heading -> dst heading, evidence
- explicitly, ALL OVERRIDES edges for hdfc-optima-secure (must include B.2.3 -> the C.2 exclusion (k) clause; if not, investigate and report)

Acceptance:
- every edge's src/dst exists and is in the same policy (or CIS->wording for SUMMARISED_BY)
- no self-edges, no duplicate (src,dst,type)
- clauses.jsonl count unchanged
- hdfc B.2.3 OVERRIDES edge present
- edges exist of at least 6 of the 8 types corpus-wide
- index rebuild loads the clause_edge counts equal to edges.jsonl
- tests in tests/test_link.py: cue classification per type on fixture sentences; direction; container fan-out cap; HAS_NOTE parent/sibling; LIMITED_BY_TABLE annexure match; SUMMARISED_BY; no self/dup; graph in_edges/out_edges on a tiny DB fixture (marked db)
All tests pass; no commits; don't edit the reviewer tests; don't touch docs/ or agent/. Append "STEP E1" to RUNLOG.md.
Reply under 300 words: files, the pytest line, the edge count table per type/policy, the unresolved-cue count, the HDFC OVERRIDES list, 3 example edges per type for the top 3 types, deviations.
```

---

## E2 prompt: LLM exception pass + edge quality

```
STEP E2: LLM pass for exception cues without a resolved reference, plus edge-quality tooling. Read docs/LINKING.md (LLM pass, edge QA), Prompt 0, and the E1 code (ingest/link.py, index/graph.py, data/processed/unresolved_cues.jsonl). There is NO API key on this machine: every LLM call goes through llm/client.call_structured and is mocked in tests. Never call the API.

PART 1: src/policycheck/ingest/link_llm.py + CLI `policycheck ingest link-llm [--limit N] [--dry-run]`:
- For each unresolved cue sentence: build candidates (max 12) = clauses in the same policy that are (a) exclusions (clause_type exclusion or section_no Excl*), (b) benefits/conditions in the same top-level section, (c) clauses whose heading shares >=1 noun (>=4 letters, lowercased, minus stopwords) with the sentence. Rank by shared-noun count, then by same-section.
- Pydantic output: ExceptionLink {target_clause_id: str|None, edge_type: Literal["OVERRIDES","EXCEPTION_OF","SUBJECT_TO","NONE"], confidence: float, reason: str (<=40 words)}.
- System prompt saved at llm/prompts/link_exception.md: "You link an exception or condition sentence in an Indian health-insurance policy wording to the single clause it modifies. Choose only from the candidate clauses given. OVERRIDES = the sentence switches the target off for this cover; EXCEPTION_OF = the sentence carves something out of the target; SUBJECT_TO = the sentence's clause only holds under the target's conditions. If the sentence modifies something within its own clause, or no candidate fits, return NONE with target null. Never invent clause ids."
- role "facets" (Haiku) via call_structured; keep only confidence >= 0.7, target in candidates, not self; emit an Edge with method='llm' and confidence. Append to edges.jsonl with --apply; default is to write data/processed/edges_llm_proposed.jsonl only.
- --dry-run prints the number of sentences, candidates per sentence (mean/max), and the estimated tokens + cost (estimate_cost), with no calls.

PART 2: edge QA tooling: CLI `policycheck edges`:
- `policycheck edges stats [--policy P]`: counts per type/method.
- `policycheck edges sample --type T --n 20 [--policy P] [--seed S]`: prints src heading -> dst heading + evidence, and writes data/processed/edge_qa_<type>.csv with an empty column `correct` (y/n) for Manav to fill.
- `policycheck edges precision`: reads the filled edge_qa_*.csv files and prints precision per type (skips blank rows).
- `policycheck edges show <clause_id>`: out-edges and in-edges with evidence.

Tests: link_llm with call_structured mocked (a target outside the candidates is rejected; low confidence is dropped; NONE is dropped; the dry-run makes 0 calls and gives the estimate); candidate builder ranking; the edges sample CSV format; precision computed from a filled toy CSV.
All tests pass; no commits; don't touch docs/ or agent/. Append "STEP E2" to RUNLOG.md.
Reply under 250 words: files, the pytest line, the dry-run output (sentences, candidates, estimated cost), `edges stats` output, deviations, and the exact commands Manav runs live.
```

---

## E3 prompt: dependency-closed retrieval + metrics

```
STEP E3: Setup d: dependency-closed retrieval, prompt tagging, verdict rule, metrics. Read docs/LINKING.md (Retrieval, Evaluation sections), Prompt 0, and the code: retrieve/pipeline.py, merge.py, answer/verdict.py + llm/prompts/verdict.md, index/graph.py, eval/{runner,metrics,report,cases}.py, config.yaml. No API key: LLM calls are mocked in tests.

PART 1: retrieve/expand.py: expand(primary_clause_ids, graph, query_texts, budget) -> list[Expansion{clause_id, via_type, via_src, evidence, score, hop}]:
- Candidates: out-edges of primary clauses (1 hop, all types); 2nd hop only along OVERRIDES/EXCEPTION_OF/USES_DEFINITION; PLUS in-edges of type OVERRIDES/EXCEPTION_OF pointing INTO primary clauses (the source clause is the candidate). Exclude clauses already in primary.
- Score = w_type * damp * (0.5 + 0.5*rel), with w_type = {OVERRIDES 1.0, EXCEPTION_OF 1.0, SUBJECT_TO 0.9, USES_DEFINITION 0.8, HAS_NOTE 0.7, REFERS_TO 0.6, LIMITED_BY_TABLE 0.6, PARENT_CONTEXT 0.4, SUMMARISED_BY 0.2}, damp = 1/log2(2+indegree), and rel = cosine(embed_query(facet query), candidate's best chunk embedding) mapped to [0,1] (the reranker replaces this in V2; make rel a pluggable function).
- Must-include: up to 3 OVERRIDES/EXCEPTION_OF candidates (highest score). Fill the remaining budget (config expansion.max_clauses: 8, expansion.max_tokens: 3000 via the bge tokenizer) by score. Drop REFERS_TO/LIMITED_BY_TABLE with rel < 0.2. A candidate reached by several edges keeps the best.
- Put the weights, budgets and thresholds in config.yaml under `expansion:`. Add toggles there too, for ablations: use_in_edges (default true), types_enabled (list).

PART 2: pipeline: setup "d" = setup "a" retrieval + expand() over the final_k primary clauses. RetrievalResult gets `expansions`. Setups a0/a are unchanged (regression test: identical outputs).
PART 3: verdict: in context.py, expansion clauses are rendered as <clause id="..." via="OVERRIDES hdfc...:C.2.k" evidence="...">text</clause> after the primary ones; clauses with has_inline_exception get attribute inline_exception="true". Add to verdict.md: "Clauses with a via attribute were added because a retrieved clause depends on them. Before concluding not_covered or partly_covered from an exclusion or limit, check every clause tagged OVERRIDES or EXCEPTION_OF that targets it, and any inline_exception text." The post-check accepts expansion clause_ids as valid citations.
PART 4: metrics (eval/metrics.py, pure functions + tests):
- dependency_closure_recall = |gold_dependency_ids ∩ final context| / |gold_dependency_ids| (cases with a non-empty set)
- exception_recall: the same, restricted to decided_by_exception cases
- verdict_accuracy_on_exception_cases
- tokens_added (expansion tokens per case)
- failure_taxonomy for wrong verdicts: missing_primary (a gold clause not in context), missing_definition (a gold dependency of type definition missing), missing_exception (decided_by_exception and a gold dependency missing), missing_table, else misread. Use clause_type to classify the missing dependency.
- report.py: add these to summary.md, plus a "per via-type contribution" table (how often an expansion of each type was cited in findings). The runner accepts --setup d; `eval compare` shows the new metrics.
- CLI: `policycheck ask --setup d` prints expansions (via type, evidence) before the verdict; `--retrieval-only` shows primary + expansions.
Tests: expansion on a hand-built graph (must-include, in-edge override pulled in, hub damping order, budget cut, 2-hop only on allowed types, toggles); context rendering with the via attributes; the post-check accepts expansions; the a/a0 regression; every new metric on toy cases; failure taxonomy classification.
Real non-LLM check: `uv run policycheck ask --policy hdfc-optima-secure --setup d --retrieval-only "<knee scenario>"` must fail cleanly (it needs facets) -> instead add a `--facets-file <json>` option that takes facets from a file, and run with a hand-written facets JSON (3 facets: specific waiting period joint replacement; room rent limit proportionate deduction; pre-existing disease) so expansion runs with NO LLM. Show the output.
All tests pass; no commits; don't touch docs/ or agent/. Append "STEP E3" to RUNLOG.md.
Reply under 300 words: files, the pytest line, the --facets-file output (primary + expansions with via/evidence), deviations, and the exact commands for Manav's live runs.
```
