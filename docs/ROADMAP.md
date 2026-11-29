# PolicyCheck: Versions

Four versions, built in order. Each one ends at a **review gate**: the agent stops, the code and numbers are reviewed, Manav decides, and only then does the next version start.

| Version | Theme | Ends with | Comparison rows unlocked |
|---|---|---|---|
| **V1** | Data + dense MVP | Clean clause corpus, a working `ask` CLI, the eval harness, first dev numbers | a0, a |
| **V2** | Hybrid + rerank + graph build | BM25, RRF, reranker, k-sweep, per-stage latency; **clause dependency graph built at index time** ([LINKING.md](LINKING.md)) | b, c |
| **V3** | Trust | **Dependency-closed retrieval (typed graph, exceptions first)**, citation check, cost math, abstention, confidence + calibration, long-context baseline, judge, final test run with CIs | d, LC |
| **V4** | Product | FastAPI + SSE stages, React UI, comparison across policies, enrichment experiment, README results, benchmark release | (enrichment row) |

## Where every discussed idea lands

| Idea from the design sessions | Version |
|---|---|
| Clause-level data model, IDs, page refs | V1 |
| Data cleaning: headers/footers, ligatures, hyphenation, TOC, tables | V1 |
| Contextual chunk header, splitting long clauses | V1 |
| Reference extraction + term index (stored) | V1 |
| LLM facet + fact extraction, same in every setup | V1 |
| a0 raw-query row | V1 |
| Dense bge + exact pgvector scan | V1 |
| Round-robin facet merge, clause dedupe | V1 |
| LLM response disk cache (prompt+model hash) | V1 |
| Rank log of every gold clause at every stage | V1 (dense) → V2 (all stages) |
| recall@5/@10, hit@5, verdict accuracy, citation P/R | V1 |
| Dev/test split; Manav writes gold labels, the agent never does | V1 |
| BM25 per policy, custom tokenizer, RRF k=60 | V2 |
| Cross-encoder reranker, recall@30 ceiling | V2 |
| Final-k sweep (3/5/10/20) chart: recall vs precision | V2 |
| Per-stage latency + cost columns | V2 |
| Clause dependency graph: OVERRIDES / EXCEPTION_OF / SUBJECT_TO / USES_DEFINITION / HAS_NOTE / LIMITED_BY_TABLE / REFERS_TO / SUMMARISED_BY edges (`ingest link`, edge QA) | V2 |
| Dependency-closed expansion (in-edges for overrides, hub damping, budget 8, exceptions always included) | V3 |
| Case fields gold_dependency_ids + decided_by_exception; closure recall, exception recall, failure taxonomy | before labelling → V3 |
| Citation verification (id + fuzzy quote) | V3 |
| Python cost math incl. proportionate deduction | V3 |
| Abstention gates 1 & 2, τ tuned on dev | V3 |
| Confidence levels + calibration table | V3 |
| Long-context baseline (LC row) | V3 |
| LLM judge for faithfulness + 30-item human agreement (kappa) | V3 |
| Bootstrap CIs, 3 repeated final runs | V3 |
| Facts-keyed exact answer cache (no semantic cache) | V4 |
| SSE staged streaming: facts → clauses → explanation → verdict | V4 |
| Comparison across policies (run per policy, compare structured results) | V4 |
| Multi-representation enrichment experiment | V4 |
| Wording outranks CIS rule | V1 (data) → V3 (labels/metrics) |

## Gate checklist (applies to every version)
- All tests pass: `uv run pytest`.
- `RUNLOG.md` updated with what was built, what was skipped and why, and the open questions.
- No gold labels written by the agent; no PDFs committed; no infra added.
- Numbers reported only from a real run, with its `run_id`.
