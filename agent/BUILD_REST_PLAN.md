# Build Plan: the Remaining Parts (P1–P4)

What's left after V1 + the edge graph + the sparse index (as of 2026-12-03). Each phase is one Haiku agent run, reviewed before the next. **Prompt 0 (Master) in `agent/V1_PLAN.md` applies throughout.** There is no API key on the build machine: every LLM path is mocked in tests and gets one `live`-marked test.

| Phase | Builds | Setups / metrics unlocked |
|---|---|---|
| **P1: Reranker** | cross-encoder `BAAI/bge-reranker-base`, reranker score cache, setup **c** (b + rerank pool 30 → 5 per facet), expansion `rel` from the reranker, `expansion.base_setup: c`, recall@30 ceiling, a final-k sweep command, per-stage latency columns | c; d on c; k-sweep |
| **P2: Answer trust** | verbatim quote verification (fuzzy), Python cost math (room-rent cap + proportionate deduction, co-pay, sub-limit, waiting-period check), a structured reasoning field (chain-of-thought, toggleable for ablation), abstention gates (reranker τ, insufficient_information, citation failure), confidence High/Medium/Low, prompt versioning (prompt hash in every trace) | unsupported-answer rate, abstention, payable match, calibration |
| **P3: Evaluation** | Phase-0 gap metrics (missed / recoverable / noise), token-matched baseline, LC baseline (whole policy + prompt caching), agentic `get_clause` baseline (manual tool loop), LLM judge (faithfulness + sufficient context, different model from the generator), human-agreement tooling (kappa), bootstrap 95% CIs, k-sweep and calibration tables, repeated runs (n = 3) | full comparison table |
| **P4: Product** | FastAPI (`/policies`, `/ask` with SSE stages: facts → clauses → expansions → verdict), React + Vite UI (policy picker, scenario box, staged progress, verdict card with citations and cost math), comparison across policies (`/compare`), facts-keyed exact answer cache | demo-able app |

**Explicitly not built:**
- **Learned edge weights.** Gated behind the Phase-0 gap measurement, which needs labels first.
- **Document enrichment** (questions per chunk, medical normalisation). Deferred by decision.
- **Shadow mode, A/B tests, monitoring, CI.** These are production tooling, which this project leaves out on purpose.

**Order:** P1 → P2 (both touch the pipeline, so they run one after the other), then P3 and P4 in parallel (P4 lives in `api/` and `web/` only).
