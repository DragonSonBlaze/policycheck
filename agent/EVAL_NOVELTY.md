# Independent novelty review: PolicyCheck (2026-12-03)

Reviewer scope: read-only. No code, tests, data or docs were changed. No LLM paths were run. Commands run: `uv run pytest -q -p no:warnings` and the two no-LLM demos (knee and protect facets). Postgres on :5434 was up.

**Correction to the 2026-12-02 review (`EVAL_RETRIEVAL_INDEXING.md`).** That review is out of date on several points. Its claim that there is "no reranker" and "no setup c" is wrong for the current HEAD (`2bfad2f`): `retrieve/rerank.py` implements a BGE cross-encoder with an on-disk score cache, `config.yaml` has `rerank: {model: BAAI/bge-reranker-base, pool_k: 30}`, and the knee demo prints `Rerank cache: 276 hit(s)`. PART_OF list-item edges now exist and work on the knee demo (C.t7i14 "Joint replacement surgeries" enters via PART_OF from Excl02 at score 0.900). The test count is now 552 passed, 4 deselected, not 368. The 67% edge precision (94/140) was measured before the fan-out fix, and I did not re-measure it. Every number below is from the current code unless marked otherwise.

---

## 1. Novelty verdict

- **Overall novelty score: 4/10.** The retrieval stack (bge dense, BM25, RRF, cross-encoder rerank, LLM facets, round-robin merge) is standard and says so in the README. The novel part is the document-native typed clause graph with an in-edge lookup for overriding exclusions, applied to Indian health-policy wordings. That is a real niche, but it is an engineering idea, not a published method.
- **Versus standard RAG:** the difference is the graph expansion (setup d), deterministic cost math, quote verification, and abstention gates. Each is a sensible, auditable addition, and none is a research contribution yet.
- **Versus published work:** graph-augmented RAG (GraphRAG, HippoRAG, G-Retriever) builds entity graphs with LLM extraction. Legal retrieval (LegalBench-RAG, ACORD) benchmarks span retrieval but does not model override edges. I found no published method that builds typed override/exception edges from legal cue phrases and expands retrieval along them for insurance claims. I also found no English clause-level policy-wording claim benchmark (the closest is InsQABench, a Chinese clause-QA set).
- **Measurement status is the real weakness.** `data/cases/cases.jsonl` has 3 cases. No recall, verdict or exception number exists. Novelty without a measured win is a hypothesis.
- **Would survive a review as:** "a careful, auditable applied system with a plausible graph idea and no evidence yet." It would not survive as "a new method."

## 2. Component novelty table

Novelty scale: 1 = standard, 5 = new. "Unverified" means I did not check the source in this session.

| Component | Novelty (1–5) | Closest prior work | What is genuinely different (if anything) |
|---|---|---|---|
| Clause segmentation, tables, per-cell list items | 2 | LegalBench-RAG (Pipitone & Alami, 2024), arXiv 2408.10343, https://arxiv.org/abs/2408.10343 (span-level legal retrieval). CUAD: unverified. | Insurer-specific segmentation rules and table-row clauses. The table-row serialisation is the weakest part (see section 3). |
| Hybrid BM25 + dense + RRF | 1 | Anthropic Contextual Retrieval blog (2024), contextual embeddings + contextual BM25, https://www.anthropic.com/engineering/contextual-retrieval. RRF (Cormack et al., SIGIR 2009): unverified. | Per-policy BM25 with a code-keeping tokenizer. Otherwise standard. |
| Cross-encoder rerank | 1 | BGE reranker (model card; no paper cited). Contextual Retrieval reports gains from reranking. | None. It is an off-the-shelf model with a cache. |
| LLM facet decomposition | 2 | Self-Ask (Press et al. 2022) and IRCoT (Trivedi et al. 2022): both unverified in this session. | Facets are fixed to a small schema, and the output feeds a clause-level merge. Facet recall is not measured. |
| Typed clause dependency graph with in-edge override lookup | 3 | GraphRAG (Edge et al., 2024), arXiv 2404.16130, https://arxiv.org/abs/2404.16130. HippoRAG (Gutiérrez et al., NeurIPS 2024), arXiv 2405.14831, https://arxiv.org/abs/2405.14831. G-Retriever (He et al., NeurIPS 2024), arXiv 2402.07630, https://arxiv.org/abs/2402.07630. | This is the real novelty. Edges come from numbering, defined terms and legal cue phrases, not from LLM entity extraction. The in-edge lookup ("which clause switches my exclusion off") is the key design decision. Precision was 67% before the fan-out fix, so it is unproven. |
| PART_OF list items | 2 | None found. Engineering fix for grid tables. | Small and useful. The knee demo shows it working once. |
| Dependency-closed expansion with type caps and hub damping | 3 | HippoRAG (personalised PageRank over a KG) is the nearest analogue for graph expansion. | Typed weights, per-type caps, reserved override slots and hub damping (1/log2(2+in-degree)). The weights are hand-set and unlearned. |
| Deterministic cost math | 2 | Logic-LM (Pan et al., Findings of EMNLP 2023), arXiv 2305.12295, https://arxiv.org/abs/2305.12295: the LLM translates, a solver computes. | Domain formulas (room-rent caps, proportionate deduction) are the value here, not the pattern. |
| Abstention + confidence | 2 | Sufficient context (Joren et al., ICLR 2025), arXiv 2411.06037, https://arxiv.org/abs/2411.06037. Conformal factuality (Mohri & Hashimoto, ICML 2024), arXiv 2402.10978, https://arxiv.org/abs/2402.10978. TRAQ (2023), arXiv 2307.04642, https://arxiv.org/abs/2307.04642. | Gate 1 uses a reranker threshold τ=0.30 that is an untuned starting value (config comment). Gates 2 and 3 are standard. Confidence calibration is not measured. |
| Eval suite: gap metrics, token-matched, long-context, agentic baselines | 3 (baselines 2, gap metrics 3) | Long-context vs RAG (Li et al., 2024), arXiv 2407.16833, https://arxiv.org/abs/2407.16833. ARES (Saad-Falcon et al., NAACL 2024), arXiv 2311.09476, https://arxiv.org/abs/2311.09476. RAGChecker (Ru et al., NeurIPS 2024 D&B), arXiv 2408.08067, https://arxiv.org/abs/2408.08067. | Dependency-closure recall and exception recall as named metrics, with a token-matched baseline, are a reasonable design. The benchmark itself is the contribution to come, and there is no data yet. |

## 3. What an interviewer would say is "just standard RAG"

1. **"It's hybrid retrieval plus a reranker."** Concede it. The answer is the graph, and the graph needs an ablation (c vs d on the same cases) to justify itself. Right now there is no ablation.
2. **"That's GraphRAG."** No. GraphRAG extracts entities with an LLM and summarises communities for global questions. PolicyCheck's edges are document-native and typed, built mostly from cue phrases, and aimed at local claim questions. Show one edge that GraphRAG would not produce.
3. **"Where are your numbers?"** Three labelled cases. Say this first. An interviewer will check the README status line within a minute.
4. **"Facets are query rewriting."** Yes. The honest answer is that the facet step is the largest unmeasured variance. Show facet recall before tuning anything downstream.
5. **"Cost math is just code."** Yes, and it should be. The point is that the model never does arithmetic. Show a case where a model-computed answer would be wrong.
6. **"Abstention is a threshold."** Yes. τ is untuned. Say so, and show that it has not been fit.
7. **Live-demo weaknesses an interviewer will spot.** In the protect demo, 8 of the top 10 are numeric-only table rows (`D.t17r1`, `r18`, `r11`, and so on). In the knee demo, B.1.1.1 is headed "Other Expenses" although its text is the proportionate-deduction clause. Both are table and heading defects, not retrieval-model defects. Fix them before showing the demo.

## 4. Research-backed feature ideas

Each idea extends published work and is scoped to 6 policies, about 3k clauses and no users. Each is buildable by one engineer in about 2 weeks and measurable on the planned ~120-case benchmark, with the caveat that the 120 cases do not exist yet.

**I1. Sufficiency-guided abstention for dependency-closed context.** Builds on Joren et al. (sufficient context, ICLR 2025) https://arxiv.org/abs/2411.06037 and the selective-generation idea in that paper. Novelty: apply a sufficiency autorater to the closed context, asking "is an exception or definition missing?", and return the missing type as a hint. Plugs into `answer/abstain.py` (gate 1 and 3) and `retrieve/expand.py` (what to fetch next). Metric: unsupported-answer rate at a fixed false-abstention rate, vs gate 1 alone. Effort M. Risk: the autorater reads the same model family as the verdict, so errors correlate. Use a different model.

**I2. Corrective exception retrieval.** Builds on CRAG (Yan et al., 2024) https://arxiv.org/abs/2401.15884 and Self-RAG (Asai et al., ICLR 2024) https://arxiv.org/abs/2310.11511. Novelty: a critique step that checks each primary facet for a missing override or exception, and triggers a second, targeted retrieval. The "incorrect" action is a graph-directed search, not web search. Plugs into `retrieve/pipeline.py` after `expand`, and `retrieve/facets.py` for the critique prompt. Metric: exception recall and dependency-closure recall (both already defined in `eval/metrics.py`) vs setup d. Effort M. Risk: the critique adds an LLM call per facet and may over-trigger.

**I3. Conformal abstention on retrieval scores.** Builds on Mohri & Hashimoto (conformal factuality, ICML 2024) https://arxiv.org/abs/2402.10978 and conformal filtering for RAG (arXiv 2511.17908, https://arxiv.org/html/2511.17908v2, title unverified). Novelty: calibrate the gate-1 threshold on dev so that the gold primary clause is in the context at a target coverage. Plugs into `answer/abstain.py` and `config.yaml` (τ). Metric: empirical coverage on test and average context size. Effort S. Risk: with about 40 dev cases, the coverage guarantee is loose. Report the interval, not a point.

**I4. Table-row contextualisation.** Builds on Contextual Retrieval (Anthropic, 2024) https://www.anthropic.com/engineering/contextual-retrieval and Dense X Retrieval (Chen et al., EMNLP 2024) https://arxiv.org/abs/2312.06648. Novelty: each table row is rewritten as a self-contained proposition (table title + column header + value), which is the defect the 2026-12-02 review found in `segment.py:700-708`. Plugs into `ingest/segment.py`, then rebuild chunks and the sparse index. Metric: recall@10 on table-based gold clauses, and the tata maternity and protect probes. Effort S. Risk: low. This is a bug fix with a research basis, so it is the cheapest win.

**I5. Counterfactual edge-weight learning.** Builds on the counterfactual idea in sufficient-context work and on ARES's use of prediction-powered inference (https://arxiv.org/abs/2311.09476). Novelty: for each edge type, remove the edge from the context and measure whether the verdict flips, then fit `w_type` by logistic regression. Plugs into `retrieve/expand.py` (the hand-set `w_type` table). Metric: dependency-closure recall at equal tokens vs the hand-set weights. Effort L. Risk: high. It needs at least 15 `decided_by_exception` cases, and the case count is 3 now. Do not attempt until the labels exist.

**I6. Edge-precision verifier with PPI correction.** Builds on ARES (https://arxiv.org/abs/2311.09476). Novelty: an LLM judge scores each typed edge from its evidence sentence, and a small hand-labelled set corrects the judge's precision estimate. Plugs into `ingest/link.py` as a QA step (`policycheck edges precision`). Metric: per-type precision with a confidence interval, against the 2026-12-02 hand sample (94/140). Effort S. Risk: the judge is an LLM, so it needs its own calibration.

**I7. Claim-level citation verification.** Builds on ALCE (Gao et al., EMNLP 2023) https://arxiv.org/abs/2305.14627 and RAGChecker's claim-level entailment (https://arxiv.org/abs/2408.08067). Novelty: check each verdict sentence against the cited clauses and the overrides that act on them, not just the quote. The current `answer/verify.py` is fuzzy quote matching only. Metric: citation precision and unsupported-answer rate vs quote-only verification, on a hand-labelled subset. Effort M. Risk: entailment checks inherit the same judge issues as I6.

**I8. Compiled rules with symbolic checking.** Builds on Logic-LM (Pan et al., Findings of EMNLP 2023) https://arxiv.org/abs/2305.12295. Novelty: compile the cost-relevant clauses (waiting periods, sub-limits, room-rent caps) once into typed records, each with its source clause ID, verify the numbers against the text, then compute payable amounts in Python. Plugs into `answer/costmath.py` (new rule records) and a new `ingest` step. Metric: payable-amount match and verdict accuracy on the cost-bearing cases vs the current param extraction. Effort M. Risk: extraction errors. Each rule must be checked against its clause.

**I9. Question enrichment with filtered generation.** Builds on Doc2Query-- (Gospodinov et al., ECIR 2023) https://arxiv.org/abs/2301.03266, which filters hallucinated queries before indexing. Novelty: generate likely questions per clause, filter them by a relevance check, and index them as extra representations pointing to the parent clause. This matches the planned enrichment experiment. Plugs into `index/` and `retrieve/sparse.py`. Metric: recall@30 on vocabulary-mismatch cases (the "cataract waiting period" probe). Effort M. Risk: the enrichment must never reach the verdict LLM, which ARCHITECTURE already requires.

**I10. Contextual chunk headers.** Builds on Contextual Retrieval (https://www.anthropic.com/engineering/contextual-retrieval). Novelty: a short per-clause situating prefix (policy, section, what the clause is about), cached on the document prefix. Plugs into `ingest/chunk.py`. Metric: top-20 failure rate on the labelled dev set vs the current header. Effort S. Risk: overlaps with I4. Run I4 first and measure the marginal gain.

**I11. Position-aware packing of the context.** Builds on "Lost in the Middle" (Liu et al., TACL 2024) https://arxiv.org/abs/2307.03172. Novelty: order the context so the primary clause and any override are at the start or end, where models attend best. Plugs into `answer/context.py`. Metric: verdict accuracy on the `decided_by_exception` subset, with the ordering as the only change. Effort S. Risk: small effect, likely within noise at 120 cases.

**I12. Public span-level benchmark for policy wordings.** Builds on LegalBench-RAG (https://arxiv.org/abs/2408.10343), which gives span-level labels for legal retrieval, and InsQABench (https://arxiv.org/abs/2501.10943), the closest insurance clause-QA set (Chinese). Novelty: an English, clause-labelled claim benchmark with gold dependency IDs and exception flags, released with the corpus hashes. Plugs into `data/cases/` and `eval/`. Metric: inter-annotator agreement on a double-labelled subset, and the number of `decided_by_exception` cases. Effort L (labelling is the cost). Risk: it is only as good as its labels, and a single labeller is a weakness.

## 5. Ranking

Scores: novelty (N), resume impact for AI-engineer startup roles (R), feasibility (F), measurability (M), each 1–5. Total out of 20.

| Rank | Idea | N | R | F | M | Total |
|---|---|---|---|---|---|---|
| 1 | I1 Sufficiency-guided abstention | 4 | 4 | 4 | 4 | 16 |
| 2 | I12 Public span-level benchmark | 3 | 5 | 3 | 5 | 16 |
| 3 | I8 Compiled rules + symbolic check | 4 | 5 | 3 | 3 | 15 |
| 4 | I4 Table-row contextualisation | 2 | 3 | 5 | 5 | 15 |
| 5 | I2 Corrective exception retrieval | 3 | 4 | 3 | 4 | 14 |
| 6 | I3 Conformal abstention | 3 | 4 | 4 | 3 | 14 |
| 7 | I7 Claim-level citation verification | 2 | 3 | 4 | 4 | 13 |
| 8 | I9 Filtered question enrichment | 2 | 3 | 4 | 4 | 13 |
| 9 | I10 Contextual chunk headers | 2 | 3 | 4 | 4 | 13 |
| 10 | I5 Counterfactual edge-weight learning | 4 | 4 | 2 | 2 | 12 |
| 11 | I6 Edge-precision verifier with PPI | 2 | 2 | 4 | 4 | 12 |
| 12 | I11 Position-aware packing | 2 | 2 | 5 | 3 | 12 |

Ties at 16 break on novelty: I1 wins. Scores are my judgement. The ranking would move if the labels show the graph adds nothing.

**#1: I1 Sufficiency-guided abstention for dependency-closed context.**

Rationale: it is the one idea that tests the graph's central claim. If the closed context is sufficient, the verdict can be given; if it is not, the system should say which kind of clause is missing. That makes the graph measurable against a non-graph baseline, and it reuses code that already exists (gates 1 and 3, expansion output). It also reads well to an interviewer.

MVP scope:
- **Input:** the question facts, facets, and the final context (setup d) as clause IDs with text.
- **Output:** `sufficient` or `insufficient`, plus `missing` in {primary, definition, exception, table} and the clause IDs that the model says are missing.
- **Build:** one prompt with a structured output schema, in `answer/sufficiency.py`, wired into `answer/abstain.py` as gate 4. Log every decision in the trace.
- **Data needed:** at least 40 dev cases with gold clause IDs and `decided_by_exception`. Right now there are 3.
- **Metric:** unsupported-answer rate and false-abstention rate on the test split, with bootstrap CIs.
- **Baseline it must beat:** setup d with gate 1 only (τ = 0.30, untuned). Propose the bar as: lower unsupported-answer rate at no more than the same false-abstention rate. These thresholds are my proposal, not measured.

## 6. Claims the author must NOT make yet

1. **Any accuracy, recall, verdict or "error reduction" number.** None has been measured. The 3 dev cases are not a benchmark.
2. **"Dependency-closed retrieval reduces missing-exception errors."** No ablation exists. Setup d has never been compared with c on a labelled set.
3. **"Typed graph edges are X% precise."** The 67% figure predates the fan-out fix. Re-measure per type before quoting any figure.
4. **"Novel" or "a new method."** The retrieval stack is standard. The graph idea is an applied engineering contribution. Say that.
5. **"Beats GraphRAG" or "beats HippoRAG."** Neither was run, and they answer different questions.
6. **"Calibrated confidence" or "conformal guarantees."** The confidence levels and τ are not calibrated or tuned.
7. **"Ships a 120-case benchmark" or "7 policies."** The benchmark has 3 cases. The corpus has 6 indexed policies (niva-reassure2 is deferred).
8. **"The verdict is faithful."** Quote verification is fuzzy string matching. Citation precision and the LLM judge are unmeasured.
9. **Anything about the Indian claims outcome.** The tool is informational and has no outcome data.
