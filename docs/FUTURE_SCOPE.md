# PolicyCheck: Future Scope

Not in V1–V4 unless measurement says otherwise. Each item names the problem it would solve and how we would know it helped.

## Retrieval
- **Document enrichment / multi-representation index** (likely questions + keywords per clause, generated offline; each representation points to the parent clause). *When:* the rank log shows gold clauses missing from the top 30 because of a vocabulary mismatch. *Measure:* recall@30 and recall@10 against setup c. (Lightweight version planned as a V4 experiment.)
- **Embedding-based facet router** in place of the LLM facet call (classify into fixed facet types in about 10 ms). Facts extraction still needs an LLM. *Measure:* facet coverage and latency compared with the LLM facets.
- **Late-interaction retrieval** (ColBERT) or **page-image retrieval** (ColPali), which would remove the PDF parsing step. *Measure:* recall@10 and indexing effort.
- **Fine-tuned embeddings** on the dev cases plus synthetic pairs. Only worth trying if recall plateaus.
- **2-hop cross-references and a full reference graph** (GraphRAG-style). *Measure:* context recall on cases marked `needs_xref`.

- **Learned sparse retrieval** (SPLADE) in place of BM25 for the sparse side of the hybrid index. *Measure:* recall@30 against BM25 at equal latency.

## Caching
Decided: PolicyCheck caches at every layer where the answer is deterministic for its key. One layer is banned outright.

| Layer | Key | Status | Notes |
|---|---|---|---|
| Parsed clauses, chunks, embeddings | corpus SHA-256 + pipeline version | Built (V1: processed files + DB) | Rebuild only when the manifest or the ingest code changes |
| LLM response cache (disk) | sha256(model + effort + system + user + schema) | Built (V1) | Makes eval reruns free and repeatable; `POLICYCHECK_NO_CACHE=1` bypasses it |
| Query-embedding cache | exact query string + embedding model | Future | Small saving (about 50–100 ms per facet), but free |
| BM25 index | policy_id + corpus version | V2 (built in memory at process start) | About 3k clauses builds in under 1 s; persist only if startup gets slow |
| Reranker score cache | (query, clause_id, reranker model) | Future (with V2 reranker) | The biggest retrieval cost (1–3 s per claim); makes k-sweeps and eval reruns cheap |
| Provider prompt caching | stable system prompt prefix (+ whole policy for the LC baseline) | Partly built (system prompt marked `cache_control`) | Needs a prefix of 1–4k+ tokens to engage; matters most for the long-context baseline |
| Final-answer cache | normalised facts JSON + policy_id + index/prompt/model versions | Future (V4) | Exact match on extracted facts, never on raw text; invalidated by any version change |
| ~~Semantic answer cache~~ | ~~query embedding similarity~~ | **Banned** | "Cataract at 14 months" and "at 26 months" embed almost identically but get opposite verdicts |

*Measure:* cache hit rate, the p50 latency saved, and dollars per eval run, logged per run.

## Answering
- **Missing-fact follow-up questions** ("Was the diabetes declared at purchase?") instead of answering "depends".
- **Rider and endorsement support** (upload your policy schedule).
- **Hindi and code-mixed scenarios.** Wordings are English; queries need not be.
- **Claim-rejection-letter mode:** paste the insurer's rejection reason, then check it against the cited clause.

## Evaluation
- **Grow the benchmark** past 120 with Ombudsman-derived cases, and release it as a dataset (CSV + scenario generator).
- **A judge from a different vendor** (local Ollama model) to reduce correlated errors.
- **Prediction-powered inference / ARES-style correction** of judge scores using the human-labelled subset.
- **Conformal abstention** (abstention thresholds with coverage guarantees).

## Product
- **Use it without an API key ("bring your own Claude").** Today every LLM step (facets, verdict, judge, link-llm) calls the Anthropic API through `llm/client.py`. Two ways to drop that requirement:
  1. **MCP server mode (preferred).** Expose PolicyCheck's deterministic parts as MCP tools: `list_policies`, `search_clauses` (hybrid + rerank), `expand_dependencies` (the clause graph), `get_clause`, `compute_cost` (cost math), `verify_quote`. A user's own Claude (Claude Desktop or Claude Code, on their existing plan) does the reasoning and calls the tools. Indexing, retrieval, the graph and cost math stay local and free. Only the reasoning moves to the user's Claude. A `policycheck-mcp` entry point, plus a prompt/skill file that tells Claude the claim-check procedure (facts → facets → search → expand → check overrides → cost → cite).
  2. **Local model provider.** A provider interface in `llm/client.py` (`anthropic` | `ollama`) with the same structured-output contract (JSON schema + validation + retry), so the pipeline runs fully offline on an open model.
  - *Measure:* run both against the API setup on the same benchmark (verdict accuracy, citation precision, exception recall) and publish the gap. Tool-driven reasoning may differ from the fixed pipeline.
- More insurers and policies, with automatic detection when an insurer publishes a new version.
- A shareable result page ("why my claim may be rejected") with citations.
- Ask-across-policies mode for buyers ("which of these covers cataract in year 1?").

## Explicitly not planned
Multi-tenant SaaS, auth, cloud deployment, CI pipelines, monitoring stacks, LangChain/LlamaIndex rewrites.
