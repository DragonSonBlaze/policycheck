# PolicyCheck: Future Scope

Not in V1–V4 unless measurement says otherwise. Each item names the problem it would solve and how we would know it helped.

## Retrieval
- **Document enrichment / multi-representation index** (likely questions + keywords per clause, generated offline; each representation points to the parent clause). *When:* the rank log shows gold clauses missing from the top 30 because of a vocabulary mismatch. *Measure:* recall@30 and recall@10 against setup c. (Lightweight version planned as a V4 experiment.)
- **Embedding-based facet router** in place of the LLM facet call (classify into fixed facet types in about 10 ms). Facts extraction still needs an LLM. *Measure:* facet coverage and latency compared with the LLM facets.
- **Late-interaction retrieval** (ColBERT) or **page-image retrieval** (ColPali), which would remove the PDF parsing step. *Measure:* recall@10 and indexing effort.
- **Fine-tuned embeddings** on the dev cases plus synthetic pairs. Only worth trying if recall plateaus.
- **2-hop cross-references and a full reference graph** (GraphRAG-style). *Measure:* context recall on cases marked `needs_xref`.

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
- More insurers and policies, with automatic detection when an insurer publishes a new version.
- A shareable result page ("why my claim may be rejected") with citations.
- Ask-across-policies mode for buyers ("which of these covers cataract in year 1?").

## Explicitly not planned
Multi-tenant SaaS, auth, cloud deployment, CI pipelines, monitoring stacks, LangChain/LlamaIndex rewrites.
