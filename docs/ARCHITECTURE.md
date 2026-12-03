# PolicyCheck: Architecture

**"Is my claim covered?" for Indian health insurance.** A user describes a hospital claim. PolicyCheck answers Covered / Not covered / Partly covered for one specific policy. It cites the exact clauses, shows the cost math (for example, room rent capped at 1% of sum insured, with a proportionate deduction), and refuses to answer when the policy text doesn't support one.

## The gap this project fills
Public insurance-RAG repos answer one question at a time and publish no accuracy numbers. **No public benchmark exists for claim decisions on Indian health policies with clause-level labels.** PolicyCheck is built to ship (status as of 2026-12-02 in brackets):
1. **PolicyCheck-Bench** [planned; 0 labelled cases so far]: about 120 hand-labelled claim scenarios over the indexed policies, each with a gold verdict, gold clause IDs and, where relevant, the gold payable amount.
2. **A measured comparison** [harness built, no runs yet] of retrieval setups (a0 → d, plus a long-context baseline) on that benchmark, with confidence intervals.

The benchmark and the comparison are the headline. The app is how a person uses it.

## Corpus
6 policies from 6 insurers are indexed (5 private, 1 public-sector); Niva Bupa is deferred because its server returned errors. Each has a policy wording and, where the insurer publishes one, a Customer Information Sheet (CIS). The list, with UINs and SHA-256 hashes, is in `data/manifest.csv`. PDFs are never committed; they are fetched from the URLs in the manifest. Scale: about 300 pages and roughly 2–4k clauses.

## Data flow

```
OFFLINE (run once per corpus version)
 PDF ─► extract (PyMuPDF, per page, keep page no.)
     ─► clean   (headers/footers, ligatures, hyphenation, whitespace, page-number lines)
     ─► segment into clauses (numbering + heading rules, per-insurer rule overrides)
     ─► classify clause_type, detect defines_term, extract raw references
     ─► resolve references → refs_out (same policy only; unresolved are logged)
     ─► build chunks (contextual header + body; split if longer than about 400 tokens)
     ─► embed (bge-base-en-v1.5)  ─► Postgres + pgvector
     ─► BM25 index per policy (V2)

ONLINE (per claim)
 scenario + policy_id
  ─► [LLM-1] facts + facet queries (structured output)       same step in every setup
  ─► per facet: dense top-30 ∥ BM25 top-30 → RRF → rerank pool 30 → top-5   (by setup)
  ─► merge facets: dedupe by clause, round-robin               → ranked clause list
  ─► (d) cross-ref expansion: 1-hop refs_out + defined terms, at most 8 extra
  ─► abstain gate 1: max reranker score < τ ?
  ─► [LLM-2] verdict: findings[{facet, clause_id, effect, quote}] + params (structured output)
  ─► citation check (id in context, quote fuzzy-matches clause) → abstain gate 2
  ─► Python cost math (caps, co-pay, proportionate deduction)
  ─► confidence level (High / Medium / Low) from retrieval and verification signals
  ─► CLI (V1) / FastAPI + SSE stage events → React (V4)
```

## Components

| Component | Responsibility | Version |
|---|---|---|
| `ingest/` | manifest-driven fetch + sha check, extract, clean, segment, refs, chunk | V1 |
| `index/` | **Dual index.** Dense: chunk embeddings in pgvector (V1). Sparse: BM25 per policy over clause text + header, built in memory from the `clause` table (V2). Both return clause_ids; fusion happens at clause level | V1 / V2 |
| `retrieve/` | facets, dense, BM25, RRF, rerank, merge, xref expand | V1 → V3 |
| `answer/` | verdict prompt, citation check, cost math, abstention, confidence | V1 → V3 |
| `eval/` | case loader, runner per setup, metrics, rank log, bootstrap CIs, judge | V1 → V3 |
| `llm/` | one client wrapper: model config, structured output, **disk cache keyed by hash(model, prompt, schema)**, usage/latency logging | V1 |
| `api/` + `web/` | FastAPI with SSE stage events, React UI, comparison view | V4 |

## Data model (Postgres)

```
policy(policy_id PK, insurer, product, uin, doc_version, source_url, sha256)

clause(clause_id PK,            -- "{policy_id}:{doc_type}:{section_no}", e.g. "hdfc-optima-secure:wording:C.2.1", "...:wording:Excl03"
       policy_id FK, doc_type,  -- 'wording' | 'cis'
       section_no, section_path,-- "C > C.2 > C.2.1"
       heading, text,           -- cleaned text, the ONLY text the LLM ever reads
       page_start, page_end,
       clause_type,             -- definition|benefit|exclusion|waiting_period|sublimit|copay|condition|claims_process|cis_row|table_row|list_item|other
       defines_term NULL,       -- e.g. "Pre-Existing Disease"
       refs_raw  JSONB,         -- reference strings as found
       refs_out  TEXT[])        -- resolved clause_ids

chunk(chunk_id PK, clause_id FK, ord, text, embedding vector(768))   -- text = header + body part
term_index(policy_id, term_norm, clause_id)
unresolved_ref(clause_id, raw, reason)
```

Retrieval returns chunks. Everything downstream, including the metrics, is at **clause** level.

## Retrieval setups compared

| Row | Setup |
|---|---|
| a0 [built] | raw scenario as one dense query (shows what the facet step is worth) |
| a [built] | facets + dense |
| b [built] | a + BM25 per policy, fused with RRF (k=60) |
| c [built] | b + cross-encoder reranker (pool 30 → 5 per facet) |
| d [built; base c] | c + cross-ref expansion + abstention gates |
| LC [built] | no retrieval: the whole policy wording in the prompt, same verdict prompt |
| tm [built] | token-matched: setup c with final_k raised until it uses as many tokens as d |
| s [built] | d + sufficiency check (deterministic pre-checks + LLM rater) + one round of typed repair along graph edges; abstains naming the missing clause type ([plan](../agent/SUFFICIENCY_PLAN.md)) |
| agent [built] | agentic: c's clauses + get_clause / search_clauses tools, max 8 calls |

The facet step, verdict prompt, models and final k are identical across rows, so each comparison isolates one change.

## Measurement design
- **Splits:** about 40 dev cases (all tuning) and about 80 test cases (scored once per setup at the end).
- **Deterministic metrics first:**
  - recall@5 and recall@10 on the merged list, before expansion
  - recall@30 (the reranker's ceiling)
  - context recall (d)
  - verdict accuracy + confusion matrix
  - citation precision/recall
  - payable-amount match
  - unsupported-answer rate
  - false-abstention rate
- **LLM judge only for faithfulness.** It uses a different model than the generator and is checked against about 30 human labels, with agreement and Cohen's kappa reported.
- **Calibration:** accuracy per confidence level (High should be well above Low).
- **Latency and cost per stage,** recorded as columns of the results table.
- **Reproducibility:** current Claude models don't accept `temperature`, so runs aren't bit-for-bit repeatable. Every LLM response is cached on disk, every run writes full traces, and the final test run is repeated 3 times with the spread reported. Bootstrap 95% CIs go on every headline number.

## Key decisions (and why)
- **Clause = unit** of retrieval, labelling and metrics. Chunks are an implementation detail.
- **Plain Python, no LlamaIndex,** so every stage is visible and swappable for the comparison.
- **Exact pgvector scan, no HNSW index.** At about 4k rows it's fast, and approximate search would only cost recall.
- **BM25 index per policy,** because filtering after a global top-k loses results. The custom tokenizer keeps numbers and codes ("excl03", "c.2.1", "30").
- **RRF on ranks, not scores,** because cosine and BM25 scores aren't comparable and RRF needs no tuning.
- **The LLM never does arithmetic.** It extracts parameters; Python computes amounts.
- **Enrichment never reaches the LLM.** Generated keywords and questions (V4 experiment) are for finding clauses only; the model reads the original text.
- **Semantic answer cache is banned.** "14 months" and "26 months" embed alike but have opposite verdicts.
- **Wording outranks the CIS.** The CIS is a summary: a CIS row can be an acceptable citation, never the only one.

## Stack
Python 3.12 (uv) · PyMuPDF · rapidfuzz · Postgres 16 + pgvector (Docker) · psycopg 3 · sentence-transformers (`BAAI/bge-base-en-v1.5`, `BAAI/bge-reranker-base`) · rank_bm25 · anthropic SDK (structured outputs via `client.messages.parse`) · pydantic · typer (CLI) · pytest · FastAPI + React/Vite (V4).

Default LLM config (in `config.yaml`, switchable):
- facets: `claude-haiku-5-5`
- verdict: `claude-opus-5-5`
- judge: `claude-sonnet-5-5`

Manav can move the verdict step to a cheaper model. The tradeoff between cost and accuracy is itself a result worth reporting.
