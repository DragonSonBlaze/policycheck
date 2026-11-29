# PolicyCheck

**"Is my claim covered?" for Indian health insurance.** Describe a hospital claim. PolicyCheck finds the clauses in your policy wording that decide it, then answers Covered / Not covered / Partly covered with exact clause citations.

Claims get rejected over clauses people never read: waiting periods, room-rent sub-limits, co-pay, pre-existing disease definitions. Policy wordings run 30–100 pages and refer to each other ("as defined in 3.22", "subject to Section 4.2"). PolicyCheck parses them into clauses, links those cross-references, and evaluates every retrieval choice against hand-labelled claim cases.

## Status: V1 (data + dense-retrieval MVP)

| Built | Next (see [docs/ROADMAP.md](docs/ROADMAP.md)) |
|---|---|
| Corpus of 6 insurers' policy wordings + CIS, pinned by SHA-256 ([data/manifest.csv](data/manifest.csv)) | V2: BM25 + RRF hybrid search, cross-encoder reranker, k-sweep |
| Cleaning: positional header/footer removal, two-column reading order, hyphenation | V3: cross-reference expansion, citation verification, cost math, abstention, long-context baseline, LLM judge |
| Clause segmentation (≈3k clauses incl. table rows), cross-reference + defined-term resolution | V4: FastAPI + streaming UI, policy comparison |
| pgvector index (bge-base, exact search), LLM facet extraction, round-robin facet merge | |
| Verdict with citations (`policycheck ask`), evaluation harness with rank logs | |

No accuracy numbers are published yet. They'll appear only once they come from a labelled run.

## Quickstart

```bash
uv sync
docker compose up -d                      # Postgres + pgvector on :5434
uv run policycheck ingest fetch           # verify PDFs listed in data/manifest.csv (PDFs are not committed)
uv run policycheck ingest clean && uv run policycheck ingest segment
uv run policycheck ingest refs && uv run policycheck ingest chunk
uv run policycheck index --rebuild
export ANTHROPIC_API_KEY=...              # needed for setup "a" and verdicts
uv run policycheck ask --policy hdfc-optima-secure --setup a "Father, 62, knee replacement 18 months after buying the policy, private room at 7000/day, sum insured 5 lakh"
uv run pytest -q
```

## Design docs
- [Architecture](docs/ARCHITECTURE.md)
- [Assumptions](docs/ASSUMPTIONS.md)
- [Roadmap](docs/ROADMAP.md)
- [Clause dependency graph](docs/LINKING.md): the core idea, typed clause links and dependency-closed retrieval
- [Future scope](docs/FUTURE_SCOPE.md)
- Build log: [RUNLOG.md](RUNLOG.md)

*Informational only, not a claim decision. Policy documents belong to their insurers and are fetched from the insurers' own websites.*
