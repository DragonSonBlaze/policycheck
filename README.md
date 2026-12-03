# PolicyCheck

**"Is my claim covered?" for Indian health insurance.** Describe a hospital claim. PolicyCheck finds the clauses in your policy wording that decide it, then answers Covered / Not covered / Partly covered with exact clause citations.

Claims get rejected over clauses people never read: waiting periods, room-rent sub-limits, co-pay, pre-existing disease definitions. Policy wordings run 30–100 pages and refer to each other ("as defined in 3.22", "subject to Section 4.2"). PolicyCheck parses them into clauses, links those cross-references, and evaluates every retrieval choice against hand-labelled claim cases.

## Status (2026-12-03): pipeline built, not yet measured

| Built | Still to do |
|---|---|
| Corpus of 6 insurers' wordings + CIS, pinned by SHA-256 ([data/manifest.csv](data/manifest.csv)) | Label the dev/test cases (0 labelled so far) |
| Cleaning (positional header/footer removal, two-column order), clause segmentation incl. tables and per-cell list items | First live runs (no LLM call has been made yet) |
| **Dual index:** bge-base dense in pgvector (exact) + own BM25 per policy, fused with RRF; cross-encoder reranker | Hand-check edge precision (`policycheck edges sample`) |
| **Clause dependency graph** (overrides, exceptions, definitions, notes, tables, list PART_OF links) and dependency-closed retrieval ([docs/LINKING.md](docs/LINKING.md)) | Tune abstention τ and the expansion budget on dev |
| LLM facet extraction, structured reasoning, verdict with verified quotes, deterministic cost math, abstention gates, confidence levels |
| **Sufficiency-guided typed repair (setup s):** checks whether the context can decide the claim, names the missing clause type, repairs it along the matching graph edge, else abstains with the reason | Learned edge weights (gated behind the Phase-0 gap measurement) |
| Evaluation: rank logs, Phase-0 gap metrics, token-matched / long-context / agentic baselines, LLM judge + kappa, bootstrap CIs, k-sweep | Document enrichment (questions per chunk, medical-term normalisation) |
| FastAPI with streamed stages + React UI + policy comparison | |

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

## Run the app

Backend (FastAPI, from the repo root, with Postgres running):

```bash
uv run uvicorn policycheck.api.app:app --reload --port 8000
```

Frontend (Vite, in a second terminal; `/api` is proxied to port 8000):

```bash
cd web && npm install && npm run dev      # open http://localhost:5173
```

Without `ANTHROPIC_API_KEY` the retrieval stages still stream, then the verdict stage reports that the LLM is not configured.

## Design docs
- [Architecture](docs/ARCHITECTURE.md)
- [Assumptions](docs/ASSUMPTIONS.md)
- [Roadmap](docs/ROADMAP.md)
- [Clause dependency graph](docs/LINKING.md): the core idea, typed clause links and dependency-closed retrieval
- [Future scope](docs/FUTURE_SCOPE.md)
- Build log: [RUNLOG.md](RUNLOG.md)

*Informational only, not a claim decision. Policy documents belong to their insurers and are fetched from the insurers' own websites.*
