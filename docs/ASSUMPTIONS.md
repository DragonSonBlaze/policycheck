# PolicyCheck: Assumptions

Each assumption carries a risk note and the signal that would show it's wrong.

## Data
1. **Publicly posted wordings are the binding text.** We use the insurer-hosted PDF identified by UIN. Real policies can carry endorsements, riders and schedule-specific values (sum insured, chosen co-pay) that we don't see. *Mitigation:* those values come from the user's scenario as facts, not from the corpus.
2. **One wording per policy, frozen.** Versions are pinned by SHA-256 in `data/manifest.csv`. When an insurer revises a product, we don't follow; the benchmark stays tied to the frozen versions.
3. **The CIS may not match its wording version.** Aditya Birla's CIS UIN (…V022627) differs from its wording UIN (…V012324). The CIS is supporting material only. Where the two conflict, the wording wins, and the case is noted.
4. **All 7 wordings are text PDFs** (checked: 2.5–4.7k characters per page, no OCR needed). Scanned PDFs are out of scope.
5. **Indemnity health plans only** (individual/family floater). Hospital-cash, top-up, critical-illness and group policies are excluded: different benefit logic.
6. **IRDAI standardisation holds.** Standard definitions and exclusion codes (Excl01–Excl18) appear in every wording (confirmed: 15–25 "Excl" hits per document). The parser relies on this.
7. **References to Acts are external** ("Section 45 of the Insurance Act", "Section 80D"). They are never resolved to clauses. A reference resolves only within the same policy.

## Users and questions
8. A user knows **which policy** they hold. Retrieval is always scoped to one `policy_id`, except in comparison mode.
9. The user gives the key facts in plain English: age, procedure or diagnosis, months since the policy started, room type/rent, sum insured, hospital city. Missing facts mean a "Partly covered / depends on X" answer, not a guess.
10. Answers are **informational, not claim decisions.** The UI and README say so.

## Evaluation
11. **Gold labels are written by Manav,** using the wording, before looking at system output for that case. Ombudsman awards inspire scenarios, but verdicts are re-decided against our policies.
12. **About 120 cases is enough to detect large effects, not small ones.** With 80 test cases, a 95% CI on accuracy is roughly ±8–10 points. Only differences whose CIs separate are claimed.
13. **LLM judge reliability is measured, not assumed** (30 human-labelled items, kappa reported). Generator and judge come from the same vendor (Claude), so their errors may be correlated. This limitation is stated in the README.
14. **No temperature control.** Current Claude models reject `temperature`, so repeatability comes from the response cache plus 3 repeated final runs with the spread reported.

## Environment
15. Runs on Manav's M-series Mac: Python 3.12 via uv, Postgres + pgvector via Docker.
16. **Disk is tight (about 8 GB free).** Use `bge-reranker-base` (about 1.1 GB) rather than v2-m3 (about 2.3 GB). Keep the Docker volume small, and don't download other models.
17. An Anthropic API key or `ant auth login` credential is available. A full benchmark run is a few hundred LLM calls: cost is a few dollars per run with the default config, logged per run.
18. No CI, monitoring, cloud deployment or infrastructure-as-code: this is a personal laptop app.
