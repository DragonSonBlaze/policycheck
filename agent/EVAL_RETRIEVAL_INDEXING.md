# Independent eval: PolicyCheck indexing and retrieval (2026-12-02)

Reviewer scope: PDF cleaning through retrieval pipeline, read-only. No code, tests, data or docs were changed. No LLM calls were made (facets were supplied from `data/cases/demo_facets_*.json`; `link-llm` was not run). Scratch probes lived under the session scratchpad.

**Environment note:** Docker Desktop failed during the audit ("Docker Desktop is unable to start"), so Postgres on :5434 went down after the first probes. The pytest run and the demos, sparse and label-helper runs, and the rank probes all completed while it was up. A final merged-rank check (which needs the DB) could not be run. Nothing was restarted.

## Verdict
1. The engineering is real. `uv run pytest -q -p no:warnings` gives **368 passed, 3 deselected** (the `live` marker), 20 s. The no-LLM path runs end to end.
2. Nothing in the retrieval stack is measured yet. `data/cases/cases.jsonl` has **3 dev cases** and no test split, `results/` is empty, and no edge-QA CSV has been filled in. There are no accuracy or recall numbers, and `README.md` says so correctly.
3. The typed graph is the differentiator, and it is not yet trustworthy. On my 140-edge hand sample, **94 were correct (67%)**. OVERRIDES, the highest-priority type, is 6/14 correct, because container references fan out to unrelated clauses.
4. The docs overclaim. ARCHITECTURE.md says the project "ships" a 120-case bench and a measured a/b/c/d comparison, and it lists a cross-encoder reranker and setup c. None of that exists in code: the CLI accepts only `a0|a|b|d`, there is no reranker, and the corpus has 6 indexed policies, not 7.
5. Not interview-ready as an accuracy story. The defensible story today is "typed, auditable clause graph with a rule-based build and a test suite"; any "accuracy" or "verdict error reduction" claim has to wait for the items under "What must be true".

## Scorecard (1 = poor, 5 = strong)

| Area | Score | Justification |
|---|---|---|
| PDF cleaning | 3 | Header/footer removal, two-column ordering and hyphenation are implemented and reported per policy. Heading artifacts remain, and the cleaned text keeps only 67–97% of raw characters (ICICI wording 69%), with no content-loss audit. |
| Clause segmentation | 3 | 3,041 clauses, all acceptance checks pass. But 1,606 (53%) are `table_row`, and 5 of 30 sampled prose clauses had a bad heading or type (body sentence as heading, inherited preface heading, `other` for benefits). Acceptance thresholds were set by the author. |
| Reference resolution | 3 | 2,665 raw refs (2,426 are defined-term R4). 27 are unresolved. A numbering mismatch resolves silently to the wrong clause (see finding 8). |
| Dependency graph | 2 | Good idea and clean schema, with a sound in-edge lookup and hub damping. Measured precision is 67% on my sample. Container fan-out, a page-proximity fallback, and bare-key parent lookup each inject wrong edges. The LLM pass was never run. |
| Dense index | 4 | bge-base with the query prefix, passages without it, exact pgvector scan, 3,152 chunks, none over 400 words. Simple and correct. Recall is unmeasured. |
| Sparse index | 3 | Okapi BM25 is written out correctly, per policy, with a tokenizer that keeps section codes. Numeric-only and header-less table rows tie and dominate (for example 6 of the top 10 for "maternity waiting period" in tata are table rows). |
| Fusion (RRF) | 3 | Rank-based RRF with k=60 is correct and tested. No evidence it beats dense alone, since no comparison run exists. |
| Query facets | 2 | One prompt and a structured schema. No facet-level eval. The protect demo facet ("specific exclusions list non-medical items excluded") misses the clause a human expert needs. |
| Expansion | 3 | Thoughtful design: per-type caps, damping, shared-definition bonus, path-carrying expansions, budget. But `rel` is a raw max cosine (`pipeline.py:99-103`), not a reranker score, and the protect demo's only useful addition (B.2.3) came via a correct OVERRIDES edge from C.g3.3. |
| Test quality | 3 | 368 tests across 34 files, including BM25, tokenizer, RRF, expand, link, refs. None check real-data edge precision, table-row quality, or a known-answer retrieval case. |
| Reproducibility | 2 | Config pinned and LLM disk cache present. But the DB is a Docker dependency that just failed, the HF model is not revision-pinned, the device (mps vs cpu) changes embeddings, and `results/` holds no run_id. |
| Documentation honesty | 2 | README is honest about V1 and about having no numbers. ARCHITECTURE and ROADMAP describe unbuilt setup c, a reranker, an abstain gate, a shipped bench, and 7 policies in present tense. |

## Top 10 findings (ranked by severity)

1. **Accuracy claims cannot be made, and docs read as if they can.** `data/cases/cases.jsonl` has 3 dev cases; no `gold_dependency_ids` or `decided_by_exception` values exist (LINKING.md required them before labelling); `results/` is empty; no `edge_qa_*.csv` was filled. ARCHITECTURE.md "The gap this project fills" says PolicyCheck "ships" the 120-case bench and a measured comparison. **Fix:** move those to a "planned" section, and do not state any metric until a labelled run with a run_id exists.

2. **Container references fan out into wrong OVERRIDES/REFERS_TO edges.** `src/policycheck/ingest/link.py:153-156` (`_targets`) returns up to `CONTAINER_MAX_CHILDREN=5` children of a container (`ingest/refs.py:54`, `:356`). One sentence in an exclusion ("Excluded Providers ... of Section D.1. shall not apply to this Cover") becomes **6 OVERRIDES edges** (to D.1.1, D.1.2, D.1.3, D.1.11, the portability and waiting-period clauses). OVERRIDES has priority weight 1.0 and reserved slots (`expand.py`), so these inject wrong clauses straight into verdict context. Similarly "Section C.1" in REFERS_TO resolves to C.1.1.1 (hdfc C.13.10). **Fix:** for a container target, emit the edge to the container only, or require the cue to name a specific child; never create OVERRIDES to a container's children without review.

3. **Table rows are serialised so their meaning is lost, and they dominate retrieval.** `ingest/segment.py:700-708` writes `Columns: a | b | c` and `Row: x | y | z` as two flattened lists, so each value is no longer tied to its column header or table title. `hdfc-optima-secure:wording:C.t7r4` ("Row: Hydrocele/Rectocele | Joint replacement surgeries | Surgery for Nasal septum deviation") mixes three unrelated procedures in one clause. In the protect demo, 9 of the top 10 are `D.t17rN` rows whose text is only a number ("3", "23"). In the sparse probe for tata, 6 of the top 10 for "maternity waiting period" are roman-numeral rows tied at the same BM25 score. **Fix:** emit one line per row as `<table title> | <column header>: <value>`, drop or merge numeric-only rows, and cap table hits per table in the merge.

4. **No reranker and no setup c; `rel` is a raw cosine.** `grep -rn rerank src` finds only a comment (`retrieve/pipeline.py:96`). `cli.py` and `ask --help` accept `a0|a|b|d` only. `pipeline.py:99-103` uses max chunk cosine for `rel`, and RUNLOG.md:810 admits the weak-type gating rarely fires. The abstain gate (ARCHITECTURE "abstain gate 1") and recall@30 ceiling are not implemented. **Fix:** either implement bge-reranker-base as setup c with a score cache, or remove c from every doc.

5. **LIMITED_BY_TABLE uses a page-proximity fallback and fans out.** `ingest/link.py:324` (`near = [...]`) links "as specified in the table below" to any table row on the same page or the next, within the same root section. In my 20-edge sample, `B.g2.1` (daily cash allowance) links to the row `B.t4r4 'Hydrocele'`, which is wrong. Each table sentence can add up to `LIMITED_BY_TABLE_CAP=10` row edges (`link.py`, cap constant). **Fix:** only link when the table is named (Annexure/Table ID); otherwise emit no edge and log the miss.

6. **PARENT_CONTEXT and HAS_NOTE resolve parents by bare section key.** `link.py:272-300` looks up `normalize_key(parts[-2])` via `clause_keys` (`refs.py:79`), so a bare letter like "C" collides across blocks. In my sample, 8 of 20 PARENT_CONTEXT edges point to the wrong parent (for example every `C.g*` clause in one set points to "C. Wellness Tasks"). HAS_NOTE has only **8 edges** across the corpus; the uiic proportionate-deduction note links to 3 clauses, 3 of them wrongly (Network Provider, In-Patient Care, Emergency Care). **Fix:** key parents by full `section_path`, and measure HAS_NOTE recall against the notes you know exist.

7. **The LLM exception pass was never run; 445 cue sentences are unresolved.** `unresolved_cues.jsonl` has 216 SUBJECT_TO, 177 EXCEPTION_OF and 52 OVERRIDES cues. The edge file has **zero** `method=llm` edges. RUNLOG.md:770 confirms only `--dry-run`. LINKING.md step 4 and the exception story depend on this. **Fix:** run `link-llm --dry-run` and report candidate counts; hand-check a sample before claiming exception coverage.

8. **Cross-reference numbering drift resolves silently to the wrong clause.** In `abhi-activ-one-max`, C.13.2 cites "Section B.1.49 (Pre-Existing Disease (PED))" but segmented `B.1.49` is "Portability" (`B.1.60` is Specific Waiting Period). The edge is EXCEPTION_OF to Portability, which is wrong on the face of the text. Other unresolved refs show drift like "Section B13" vs `B.13` (tata) and "Section B-2.9" (hdfc). Only 27 refs are unresolved, but silent mis-resolution is worse than an unresolved ref. **Fix:** check resolved numbers against the cited name (for example "Pre-Existing Disease") and fail the edge when they disagree; add hyphen/space normalisation.

9. **Facets are the bottleneck and nothing measures them.** The protect demo's hand-written facet ("specific exclusions list non-medical items excluded") never surfaces `B.2.3 Protect Benefit` in the top 10; only the expansion adds it. With the user's own phrasing, `B.2.3` ranks 1 on both dense and BM25 (probe below). The facets call is the largest variance in the pipeline and has no recall metric. **Fix:** log LLM facets for every eval case and report facet recall against gold clauses before tuning anything downstream.

10. **Heading and type defects, plus inconsistent corpus claims.** Five of 30 sampled prose clauses have a body sentence as heading (`icici E.g7.1`, `E.g12.1`), an inherited preface heading (`tata Excl06-part2`: "In view of this coverage getting extended, exclusi..."), or `other` type for a benefit (`icici E.g14.23 Tele Consultation`). The chunk header uses this heading, so the contextual header is wrong for those chunks. Corpus counts also disagree: README says 6 insurers, ARCHITECTURE says 7 policies (5 private + 1 public), and niva-reassure2 is `deferred-v2` in the manifest. **Fix:** derive headings from the first line only when it is a title, and reconcile the counts in all docs.

Also noted (lower severity): USES_DEFINITION is 2,294 of 3,311 edges (69%); the term match is case-insensitive, so the lowercase word "fraud" links to a clause heading (`C.fraud`); 22 definitions have no `defines_term`.

## Retrieval probe results

Facet-supplied runs used `retrieve()` with `facets_override` (no LLM). Ranks are from the printed top-10 unless marked otherwise.

| Query (policy) | Setup | Expected clause | Found at rank | Notes |
|---|---|---|---|---|
| Knee replacement, 18 months, private room (hdfc) | a, d | Excl02 specified-disease waiting period | 1 | Correct. Expansion (d) added only B.1.1 via REFERS_TO. |
| Same | b | Excl02 | 1 | Correct. |
| Same | a | B.1.1.1 "Proportionate deduction on Room Rent" | 8 | Found but low; rank 2 under b. |
| Same | a, b, d | B.g4.1 "1% of sum insured per day" room cap | 5 | Correct and in top 5. |
| Same | a, b | C.t7r4 "Joint replacement surgeries" row | not in top 10 | Dense rank 169; BM25 rank 1 for facet 1 only. Merged position not verified (DB down). The row also mixes three procedures. |
| Non-medical expenses under Protect Benefit (hdfc), demo facet | a, b, d | B.2.3 Protect Benefit | not in top 10 (d adds it at score 0.50 via OVERRIDES from C.g3.3) | Facet mismatch. With the raw user query, B.2.3 ranks 1 (dense) and 1 (BM25). |
| Same | a, b, d | D.t17 non-medical items (Annexure list) | not useful | 9 of top 10 are bare-number rows (D.t17r1..r23). |
| "cataract waiting period" (icici) sparse | BM25 | Excl02 specified disease list | BM25 7, dense 5 | Found in top 10. C.g2.8, the list containing "Cataracts", is BM25 12 and dense 160. |
| "room rent limit" (bajaj) sparse | BM25 | B.45 Room rent | 1 | Correct. |
| "maternity waiting period" (tata) sparse | BM25 | Maternity waiting clause (Excl06-family, heading garbled) | 4 | 6 of top 10 are roman-numeral table rows tied at 4.7297. S1.22 definition ranks 1. |
| "co-payment senior citizen" (uiic) sparse | BM25 | Senior co-pay clause | not found | No clause contains both terms; "co-payments" appears only in A.g3.9. Possibly no explicit clause exists; not verified against the PDF. Top hit A.1.2 "Sub-limit (Senior Citizen plans)" is adjacent. |
| "ambulance limit" (abhi) sparse | BM25 | B.2.3 Ambulance | 2 | Correct. C.13.14.t22r2 "Road Ambulance Cover (per hospitalization)" is 4. Rank 1 is a claim-document row (noise). |
| "room rent limit proportionate deduction" (hdfc) label-helper | dense / BM25 | B.1.1.1 "Proportionate deduction on Room Rent" | 3 / 1 | Correct. |
| "pre-existing disease waiting period" (abhi) label-helper | dense / BM25 | Excl01 D.1.1 PED exclusion (36 months) | 8 / 11 | Not top 10 for BM25. C.13.2 (optional PED reduction) ranks 1 dense, above the core clause. |

## Edge precision sample

Method: I read each edge's source, target and evidence sentence from `data/processed/edges.jsonl`. "Correct" means the target is the clause the cited sentence actually depends on. For types with at least 20 edges I used the first 20 from a seeded sample; for smaller types I judged all of them. USES_DEFINITION printed 14 in my sample. Uncertain means the evidence is truncated at 230 characters and I could not confirm.

| Type | n | Correct | Uncertain | Dubious | Wrong | Examples of wrong edges |
|---|---|---|---|---|---|---|
| OVERRIDES | 14 | 6 | 2 | 0 | 6 | Excl11#2 → Excl02, D.1.portability, Excl03, Excl01, Excl11, D.1.waiting-period: all from one "Section D.1. shall not apply" sentence |
| EXCEPTION_OF | 7 | 3 | 0 | 3 | 1 | C.13.2 → B.1.49: text says "B.1.49 (PED)", segmented B.1.49 is Portability. Dubious: S1.41→S1, Excl11→S3, S4.16→S4 ("other than" self-descriptions pointing to a container) |
| SUBJECT_TO | 17 | 9 | 6 | 0 | 2 | C.8 → B.1.25 (sentence cites Section C.1, not the Hospitalization definition); S2.9 → S2.1 (cited section absent from sentence) |
| LIMITED_BY_TABLE | 20 | 16 | 3 | 0 | 1 | B.g2.1 → B.t4r4 "Hydrocele" (page-proximity fallback) |
| HAS_NOTE | 8 | 5 | 0 | 0 | 3 | A.26, A.18, A.12 → uiic proportionate-deduction note (sibling / term overlap, no real dependency) |
| PARENT_CONTEXT | 20 | 10 | 2 | 0 | 8 | C.g3.2, C.g3.20, C.g5.2, C.g2.1, C.g4.9 → "C. Wellness Tasks" (bare-key collision); Excl01#2 → E.2.5 Other Renewal Conditions |
| REFERS_TO | 20 | 17 | 0 | 0 | 3 | C.13.10 → C.1.1.1 (container fan-out, should be C.1); Excl11 → Excl11#2 and Excl02 → Excl02#2 (duplicate copies of one exclusion) |
| SUMMARISED_BY | 20 | 15 | 0 | 0 | 5 | CIS "10. Claim Protector" → heading "Claim"; "Chronic Disease" → "Disease"; two rows → "Oocyte"; "07." waiting-period row → "Illness" (numbers and generic words) |
| USES_DEFINITION | 14 | 13 | 0 | 0 | 1 | "fraud" (lowercase, in Renewal clause) → clause C.fraud, a heading not a definition |
| **Total** | **140** | **94** | **13** | **3** | **30** | Strict precision 67%; wrong-or-dubious 24% |

Not sampled: 445 unresolved cues (no edges), and the 2,294 USES_DEFINITION edges beyond my 14.

## Definition coverage and sizes (data evidence)
- 442 `definition` clauses; 420 `term_index` rows (95%); 22 definitions without `defines_term`.
- 3,041 clauses: 1,606 `table_row`, 130 `cis_row`, 442 definition, 276 benefit, 212 exclusion, 171 condition, 144 other, 21 claims_process, 15 copay, 14 waiting_period, 10 sublimit. Only 14 waiting_period and 10 sublimit clauses across six insurers is thin for a claims corpus; the classifier is probably under-typing waiting periods that sit in tables.
- 3,152 chunks; word counts min 9, median 49, max 363; none over 400; 2,958 clauses have one chunk.

## What is genuinely differentiated vs standard RAG, and what is not

**Differentiated (defensible if measured):**
- Typed, document-native edges (OVERRIDES, EXCEPTION_OF, SUBJECT_TO, USES_DEFINITION, HAS_NOTE, LIMITED_BY_TABLE, SUMMARISED_BY) built from numbering and cue phrases with evidence strings, and auditable by hand.
- In-edge lookup ("who switches this rule off"), which the protect demo shows working once: B.2.3 was pulled in by an OVERRIDES edge from the exclusion it overrides.
- Hub damping on definitions and per-type budget caps; expansion carries a full path.
- Clause as the retrieval unit, with a per-policy BM25 whose tokenizer keeps section codes.
- A deliberate no-semantic-cache stance and a "LLM never does arithmetic" design (cost math not yet built).

**Not differentiated:**
- bge dense retrieval, exact pgvector scan, BM25, RRF, LLM query facets and round-robin merge are standard.
- Without the reranker and labelled data, the expansion's `rel` term is cosine, and the value of the graph is unproven.

## What must be true before any accuracy claim can be made
1. A labelled set (about 40 dev and about 80 test cases, per ARCHITECTURE) with gold clause IDs, a dev/test split, and `decided_by_exception` on at least 15 cases.
2. Edge precision measured per type on at least 30 hand-checked edges, with OVERRIDES and EXCEPTION_OF at or above roughly 90% after the fan-out fix. Then remove or down-weight types that stay below that.
3. Recall@5/10/30 and facet recall reported per setup, on the locked test split, with bootstrap CIs and a run_id written to `results/`.
4. Setup c actually implemented (reranker), or c removed from every claim.
5. The LLM exception pass either run and hand-checked, or stated as not done.
6. Reproducibility: DB up in CI or documented, HF model revision pinned, device recorded, three repeated runs.
7. Verdict accuracy and citation checks, which do not exist yet. Until then, do not claim verdict error reduction.

## Recommended next 5 tasks (in order)
1. **Fix edge fan-out and the table fallback** in `ingest/link.py` (container targets at `:153-156`, page-proximity at `:324`). Add regression tests from the D.1 and C.1 examples. Re-run `ingest link` and the edge QA sample; target at least 90% precision on OVERRIDES and EXCEPTION_OF.
2. **Fix table-row serialisation** in `ingest/segment.py:700-708` to carry the table title and column header on each row, and drop or merge numeric-only rows. Rebuild chunks, index and sparse, then re-run the tata maternity and protect probes.
3. **Build the labelled dev set** (gold IDs, `decided_by_exception`) before any new setup. Log LLM facets per case and report facet recall alongside clause recall for setups a, b, d.
4. **Run and hand-check the LLM exception pass** (`link-llm --dry-run`, then a 30-edge sample) and publish precision per type with `edges precision`. Drop any type that falls below the threshold.
5. **Implement the reranker as setup c** and wire `rel` to it, then correct ARCHITECTURE, ROADMAP and README so they describe only implemented and measured items (7 vs 6 policies, the bench, c, and the abstain gate).
