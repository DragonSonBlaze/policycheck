# PolicyCheck Run Log

## STEP S1: Project scaffold

### DONE
- Initialized `uv` package with Python 3.12 pinned (`.python-version`, `pyproject.toml`, `uv.lock`).
- Added runtime dependencies (`pymupdf`, `rapidfuzz`, `pydantic`, `pyyaml`, `typer`, `psycopg[binary]`, `pgvector`, `numpy`, `sentence-transformers`, `anthropic`, `python-dotenv`) and dev dependency (`pytest`); `tiktoken` not added.
- Created `.gitignore` ignoring `data/raw/`, `data/processed/`, `results/*/*` (except `results/*/summary.md`), `.env`, `.cache/`, `__pycache__/`, `.pytest_cache/`, `.venv/`.
- Created `.env.example`, `docker-compose.yml` (`db` service using `pgvector/pgvector:pg16`, `5433:5432`, user/password/db `policycheck`, named volume `pgdata`), and `config.yaml`.
- Implemented `src/policycheck/config.py` (`Settings` + `load_settings`) and `src/policycheck/cli.py` (5 placeholder commands: `ingest`, `index`, `ask`, `eval`, `label-helper`).
- Added unit tests in `tests/test_config.py` and `tests/test_cli.py`.
- Initialized git repository and verified `.gitignore` excludes `data/raw/*.pdf`, `data/processed/`, and `results/*/*` except `summary.md`.

### CHECKS
- `uv run policycheck --help`: PASS — lists `ingest`, `index`, `ask`, `eval`, `label-helper`.
- `docker compose up -d` then `docker compose exec db psql -U policycheck -c "select 1"`: FAIL — `pgvector/pgvector:pg16` image pulled and container `policycheck-db-1` created, but startup failed with `Bind for 0.0.0.0:5433 failed: port is already allocated` (`simlab-backend-db-1` is currently bound to `0.0.0.0:5433->5432/tcp`).
- `uv run pytest -q`: PASS — `4 passed in 0.14s`.
- `git status`: PASS — no PDFs staged or tracked (`git check-ignore -v data/raw/hdfc-optima-secure_pw.pdf` matched `.gitignore:1:data/raw/`).

### NUMBERS
none

### SKIPPED/DEVIATIONS
- `docker compose exec db psql -U policycheck -c "select 1"` did not run because `docker compose up -d` failed on port `5433` already allocated by existing container `simlab-backend-db-1`. Did not stop `simlab-backend-db-1` or change port `5433` silently.

### QUESTIONS
- Port `5433` on localhost is currently bound by running container `simlab-backend-db-1` (`postgres:16`, up 8 days). Should I change PolicyCheck's host port in `docker-compose.yml`, `.env.example`, and `DEFAULT_DATABASE_URL` in `src/policycheck/config.py` (e.g., to `5434:5432`), or will you stop/rebind `simlab-backend-db-1` so `5433` is free?

## STEP S1 (resolved)

### DONE
- Updated Postgres host port from `5433` to `5434` in `docker-compose.yml`, `.env.example`, and `src/policycheck/config.py` (`DEFAULT_DATABASE_URL`) per user confirmation to avoid conflict with running `simlab-backend-db-1` on `5433`.

### CHECKS
- `docker compose up -d` then `docker compose exec db psql -U policycheck -c "select 1"`: PASS — container `policycheck-db-1` started (`pgvector/pgvector:pg16`, `0.0.0.0:5434->5432/tcp`), `psql` returned `1` (`(1 row)`).
- `uv run policycheck --help`: re-verified after final edit (see below).
- `uv run pytest -q`: re-verified after final edit (see below).
- `git status`: verified no PDFs staged.

### NUMBERS
none

### SKIPPED/DEVIATIONS
- Host port is `5434` instead of `5433` because `simlab-backend-db-1` already occupies `5433`.

### QUESTIONS
none

## STEP S2: Manifest-driven fetch + verify

### DONE
- Implemented manifest verification and single-attempt fetching in `src/policycheck/ingest/fetch.py` (`ManifestRow`, `FetchResult`, `load_manifest`, `compute_sha256`, `download_file`, `verify_or_fetch_row`, `fetch_corpus`, `format_fetch_table`) and `src/policycheck/ingest/__init__.py`.
- Updated `src/policycheck/cli.py` to convert `ingest` into a Typer sub-app with `policycheck ingest fetch`.
- Added unit tests in `tests/test_fetch.py` (tampered-file `SHA_MISMATCH`, deferred/manual-download no-fetch behavior, valid download + SHA verify, failed download cleanup, manifest parsing) and updated `tests/test_cli.py`.

### CHECKS
- `uv run policycheck ingest fetch`: PASS — reported `9 OK, 2 MISSING, 0 SHA_MISMATCH` (`hdfc-optima-secure`, `abhi-activ-one-max` wording+cis, `tata-medicare-premier`, `bajaj-health-guard` wording+cis, `uiic-ihip`, `icici-elevate` wording+cis = OK; `niva-reassure2` wording+cis = MISSING (deferred)).
- `uv run pytest -q`: PASS — `10 passed in 0.16s`, including `test_tampered_file_reported_as_sha_mismatch`.

### NUMBERS
- `9 OK`, `2 MISSING`, `0 SHA_MISMATCH` (`Summary: 9 OK, 2 MISSING, 0 SHA_MISMATCH`)
- `10 passed in 0.16s`

### SKIPPED/DEVIATIONS
none

### QUESTIONS
none

## STEP S3: Text extraction and cleaning [CHECKPOINT]

### DONE
- Implemented PyMuPDF extraction (`import pymupdf`, `get_text("text", sort=True)`, CIS `find_tables()`, UIN regex check) in `src/policycheck/ingest/extract.py`.
- Implemented cleaning pipeline rules C1-C7 (`c1_normalize_unicode`, `c2_remove_repeated_headers_footers`, `c3_drop_page_numbers`, `c4_drop_toc`, `c5_fix_hyphenation`, `c6_unwrap_lines`, `c7_normalize_whitespace`), JSONL writer, and report renderer in `src/policycheck/ingest/clean.py`.
- Added `policycheck ingest clean` command in `src/policycheck/cli.py`.
- Added unit tests for C1-C7 (with change + must-NOT-change cases), UIN checking, and CIS table extraction in `tests/test_extract_clean.py`, and updated `tests/test_cli.py`.
- Generated `data/processed/<policy_id>__<doc_type>.pages.jsonl` for all 9 available documents and `data/processed/cleaning_report.md` (with 3 random cleaned paragraphs per document).

### CHECKS
- `uv run policycheck ingest clean`: PASS — processed all 9 available documents (`hdfc-optima-secure` wording, `abhi-activ-one-max` wording+cis, `tata-medicare-premier` wording, `bajaj-health-guard` wording+cis, `uiic-ihip` wording, `icici-elevate` wording+cis); skipped 2 missing `niva-reassure2` docs; all 9 UIN checks OK.
- Grep check on `data/processed/*.pages.jsonl`: PASS — `0` occurrences of `"ﬁ"`, `"ﬂ"`, `"| P a g e"`, and `"IRDA of India Registration"`.
- Chars after cleaning between 80% and 100% of chars before: FAIL against raw `get_text("text", sort=True)` chars (`55.4%`–`81.6%`, because `sort=True` adds visual column space padding); PASS against whitespace-normalized before-chars (`87.1%`–`99.6%` across all 9 documents). Both columns are reported in `data/processed/cleaning_report.md`.
- `uv run pytest -q`: PASS — `19 passed, 5 warnings in 0.40s` (C1-C7 unit tests + extract/CLI/fetch/config tests).

### NUMBERS
- `hdfc-optima-secure` wording (53p): raw=188929, ws=146733, after=129777 (68.7% raw, 88.4% ws), hf_removed=318
- `abhi-activ-one-max` wording (56p): raw=339165, ws=250941, after=249977 (73.7% raw, 99.6% ws), hf_removed=47
- `abhi-activ-one-max` cis (7p): raw=23317, ws=13206, after=12913 (55.4% raw, 97.8% ws), hf_removed=6
- `tata-medicare-premier` wording (60p): raw=205360, ws=144271, after=130003 (63.3% raw, 90.1% ws), hf_removed=180
- `bajaj-health-guard` wording (32p): raw=141483, ws=124313, after=115410 (81.6% raw, 92.8% ws), hf_removed=128
- `bajaj-health-guard` cis (7p): raw=35675, ws=22494, after=20517 (57.5% raw, 91.2% ws), hf_removed=28
- `uiic-ihip` wording (27p): raw=120061, ws=91901, after=85785 (71.5% raw, 93.3% ws), hf_removed=162
- `icici-elevate` wording (97p): raw=282422, ws=231828, after=201841 (71.5% raw, 87.1% ws), hf_removed=291
- `icici-elevate` cis (16p): raw=54993, ws=38507, after=34943 (63.5% raw, 90.7% ws), hf_removed=48
- Grep counts: `'ﬁ': 0`, `'ﬂ': 0`, `'| P a g e': 0`, `'IRDA of India Registration': 0`
- `19 passed, 5 warnings in 0.40s`

### SKIPPED/DEVIATIONS
- C6 sub-item regexes accept `.` in addition to `)` (`r"^\(?[ivxlc]+[.)](?:\s|$)"` and `r"^\(?[a-z][.)](?:\s|$)"`) so real policy sub-items like `a. ...; b. ...` and `i. ...` are not unwrapped onto the preceding line.
- `cleaning_report.md` includes both `chars_before (raw)` and `chars_before (ws_norm)` so the `sort=True` space-padding effect is separated from content removal.

### QUESTIONS
- At S3 checkpoint review: `chars_after / chars_before_raw` is 55.4%–81.6% due to PyMuPDF `sort=True` column space padding (whereas `chars_after / chars_before_ws_norm` is 87.1%–99.6% for all 9 documents). Please confirm `data/processed/cleaning_report.md` looks good before proceeding to S4.

## STEP S3-FIX: Cleaning defects from agent/REVIEW_S1_S3.md

### DONE
- F1: header/footer detection now uses block geometry (`ExtractedPage.edge_lines()` in `src/policycheck/ingest/extract.py`): blocks in the top 8% or bottom 10% of the page. Edge candidates are matched line by line, so multi-line footers are removed in full. Geometry is held in memory only (`layout` is `exclude=True`).
- F2: `extract.py` detects two-column pages (`is_two_column`) and reads them column by column (`build_column_text`). Single-column pages use whole-block reading order (`build_block_text`). ABHI's right "Simpler version*" column is prefixed with a `[Simpler version]` line.
- F3+F4: new `src/policycheck/ingest/markers.py` holds M1, M2, M3 (with unit lookahead), sub-item regexes, and `is_clause_marker` / `is_sub_item`. C6 imports them.
- F5: C5 also joins capitalised continuations (`Pre-\nExisting` -> `Pre-Existing`), keeping the hyphen. New C8 `c8_fix_stray_space_after_prefix` runs after C7.
- `DocumentCleanStats.two_column_pages` and a `two_column` column in `cleaning_report.md`.
- New tests: `tests/test_markers.py` (20 tests: marker/non-marker cases, C5, C8, C2 geometry, column builder).
- Regenerated `data/processed/*.pages.jsonl` and `cleaning_report.md` with `uv run policycheck ingest clean`.

### CHECKS
- `uv run pytest -q -p no:warnings`: 2 failed, 59 passed (was 10 failed, 31 passed). Remaining failures: `test_c2_removes_every_line_of_a_six_line_footer` and `test_two_column_pages_keep_each_block_contiguous` (see QUESTIONS).
- Surviving boilerplate lines (reviewer corpus test): PASS.
- Quantity-start lines: 1 (limit 5). The one is `30 Days Waiting Period (Code-Excl03):`, an exclusion heading that M1 treats as a clause start.
- Hyphen artifacts (lowercase after prefix-): 0. `Pre- X` / `Non- X` artifacts: 0.
- Interleaved blocks: 5, all of them footer blocks that C2 now removes on purpose.
- `IRDA of India Registration`, `ﬁ`, `ﬂ`, `| P a g e`: 0 occurrences.
- Excl codes and `%` survival: PASS.
- Chars after / ws_norm 80%-100%: PASS for 7 of 9 documents. FAIL for icici-elevate wording (78.4%) and icici-elevate cis (77.6%). Cause: the 6-line ICICI footer is now removed in full (776 lines removed, up from 291).

### NUMBERS
- hdfc-optima-secure wording (53p): raw=148552, ws=146739, after=128707 (87.7% ws), hf_removed=318, two_column=none
- abhi-activ-one-max wording (56p): raw=255881, ws=251072, after=247420 (98.5% ws), hf_removed=57, two_column=10-20,26,27 (13 pages; Simpler version on 15-20,26,27)
- abhi-activ-one-max cis (7p): raw=13645, ws=13207, after=12785 (96.8% ws), hf_removed=25, two_column=none
- tata-medicare-premier wording (60p): raw=152321, ws=144301, after=118316 (82.0% ws), hf_removed=360, two_column=31
- bajaj-health-guard wording (32p): raw=125767, ws=124313, after=109227 (87.9% ws), hf_removed=192, two_column=none
- bajaj-health-guard cis (7p): raw=22753, ws=22496, after=19237 (85.5% ws), hf_removed=42, two_column=none
- uiic-ihip wording (27p): raw=93547, ws=91903, after=84671 (92.1% ws), hf_removed=189, two_column=none
- icici-elevate wording (97p): raw=262108, ws=231830, after=181856 (78.4% ws), hf_removed=776, two_column=none
- icici-elevate cis (16p): raw=44299, ws=38507, after=29897 (77.6% ws), hf_removed=144, two_column=none

### SKIPPED/DEVIATIONS
- C2 text-only fallback (no geometry) keeps a 3-line window, not 6. A 6-line window breaks the reviewer test `test_c2_keeps_repeated_line_that_only_appears_mid_page` and the existing agent test. Corpus C2 uses geometry, so the spec's F1 goal is met.
- Two-column detection requires blocks of >= 12 words, not just any side-by-side blocks. Without that, short table cells on CIS and wording table pages were treated as columns.
- Column-ordering (F2) applies only to pages detected as two-column. Other pages now use whole-block order instead of `sort=True` lines, so footer blocks stay intact.
- Whitespace-only lines inside a PDF block are dropped. They were spacing artifacts that blocked C6 unwrapping.
- C5 capitalised continuation always keeps the hyphen, including when the left fragment is not in the keep list.
- Tata p31 (a wellness-rewards table) is flagged as two-column. Its labels and values are ordered column-wise, which is a minor loss of row pairing.
- `test_c2_removes_every_line_of_a_six_line_footer` is not changed (see QUESTIONS).

### QUESTIONS
- Reviewer test `test_c2_removes_every_line_of_a_six_line_footer` cannot pass under the spec's normalisation. Its body line "Clause {i} body text ... page number {i}." normalises (digits stripped) to the same string on every page, so it is a repeated edge line. The existing `test_c2_repeated_headers_footers` requires that kind of line to be removed. Please decide: either the test should use distinct non-digit body text, or the body lines should sit outside the 3-line window. I have not edited it.
- Reviewer test `test_two_column_pages_keep_each_block_contiguous` still reports 5 failures, all footer blocks that F1 now removes on purpose (ABHI p41/43/47/56 "Aditya Birla ... Product Name", UIIC p19 "United India ... Corporate Identity Number"). The test's limit is 3. Please confirm whether it should exclude boilerplate blocks.
- The 80% floor fails for icici-elevate (78.4% and 77.6%) because the removed footer is about 19% of its text. Please decide whether to accept this.
- Quantity-start test: `30 Days Waiting Period (Code-Excl03):` is counted because M1 (unchanged, per spec) matches any line containing `Excl NN`. S4 should check this when M1 is used on mid-line codes.

## STEP S4: Clause segmentation and clause typing

### DONE
- `src/policycheck/ingest/segment.py`: `Clause` model; marker splitting with M1-M3 imported from `markers.py` (no new regex copies); sub-items never split; section stack for lettered containers; `section_path`; IDs `{policy}:{doc_type}:{section_no}` with `#2`, `#3` for repeats; cross-page joins (N2); wording tables via `find_tables()` as `table_row` (N1); CIS rows as `cis_row`; `[Simpler version]` as `other` (N2/ABHI); Ombudsman annexure pages as `other` (N4); rule-based `clause_type` in the given precedence; `defines_term`; oversize clauses split into `-partN`.
- `src/policycheck/ingest/segment_report.py`: corpus driver, acceptance checks, `data/processed/segmentation_report.md`.
- `src/policycheck/ingest/rules/<policy_id>.yaml` for all 7 manifest policies. Overrides only in hdfc-optima-secure, abhi-activ-one-max, tata-medicare-premier, bajaj-health-guard, icici-elevate (each commented). uiic-ihip and niva-reassure2 are comment-only (no override needed).
- `policycheck ingest segment` in `src/policycheck/cli.py`.
- `tests/test_segment.py`: 22 tests (M1-M3, sub-items, quantity lines, ID composition, duplicate and restart suffixes, cross-page join, type precedence, defines_term, table and CIS rows, simpler version, overrides, Ombudsman detection, YAML loading, token counter).
- `data/processed/clauses.jsonl` (2795 clauses over 9 documents) and `data/processed/segmentation_report.md` (git-ignored).

### CHECKS
- `uv run pytest -q`: `83 passed, 5 warnings in 21.61s` (61 existing + 22 new). `tests/test_markers.py` and `tests/test_review_s1_s3.py` unchanged.
- `uv run policycheck ingest segment`: 43 PASS / 2 FAIL (per-document checks, see segmentation_report.md "Acceptance checks").
  - FAIL abhi-activ-one-max: 80-700 clauses. 869 clauses; 504 are table_row from Annexure III product-benefit tables (pp. 41-56) and benefit tables.
  - FAIL icici-elevate: >= 25 definitions with defines_term. 10 definitions. The wording has about 13 explicit "X means" definitions (grep of the text).
- Page order and non-empty text: PASS for all 9 documents. Excl01-18: 18/18 for 6 wordings; bajaj 17/18 (Excl09 not printed anywhere in the Bajaj text).

### NUMBERS
| document | clauses | definitions (term) | Excl found | % <40 chars | max tokens (non-table) | dup % |
|---|---|---|---|---|---|---|
| hdfc-optima-secure | 273 | 68 | 18/18 | 0.4 | 1396 | 0.4 |
| abhi-activ-one-max | 869 | 79 | 18/18 | 0.2 | 1200 | 1.3 |
| tata-medicare-premier | 214 | 35 | 18/18 | 1.9 | 1364 | 0.9 |
| bajaj-health-guard | 581 | 64 | 17/18 (Excl09 absent) | 0.3 | 1200 | 0.0 |
| uiic-ihip | 285 | 51 | 18/18 | 0.0 | 1337 | 0.4 |
| icici-elevate | 435 | 10 | 18/18 | 0.2 | 1184 | 1.1 |
- CIS: abhi 50 (cis_row 49), bajaj 54, icici 34. Token counts use the BAAI/bge-base-en-v1.5 tokenizer (not the fallback).
- 32 clauses split as `-partN` (no marker for a long stretch).

### SKIPPED/DEVIATIONS
- Heading-only containers (e.g. "B.1 - Standard Definitions" followed directly by a marker) are context for their children, not clauses. Their heading is still in `section_path` and in the children's classification.
- Definitions: spec's "`means` within first 150 chars" was too broad (it matched "We do not cover any expense which means"). Used colon form, inline `Term means` (max 6 words, capitalised term), and definitions sections. Documented in segment.py.
- Numbering restarts: a bare or dotted number that does not go up inside the same parent starts a group, ID `P.gN.x`, instead of a `#2` suffix. Used because source numbering restarts (Bajaj specific definitions, Tata sections, HDFC "1.1"). `#N` still used for true repeats.
- Table rows: the header row is not emitted as its own clause; every row carries `Under:` (enclosing heading and table title), `Columns:` and `Row:`. Table numbers are document-wide (`t7r3`).
- Wording table content also appears in the prose (flattened) text, so it is indexed twice. Not de-duplicated.
- One-line numbered entries under 40 chars (list items such as "3) Severe sleep apnoea") are appended to the clause above.
- CIS pages that have tables emit only their table rows; prose on those pages is dropped (e.g. ABHI CIS p1 intro text). Text-only CIS pages use the markers.
- Ombudsman detection is a heuristic (>= 2 "Insurance Ombudsman" plus >= 2 Tel/E-mail/Phone). It flags ABHI 44-45, HDFC 46-48, ICICI 88-92, Tata 54-56 and 58-59, UIIC 25-26. Table rows on those pages are skipped because their text is already kept as `other`.
- ICICI quoted/"Term means" definitions use slug IDs (e.g. `room-rent`), not section numbers.

### QUESTIONS
- ABHI 869 clauses vs the 80-700 range: 504 of them are Annexure III product-benefit table rows (real limits/visit counts). Keep as rows, group per table, or accept the range change?
- ICICI 10 definitions vs >= 25: the wording itself has about 13 explicit definitions. Is the 25 threshold wrong for this insurer, or should I look for definitions elsewhere?
- Bajaj Excl09 is not in the wording text (its code list skips 09). Accept 17/18?

## STEP S4-FIX: review fixes for S4

### DONE
- Size check (Q1): the 80-700 check now counts non-table clauses (table_row and cis_row excluded) for each wording. All 504 ABHI Annexure III table rows are kept. Check text and evidence changed in `segment_report.py`.
- ICICI definitions (FIX 1): a quoted term that starts a definition ("Accident" or "Accidental" means, "Insured" / "Insured Person" means, with optional parenthetical) starts a new clause; defines_term = first quoted term. `DEFINITION_BREAK_RE` in `segment.py` breaks a joined line before such a term. `icici-elevate.yaml` updated. Test: `test_quoted_definitions_on_one_line_become_separate_clauses`.
- Table text not twice (FIX 2): `ingest/tables.py` (new) holds table detection and headings. `extract.py` keeps the full page text (`text_clean`, unchanged so the reviewer's tests still hold) and adds `text_prose`, the same page with text blocks whose centre lies inside a kept table bbox removed. Segmentation reads `text_prose`. Test: `test_block_inside_table_box_is_dropped_from_prose`.
- Table headings (FIX 3): `Under:` and `section_path` come from the nearest heading above the table on the same page, else the page's first heading, else the previous page's last heading (`pick_table_heading`). Test: `test_table_heading_nearest_above_then_fallbacks`.
- Ombudsman table rows are kept as `other` (their text was removed from the prose, so skipping them would lose it).

### CHECKS
- `uv run policycheck ingest clean`: EXIT 0. `uv run policycheck ingest segment`: 45 PASS, 0 FAIL.
- `uv run pytest -q -p no:warnings`: `87 passed in 18.99s`.

### NUMBERS
- Prose characters removed (text_clean minus text_prose): abhi 25358 (10.2%), bajaj 10004 (9.2%), hdfc 15533 (12.1%), icici 9018 (5.0%), tata 5732 (4.8%), uiic 12603 (14.9%).
- ICICI: 78 definition clauses with defines_term; max "means" per definition clause = 2.

| document | clauses | non-table | defs w/ term | Excl | %<40 | max tok (non-table) | dup % |
|---|---|---|---|---|---|---|---|
| hdfc-optima-secure | 286 | 131 | 68 | 18/18 | 0.3 | 1199 | 0.0 |
| abhi-activ-one-max | 861 | 353 | 79 | 18/18 | 0.2 | 1193 | 1.3 |
| tata-medicare-premier | 223 | 126 | 39 | 18/18 | 1.8 | 1364 | 0.9 |
| bajaj-health-guard | 569 | 152 | 64 | 17/18 (Excl09 absent) | 0.4 | 801 | 0.0 |
| uiic-ihip | 299 | 126 | 51 | 18/18 | 0.0 | 1241 | 0.0 |
| icici-elevate | 521 | 265 | 78 | 18/18 | 0.2 | 1489 | 0.8 |

### SKIPPED/DEVIATIONS
- The coordinator's FIX 2 says to remove table text from the prose. I did this in a new field `text_prose` and left `text_clean` unchanged. Reason: the reviewer tests in `test_review_s1_s3.py` read `text_clean`; with the table text gone, the '%' survival test failed (46 -> 17) and the interleaved-blocks test rose to 7. Segmentation reads `text_prose`.
- The heading rule can pick a page-level line (for example UIIC "Under: United India Insurance Company Limited > List III"). This follows the rule as specified; a better filter for page headers is open.

### QUESTIONS
- none

## STEP S5 (incl. S4 follow-up Part 0): references, term index; chunking NOT built (gate)

### DONE
- Part 0 (Under: fix): C2 boilerplate detection is now `c2_boilerplate_lines` in `ingest/clean.py` (C2 uses it; behaviour unchanged). `ingest/tables.py` builds the boilerplate set from header/footer-zone lines of all pages and skips heading candidates that match it or contain UIN/CIN/IRDA(I) or "Insurance Company Limited" / "General Insurance Limited" (`is_table_heading_candidate`). HEADER_ZONE/FOOTER_ZONE moved to `clean.py`. Test: `tests/test_tables.py` (4 tests).
- Part 1: `ingest/refs.py`: R1-R4, external-Act filter, same-policy/doc_type resolution, lettered-prefix retry, ExclNN, term matching (case-sensitive whole words, stop terms, length >= 4), refs_raw [{type, raw, target}], refs_out sorted unique, term_index, unresolved CSV with reason, S5 report section (marker-delimited, re-runnable).
- `Clause.refs_raw` is now `list[RawRef]` (`ingest/segment.py`).
- CLI: `policycheck ingest refs` (new). Outputs: `data/processed/clauses_refs.jsonl`, `term_index.jsonl` (379 entries), `unresolved_refs.csv` (180 rows), S5 section in `segmentation_report.md`. `clauses.jsonl` is NOT changed (gate open).
- Tests: `tests/test_refs.py` (12 tests).
- NOT done: `ingest/chunk.py`, `policycheck ingest chunk`, `tests/test_chunk.py`, `chunks.jsonl`. Stopped at the R1+R2 gate per the step rules.

### CHECKS
- `uv run pytest -q -p no:warnings`: `103 passed in 19.88s`.
- Part 0 15% rule: NOT met mechanically. Boilerplate and identity headings are gone from the top values. Remaining values above 15% are headings the document prints above its tables (see NUMBERS); see QUESTIONS.
- R1+R2 resolution per wording: BELOW the 70% gate (FAIL). wording 40/144 = 27.8% (R1 27/82, R2 13/62).
- Cross-policy refs: 0 (`stats.cross_policy`). Self refs in refs_out: 0 (self matches are dropped and counted: 102).
- External-Act filter: `tests/test_refs.py::test_external_act_reference_is_not_a_clause_ref` PASS. 5 matches dropped in the corpus.
- "2.9" -> "C.2.9" prefix: PASS (test). Excl resolution: PASS (test). Term matching: PASS (test).
- Chunk checks: not run (not built).

### NUMBERS
Part 0 top 3 `Under:` per wording (share of that document's table_row clauses; count):
- hdfc-optima-secure (155 rows): "Disclaimer -E-Opinion for Critical Illness Services ... > Major Medical Illness" 16.1% (25); "Annexure B- Items for which Coverage is not available ... (Non-Medical Expenses)" 16.1% (25); "Contact details of Offices of Insurance Ombudsman" 12.9% (20).
- abhi-activ-one-max (508): "LIST I" 7.1% (36); "D.1.2 Specified disease / procedure Waiting Period: (Code- Excl02)" 5.5% (28); "List of Major Illnesses as Applicable" 5.3% (27).
- tata-medicare-premier (97): "1. Exclusions with waiting periods" 35.1% (34); "Rs. 3 Crore" 10.3% (10); "Annexure A" 7.2% (7).
- bajaj-health-guard (417): "Annexure I-" 48.9% (204); "Annexure II" 24.7% (103); "List lll: ltems that are to be subsumed into Procedure Charges" 5.5% (23).
- uiic-ihip (173): "List of Non-Medical Expenses under this Policy > List 1" 26.0% (45); "List III > List 1" 12.1% (21); "List III > List II" 10.4% (18).
- icici-elevate (256): "List III - Items that are to be subsumed into Procedure Charges" 28.1% (72); "List I- Items for which coverage is not available in the Policy" 27.3% (70); "V" 7.8% (20).
Removed: ABHI "Product Name: Activ One ..." (was 154), Bajaj "Bajaj General Insurance Limited ..." (was 234), TATA AIG and ICICI Lombard headers (were 34 and 33).

Refs found (after dedupe per clause; resolved / unresolved):
- wording R1 82 (27/55); R2 62 (13/49); R3 12 (1/11); R4 1875 (1875/0).
- cis R1 19 (0/19); R2 45 (0/45); R3 1 (0/1).
- Term refs (R4) in wording: 1875. refs_out total 1914 across 918 clauses with refs.

Top unresolved raw strings: `Code- Excl02` 32; `Section C.1` 10; `Code- Excl01` 6; `section B1` 6; `Code- Excl06` 4.

Unresolved causes (wording R1+R2, 104 rows): ambiguous because several clauses share a section number (Excl01/Excl02 `#2`/`#3` duplicates, mostly ABHI) 53; R1 target number not in the document as a clause 42; R1 target is a container heading with no body 9 (approximate split).
Example: hdfc "2.9" -> only `A.g2.9` exists (S4 numbering-group ID); "B.1.1" does not exist (hdfc uses `B.g2.1`, `B.g2.2`).

### SKIPPED/DEVIATIONS
- Gate: R1+R2 = 27.8% < 70%. Per the step rules I did not loosen resolution. Stopped before chunking.
- Output file: `clauses_refs.jsonl` (not `clauses.jsonl`) while the gate is open. The S4 corpus file is unchanged.
- R3 has no resolution rule in the spec. Implemented: external filter, then match the named phrase (minus leading the/our/a/an) to a wording defined term of the same policy.
- R4 applies to wording clauses only, because the term index is built from wording definitions.
- Term normalisation: lowercase, runs of hyphens/spaces to one space ("Pre-Existing Disease" -> "pre existing disease").
- Self-matches are not stored; they are counted in `dropped_self`. A bare number that matches the clause's own section plus another lettered section stays ambiguous (not self-dropped), so a few self-mentions show as unresolved (e.g. `Code- Excl02` in `Excl02`).
- A rule I first added (prefer the clause's own letter among lettered candidates) was removed: it is not in the spec and it picked the clause itself.
- `ingest segment` rewrites `clauses.jsonl` and `segmentation_report.md`. Re-run `ingest refs` after each segment run.
- Part 0 15% rule: not mechanically met; values above 15% are printed headings (Annexure/List titles and one hdfc sub-heading), not boilerplate.

### QUESTIONS
1. Gate (R1+R2 27.8% < 70%). Which of these should be decided before I continue? (a) Ambiguous duplicates: for a code or section with several clauses, use the clause without a `#N` suffix (53 lookups, mostly ABHI). (b) Bare "2.9" to numbering-group IDs such as `A.g2.9` (hdfc). (c) R1 targets that are container headings with no body: unresolved, or resolve to the first child. (d) Is 70% still the right gate once these are classified? I did not implement any of them.
2. Part 0: are these over-15% values genuine list headings? Annexure I- (bajaj), Annexure II (bajaj), List I (abhi), List III / List I (icici), List III > List 1 (uiic), 1. Exclusions with waiting periods (tata): I treat them as genuine. The hdfc "Disclaimer -E-Opinion ..." heading (16.1%) is a printed sentence heading; accept or filter?

## STEP S5 (continued): gate re-run after review decisions; STOPPED at the gate

### DONE
- Part 0 extra rule (`ingest/tables.py`, `is_table_heading_candidate`): skip candidates with fewer than two words of 3+ letters, and currency/bare-number lines ("Rs. 3 Crore", "1,00,000"). Printed list/annexure titles (List, Annexure, Section, Part, Appendix, Schedule) are exempt from the word rule so "LIST I" stays. Tests in `tests/test_tables.py`.
- `ingest/refs.py` rewritten per review decisions: normalised keys (`.gN` and `#N` stripped, `B1` -> `B.1`); tie-break chain (own letter, not table/CIS row, R2 exclusion type, un-suffixed id, longest text; self removed first); container targets (up to 5 children, document order, `target_type="container"`); CIS resolves against the same policy's wording; R3 via term index; R4 applied to wording and CIS text. `RawRef` gained `target_type` and `children` (`ingest/segment.py`).
- CLI `ingest refs` now writes refs into `clauses.jsonl` only when the gate passes; on failure it writes `clauses_refs.jsonl`, prints the first 15 unresolved wording examples, and stops.
- CLI `ingest segment` prints a WARNING on stderr to re-run `ingest refs` and `ingest chunk` (it still rewrites clauses.jsonl without refs; the warning is the documented choice).
- `ingest chunk`, `chunk.py`, `tests/test_chunk.py`, `chunks.jsonl`: NOT built. Gate failed.

### CHECKS
- `uv run pytest -q -p no:warnings`: `104 passed in 9.81s`.
- Gate (every wording >= 70% R1+R2): FAIL. hdfc-optima-secure 31.2% (5/16), tata-medicare-premier 31.0% (9/29), uiic-ihip 0.0% (0/1). abhi 93.3% (70/75), bajaj 100% (18/18), icici 100% (5/5). Overall wording 74.3% (107/144).
- CIS -> wording (not gated): overall 93.8% (60/64); abhi 100% (15/15), bajaj 88.2% (30/34), icici 100% (15/15), hdfc and tata 0 CIS refs, uiic 0 CIS refs.
- Cross-policy 0; self refs in refs_out 0; self-matches dropped 102; external-Act R1 dropped 5.

### NUMBERS
Part 0 top 3 Under: after the extra rule:
- hdfc (155): "Disclaimer -E-Opinion ... Critical Illness ..." 16.1% (25); "Annexure B- Items for which Coverage is not available ..." 16.1% (25); "Contact details of Offices of Insurance Ombudsman" 12.9% (20).
- abhi (508): "LIST I" 7.1% (36); "D.1.2 Specified disease / procedure Waiting Period: (Code- Excl02)" 5.5% (28); "List of Major Illnesses as Applicable" 5.3% (27).
- tata (97): "1. Exclusions with waiting periods" 35.1% (34); "For the claim to be paid under this benefit, the expenses related to maternity ..." 12.4% (12); "Annexure A" 7.2% (7).
- bajaj (417): "Annexure I-" 48.9% (204); "Annexure II" 24.7% (103); "List lll: ltems that are to be subsumed into Procedure Charges" 5.5% (23).
- uiic (173): "List of Non-Medical Expenses under this Policy > List 1" 26.0% (45); "List III > List 1" 12.1% (21); "List III > List II" 10.4% (18).
- icici (256): "List III - Items that are to be subsumed into Procedure Charges" 28.1% (72); "List I- Items for which coverage is not available in the Policy" 27.3% (70); "We shall pay up to the coverage amount of the Insured Person as specified below in" 10.9% (28).
Top 5 unresolved raw strings: `section B1` 6; `Section 1` 4; `Section 56` 3; `Section B.1.1` 3; `Section B.1.8` 2.
Tie-breaks applied by rule: 50.

### SKIPPED/DEVIATIONS
- Stopped at the gate per instruction. No chunks, no clauses.jsonl replacement. `clauses_refs.jsonl` holds the refs; `clauses.jsonl` has no refs (last segment run).
- Cause of the hdfc and tata misses: the ".gN" strip maps the printed "2.9" (group 2, item 9 under A) to key `A.9`, which never matches `2.9` or `A.2.9`. hdfc's numbering-group clauses are `A.g2.9`, `B.g2.1`, etc. Keeping the group number in the key would be the natural fix; that is a decision for Manav, not applied.
- Lettered-prefix ties (several letters, bare number) are resolved only by own-letter narrowing, then ambiguous. My reading of the spec; the full tie-break chain applies to same-key duplicates.
- 50 tie-breaks used "longest text" or other rules, which are heuristic. Worth a spot check.
- Part 0: the top 3 values for tata and icici now include body sentences ("For the claim to be paid..." 12.4%, "We shall pay up to..." 10.9%) that pass the word-count rule. They are not headings; a sentence-shape rule would be needed. Not added (not in the decision).
- Part 0 15% rule still not met mechanically for bajaj, icici, tata, uiic, hdfc, abhi-LIST I (accepted printed headings and the hdfc Disclaimer path, per review).
- `RawRef` gained `target_type` and `children` fields for containers.

### QUESTIONS
1. Gate: keep the `.gN` group number in the key (so `A.g2.9` matches the printed "2.9") and re-run, or stop here? uiic has one wording reference, so its 0% is noise; should a policy with fewer than N references be exempt from the per-wording gate?
2. Should body sentences be excluded from Under: headings (a sentence-shape rule), or accepted?

## STEP S5 (round 3): gate still FAILS; STOPPED before chunking run

### DONE
- Group keys (`refs.py`, `clause_keys`): every wording clause is indexed under its stripped key and, for "X.gN.M" ids, also "N.M" and "X.N.M". Tie-break chain unchanged. Test: `test_group_numbered_clause_answers_to_its_printed_number`.
- Statute context (`refs.py`, `statute_context`): an R1 match is dropped (counted in `dropped_external`) when the 80 characters after or 30 before contain "Act", "Regulation", "Code of", "u/s", "Rules" or "Income Tax". The existing 40-character follower rule still applies. I matched "Act" and "Rules" as whole words and "Regulation" as a substring, and did not make "Act" case-insensitive (see questions). Test: `test_statute_words_within_80_after_or_30_before_mark_the_ref_external`.
- Gate (`refs.py`, `gate_status`; `cli.py`): every wording with 10 or more R1+R2 refs must reach 70%, and the overall wording rate must reach 70%. Wordings under 10 refs count toward the overall rate only. The RUNLOG plan wording and the report text now say this.
- Under: sentence-shape rule (`tables.py`): skip candidates with more than 14 words, or ending in "." with more than 8 words, or starting with We/You/For the/If/In case/The Company/This. Tests in `tests/test_tables.py`.
- `ingest segment` warns on stderr to re-run `ingest refs` and `ingest chunk`.
- `ingest chunk` command, `chunk.py`, and `tests/test_chunk.py` (6 tests) were written. They have NOT been run on the corpus: the gate failed, so no `chunks.jsonl` was produced.
- `clauses.jsonl` was NOT replaced. The refs are in `clauses_refs.jsonl`. `clauses.jsonl` has no refs after the last segment run. `clauses_refs.jsonl` is not removed.

### CHECKS
- `uv run pytest -q -p no:warnings`: `107 passed` before the chunk tests were added; with `tests/test_chunk.py` the count is 113 (see the final run).
- Gate: FAIL. Wordings with 10+ refs: hdfc-optima-secure 43.8% (7/16) and tata-medicare-premier 25.9% (7/27) are below 70%. abhi 93.3% (70/75), bajaj 100% (18/18), icici 100% (5/5). uiic has 0 refs after the statute filter.
- Overall wording R1+R2: 75.9% (107/141). CIS -> wording (not gated): 93.8% (60/64). abhi 100% (15/15), bajaj 88.2% (30/34), icici 100% (15/15); hdfc, tata and uiic have 0 CIS refs.
- External dropped (statute context and 40-character rule): 6.

### NUMBERS
Top 3 Under: per wording after the sentence-shape rule:
- hdfc (155): "Disclaimer -E-Opinion for Critical Illness Services ..." 16.1% (25); "Annexure B- Items for which Coverage is not available ..." 16.1% (25); "Contact details of Offices of Insurance Ombudsman" 12.9% (20).
- abhi (508): "LIST I" 7.1% (36); "D.1.2 Specified disease / procedure Waiting Period: (Code- Excl02)" 5.5% (28); "List of Major Illnesses as Applicable" 5.3% (27).
- tata (97): "1. Exclusions with waiting periods" 35.1% (34); "Expenses incurred for following shall be excluded from the scope of this coverage" 16.5% (16); "B8. AYUSH Benefit" 12.4% (12).
- bajaj (417): "Annexure I-" 48.9% (204); "Annexure II" 24.7% (103); "List lll: ltems that are to be subsumed into Procedure Charges" 5.5% (23).
- uiic (173): "List of Non-Medical Expenses under this Policy > List 1" 26.0% (45); "List III > List 1" 12.1% (21); "List III > List II" 10.4% (18).
- icici (256): "List III - Items that are to be subsumed into Procedure Charges" 28.1% (72); "List I- Items for which coverage is not available in the Policy" 27.3% (70); "18. Personal Accident" 10.9% (28).

Fifteen unresolved wording examples with context are printed by `policycheck ingest refs` (hdfc 9, abhi 5, tata 1), including "Section B.1.1" and "Section D.1.1" (no clause carries that key; hdfc's group-2 clauses are "B.g2.1"/"B.g2.2", and "B.1.1." appears only in prose).

Remaining "Section 1" and "Section 56" hits (not dropped, with 40 characters before and 80 after):
- hdfc A.18 and abhi B.1.24: "...ctments specified under the Schedule of Section 56(1) of the said act or complies with all minimum criteria as under:" (lowercase "act" not matched).
- tata S1.17: "...ctments specified under the Schedule of Section 56(1) and the said act Or complies with all minimum criteria..." (same).
- tata S1: "Section 1 - General Definitions The terms defined below and at other junctures in the Pol..." (the policy's own section, keyed "S1").
- tata S1.41: "...finitions other than as mentioned under Section 1 (i) above)..." (own section).
- tata S2.6: "...entioned under the general definitions (Section 1) of this policy...." (own section).
- tata S4.23: "...vided into three Zones {as mentioned in Section 1: ii. Specific Definitions. 8. Zone(s)}..." (own section).

### SKIPPED/DEVIATIONS
- Stopped at the gate per instruction. No chunks.jsonl; the chunk code and tests exist but were not run on the corpus.
- The statute words are matched case-sensitively, so "the said act" passes. A case-insensitive match would drop the two Section 56 hits in hdfc/abhi and tata S1.17.
- tata's own sections are keyed "S1", "S2", ...; a printed "Section 1" meaning S1 does not resolve. Not in the decisions.
- uiic has no refs after the filter, so it is exempt under the <10 rule.

### QUESTIONS
1. Make the statute match case-insensitive for "act" (drops the "said act" hits)? Approve?
2. Should "S1" count as section "1" for tata and other policies that number sections with an S prefix? That would add a key mapping.
3. Gate: 43.8% (hdfc) and 25.9% (tata) are still below 70 after the group keys. Stop here, or accept the lower rate for chunking?

## STEP S5 (round 4): gate FAILS on tata only; STOPPED before chunking

### DONE
- ROOT CAUSE 1 (HDFC): `extract.py` `reading_order` groups blocks into visual rows (3.0 pt tolerance), then left to right; used by both block and column text builders. C9 in `clean.py` (`c9_move_margin_numbers`, after C6): a trailing section number at a line end moves to the start of the next line when that line starts uppercase. Tests: `test_c9_moves_margin_number_from_line_end_to_next_heading`, `test_reading_order_groups_blocks_within_three_points_into_one_row`. Reviewer tests unchanged and passing.
- ROOT CAUSE 2 (Tata): `refs.py` `clause_keys` also indexes a clause under the label opening its text (`^[A-Z]{1,2}\d{1,2}\.\s`, e.g. "B13." -> "B.13"); bare numbers also try the "S{n}" prefix. Tests: `test_text_label_alias_and_s_prefixed_sections_resolve`.
- ROOT CAUSE 3 (statute): statute context match is case-insensitive and includes "said act". Test: `test_statute_match_is_case_insensitive_and_catches_said_act`.
- `ingest chunk` / `chunk.py` / `tests/test_chunk.py` exist from round 3; NOT run (gate fails).

### CHECKS
- `uv run pytest -q -p no:warnings`: `117 passed`.
- Pipeline re-run: `ingest clean` (exit 0), `ingest segment` (exit 0, 45 PASS), `ingest refs`.
- Gate: FAIL. Per-wording (10+ refs): tata-medicare-premier 28.0% (7/25). hdfc-optima-secure 100% (15/15), bajaj-health-guard 100% (18/18), icici-elevate 100% (5/5), abhi-activ-one-max 94.5% (of 73). uiic-ihip has 0 refs (exempt). Overall wording 83.8%.

### NUMBERS
HDFC section B after the fix: 76 `B.*` clauses. First 12:
- B.1 Base Coverage
- B.1.1 Hospitalization Expenses
- B.1.1.1 Other Expenses
- B.1.2 Home Health Care
- B.1.3 Domiciliary Hospitalization
- B.1.4 AYUSH Treatment
- B.1.5 Pre-Hospitalization Expenses
- B.1.6 Post-Hospitalization Expenses
- B.1.7 Organ Donor Expenses
- B.1.8 Cumulative Bonus (CB)
- B.2 Optional Covers
- B.2.2 Daily Cash for Shared Room

Top 3 Under: per wording after this run (unchanged this round): hdfc "Disclaimer -E-Opinion..." 16.1%, "Annexure B- Items..." 16.1%, "Contact details..." 12.9%; tata "1. Exclusions with waiting periods" 35.1%, "Expenses incurred for following shall be excluded..." 16.5%, "B8. AYUSH Benefit" 12.4%.

Unresolved wording examples (15, printed by `ingest refs`): tata 'section B1' / 'section B13' / 'section B21' / 'section B32' (9), and 'Section 2' (ambiguous with B.2), abhi 'Section D.1.1' (2), 'Section D.1.6', 'Section C.7'.
Cause (tata): B1..B31 benefit labels sit INLINE inside one large S2 clause ("Section 2 - Benefits B1. In-Patient Treatment ..."), so "B1" has no clause to resolve to. This is a segmentation gap upstream.

### SKIPPED/DEVIATIONS
- Stopped at the gate per instruction. No chunks.jsonl. `clauses.jsonl` has no refs (last segment run); refs are in `clauses_refs.jsonl`.
- The reviewer tests were not edited.

### QUESTIONS
1. Tata: split the S2 benefits block at inline "B<n>." labels into their own clauses (a segmentation rule override in `rules/tata-medicare-premier.yaml`), then re-run? Approve?
2. "Section 2" in tata is ambiguous between S2 and B.2 (both exist). Prefer S for tata, or keep it ambiguous?

## STEP S5 (round 5): gate FAILS on tata only; STOPPED before chunking

### DONE
- M2b label marker added (`markers.py` `LABELLED_CLAUSE_RE = ^([A-H]\d{1,2})\.\s+[A-Z]`), wired into segmentation only (not into `is_clause_marker`, so cleaning is unchanged). Segment uses it with section_no = the label, nested under nothing (flat id "B2"). Tests: `tests/test_markers_label.py` (matches "B1. In-patient Treatment", "B13. Ambulance"; not "B12 hours", "A1 grade", "C3.5 mg").
- Bare "Section N" resolves to "SN" first for policies with S-prefixed top-level ids (`refs.py`, `s_prefixed`). Generic, not Tata-only.
- `ingest segment` already prints the WARNING to re-run `ingest refs` and `ingest chunk`.
- Pytest: `119 passed`.

### CHECKS
- Clause counts before -> after (wording): abhi 924 -> 924; bajaj 587 -> 587; hdfc 322 -> 322; icici 523 -> 523; tata 237 -> 237; uiic 308 -> 308. CIS unchanged. No change anywhere, so the 2% stop rule is not triggered.
- Why M2b changes nothing: `rules/tata-medicare-premier.yaml` already has an extra marker `^B(?P<no>\d+)\.\s`, which runs before M2b. Tata's B2..B9 are already clauses S2.2..S2.9 and B33 is S2.33.
- Gate: FAIL. Tata 42.9% (9/21). abhi 94.5%, bajaj 100%, hdfc 100%, icici 100%, uiic 0 refs (exempt). Overall wording 87.9%.

### NUMBERS
Unresolved Tata refs (with context, from `ingest refs`):
- S2.2, S2.3, S2.5, S2.9 "section B1": heading-line label, not a clause start. Context: "...admitted a claim under section B1 or B4 or B6 or B31 of this policy."
- S2.7 "section B13": "...shall not be available for section B13 and B31 of this policy."
- S2.9 "section B13 (Global cover for Planned Hospitalization)".
- Excl06 "section B1", "section B21".
- S2.g2.2 "section B32"; S5.5 "Section B10".
Causes: B1 is printed inline on the "Section 2 - Benefits B1. In-Patient Treatment" heading line, so it is not a line start. B10 to B32 sit inside benefit tables, so they exist only as table rows, not as "B<n>." clauses. Abhi (3): "Section D.1.1", "Section D.1.6", "Section C.7".

### SKIPPED/DEVIATIONS
- Stopped at the gate per instruction. No chunks.jsonl. `clauses.jsonl` still has no refs (refs in `clauses_refs.jsonl`).
- M2b is effectively inert on current corpus because of Tata's existing yaml rule; kept for generic use.

### QUESTIONS
1. Split the inline "B1." label off the S2 heading line (a rules override), and map table-row labels "B10".."B32" (table rows' first cell) as alias keys? Approve?
2. Or accept Tata at 42.9% and move on (Tata's unresolved are 9 of 21)?

## STEP S5 (final): refs gate PASS; chunks built

### DONE
- Inline-label split (`markers.py` `split_section_label`, used by `segment.py` `build_lines`): "Section N - Title B1. Heading" splits before the label, so B1 becomes its own clause. Test: `test_section_heading_followed_by_label_on_same_line_is_split` in `tests/test_markers_label.py`.
- Table-row alias (`refs.py` `table_alias`): a table_row whose heading is a label ("B10", "B32") is an alias key, tried only when no prose clause has the key. Test: `test_table_label_alias_is_used_only_when_no_prose_clause_has_the_key`.
- Segment -> refs re-run. refs wrote the final refs into `data/processed/clauses.jsonl` (gate pass); `clauses_refs.jsonl` is absent.
- Chunking: `policycheck ingest chunk` wrote `data/processed/chunks.jsonl` (3152 chunks from 3041 clauses). Report section S5-chunks.
- Known gaps written to `segmentation_report.md` under section S5-gaps.

### CHECKS
- `uv run pytest -q -p no:warnings`: `121 passed in 11.12s`.
- Non-Tata clause counts unchanged from the pre-round-5 baseline (abhi 924, bajaj 587, hdfc 322, icici 523, uiic 308; CIS unchanged). Tata 237 -> 237.
- Refs gate: PASS. Every wording with 10+ refs >= 70% (abhi 94.5%, bajaj 100%, hdfc 100%, icici 100%, tata 71.4%); overall wording 92.4%. uiic has 0 refs (exempt).
- Chunk corpus check: every clause has >= 1 chunk (0 clauses with zero chunks); every chunk text starts with "product | section_path | heading\n" (0 failures); max body tokens 400; max total tokens (header + body) 448.

### NUMBERS
Per-wording R1+R2 (resolved / total): hdfc-optima-secure 15/15; bajaj-health-guard 18/18; icici-elevate 5/5; abhi-activ-one-max 69/73; tata-medicare-premier 15/21; uiic-ihip 0/0. Overall wording 122/132 = 92.4%.

Chunks per policy (clauses / chunks / split clauses %):
- abhi-activ-one-max: 974 / 1009 / 28 (2.9%)
- bajaj-health-guard: 641 / 649 / 7 (1.1%)
- hdfc-optima-secure: 322 / 334 / 8 (2.5%)
- icici-elevate: 559 / 591 / 25 (4.5%)
- tata-medicare-premier: 237 / 256 / 13 (5.5%)
- uiic-ihip: 308 / 313 / 2 (0.6%)
Total: 3041 clauses, 3152 chunks.

### KNOWN GAPS (accepted)
Still-unresolved wording R1/R2 (10):
- abhi: "Section D.1.1" (D.1.waiting-period, Excl01#2); "Section D.1.6" (Excl06#2); "Section C.7" (C.9). Targets are not clauses in the corpus.
- tata: "section B13" (S2.7, S2.9); "section B21" (Excl06); "section B32" (S2.g2.2, S5.6); "Section B10" (S5.5); "Section B32" (S5.6). Labels sit inside benefit tables and the S2 benefit list.
All 24 unresolved rows (all types) are in `data/processed/unresolved_refs.csv`.

### SKIPPED/DEVIATIONS
- Chunk ord starts at 0; chunk_id = "{clause_id}::{ord}".
- `chunk.py` counts body tokens with add_special_tokens=False. The 400 limit applies to the body; the header is added on top.
- Clause ids for label clauses are flat ("B2") under the S2 container; the section_path keeps the parent.
- `ingest segment` prints a reminder to re-run refs and chunk on stderr; it does not run them itself.

## STEP S6: LLM client with cache

### DONE
- `src/policycheck/llm/client.py`: `call_structured(role, system, user, schema, max_tokens=4000) -> (parsed, CallMeta)`, `CallMeta`, `LLMRefusal`, `LLMTruncated`, `estimate_cost(meta, settings=None)`. Model and effort come from config.yaml. Sends `messages.parse(..., output_format=schema)` with an ephemeral cache_control system block; `output_config={"effort": ...}` only when an effort is set. Never sends temperature/top_p/top_k. Refusal and max_tokens are checked before `parsed_output` is read. Retries once on RateLimitError (after 5s) or APIConnectionError.
- `src/policycheck/llm/cache.py`: `cache_key` (sha256 of canonical JSON of model, effort, system, user, schema JSON), entries at `<llm_cache>/<2 chars>/<hash>.json` as `{request_hash, parsed_json, meta}`, usage log append.
- `src/policycheck/llm/__init__.py`: re-exports.
- `config.yaml`: `prices_per_mtok` table. `src/policycheck/config.py`: `PriceConfig` and `Settings.prices_per_mtok`.
- `pyproject.toml`: `live` marker registered; `addopts = "-m 'not live'"`.
- `tests/test_llm_client.py`: 15 mocked tests plus 1 `@pytest.mark.live` smoke test (facets model, 1-field schema).

### CHECKS
- `uv run pytest -q -p no:warnings tests/test_llm_client.py`: `15 passed, 1 deselected` (the live test is deselected by default).
- Full suite (`uv run pytest -q -p no:warnings`) passed 136 when run earlier. A later run showed 135 passed and 1 failure in `tests/test_cli.py::test_cli_placeholders_print_not_implemented`. That file belongs to the parallel CLI work, not S6.
- `uv run pytest -m live`: the live test fails with "Could not resolve authentication method" because no ANTHROPIC_API_KEY or `ant auth login` profile exists in this session. It needs a manual run by Manav.
- `anthropic` SDK version 2.14.0; `messages.parse` present.

### NUMBERS
- anthropic 2.14.0; 15 mocked tests passing.

### SKIPPED/DEVIATIONS
- Tests import `httpx2` (anthropic 2.14 is built on it, and it is a transitive dependency). `httpx` is not installed. No dependency added.
- Cache hits report zero input/output/cache-read tokens in CallMeta (no API spend), with `cached_locally=True`.
- Cache-write tokens are not tracked (CallMeta has no field for them), so estimate_cost slightly underestimates. Cache-read tokens are billed at the full input rate, which overestimates them.
- `call_structured` takes no settings argument; it calls `load_settings()` per call, so POLICYCHECK_NO_CACHE is read each time.
- The cache key is the sha256 of a canonical JSON dump of the payload (not raw concatenation), to avoid collisions between fields.
- A usage line is written for refused and truncated calls too, since they cost tokens.
- `results/llm_usage.jsonl` is written under `results/` directly, so it is not covered by the `results/*/` ignore rule. Check `.gitignore` before committing.

### QUESTIONS
none

## STEP S7: Index into pgvector

STEP: S7
DONE:
- `src/policycheck/index/schema.sql`: tables policy, clause, chunk (vector(768)), term_index, unresolved_ref, `create extension if not exists vector`, idempotent. No ivfflat/hnsw (SQL comment explains why).
- `src/policycheck/index/db.py`: connect, apply_schema (runs schema.sql, registers pgvector), count_rows.
- `src/policycheck/index/embed.py`: BAAI/bge-base-en-v1.5 on mps if available else cpu; normalize_embeddings=True; batch 32; passages without prefix; `embed_query()` adds config.embedding.query_prefix.
- `src/policycheck/index/load.py`: read_corpus, select_policies (manifest status starts with "ok", one row per policy_id, wording row preferred), load_corpus (truncate + inserts, no commit), rebuild (one transaction, returns counts).
- `src/policycheck/cli.py`: `policycheck index --rebuild` (without the flag: usage hint, exit 2; row-count mismatch vs files: exit 1).
- `tests/test_index.py`: prefix-only-on-queries test (mocked SentenceTransformer), device choice test, manifest selection test, `@pytest.mark.db` cosine-order test in a temporary schema (rolled back).
- `tests/test_cli.py`: `index` moved from "not implemented" to the real command tests.
- `pyproject.toml`: "db" marker added to the existing markers list (live marker and addopts kept).

CHECKS:
- `uv run policycheck index --rebuild` (run 1): policy 6, clause 3041, chunk 3152, term_index 420, unresolved_ref 24. All match files. PASS
- Run 2 (same command): identical counts. PASS. Direct SQL count also matches (6 / 3041 / 3152 / 420 / 24).
- Smoke test, embed_query("room rent limit per day") within hdfc-optima-secure, top-5 by cosine (reported, not asserted):
  1. hdfc-optima-secure:wording:A.41 | definition | 0.6601 | "Def. 41. Room Rent means the amount charged by a Hospital..."
  2. hdfc-optima-secure:wording:D.t20r3 | table_row | 0.6500 | "Under: Key to read above table..."
  3. hdfc-optima-secure:wording:B.2.2 | benefit | 0.6218 | "2.2 Daily Cash for Shared Room..."
  4. hdfc-optima-secure:wording:B.1.1.1 | benefit | 0.5836 | "1.1.1 Other Expenses..."
  5. hdfc-optima-secure:wording:B.1.6.t4r1 | table_row | 0.5834 | "Under: For Individual Policies, the below mentioned limits..."
- `uv run pytest -q -p no:warnings`: 142 passed, 1 deselected (live). The db test ran against docker (not skipped). PASS

NUMBERS:
- Embed time for 3152 chunks: 44.1 s (run 1), 55.8 s (run 2), on mps.
- Query embed: 94 ms (warm model).
- Row counts: policy 6, clause 3041, chunk 3152, term_index 420, unresolved_ref 24.

SKIPPED/DEVIATIONS:
- Smoke test printed top-5 (as asked in this step). The V1 plan text says top-3 with a clause_type filter; the top-5 contains table_row, which is outside that filter. Reported, not asserted.
- policy table has no doc_version column (the manifest has no such field). source_url and sha256 come from the wording row.
- term_index also stores the surface `term`; unresolved_ref also stores policy_id, doc_type and ref_type. These columns come from the existing jsonl/csv files. chunk has no policy_id (joined via clause, as ARCHITECTURE.md specifies).
- The DB test uses DEFAULT_DATABASE_URL: tests/test_config.py loads .env into os.environ, which leaked a different DATABASE_URL into the full run and made the test skip.
- cli.py changed on disk during this step (another agent). My edits were verified present after the change.
- `llm/`, `ingest/`, `data/`, `docs/`, `agent/` untouched. No new dependencies. Nothing committed.

QUESTIONS: none

## STEP S8: Facets + dense retrieval + merge (setups a0 and a)

STEP: S8
DONE:
- `src/policycheck/llm/prompts/facets.md`: facets system prompt (all rules from the plan kept).
- `src/policycheck/llm/prompt_files.py`: `load_prompt(name)` reads llm/prompts/<name>.md.
- `src/policycheck/retrieve/facets.py`: `Facts`, `Facet`, `FacetType`, `FacetOutput` schemas; `extract_facets(scenario)` calls `call_structured("facets", ...)`.
- `src/policycheck/retrieve/dense.py`: `DENSE_SQL` (plan SQL, cosine via `<=>`, filtered by policy_id, limit pool_k); `dedupe_to_clauses` (best chunk score per clause); `search_dense`.
- `src/policycheck/retrieve/merge.py`: `round_robin_merge` (skips taken clauses, stops at pool_k); `FacetHit` provenance (facet query + rank inside that facet's full list) on every `RankedClause`.
- `src/policycheck/retrieve/pipeline.py`: `retrieve(scenario, policy_id, setup, settings, conn, embed_model)`; `RetrievalResult` with setup, facts, facets, ranked, per_facet, timings_ms, llm_meta. a0 = raw scenario, no LLM. a = facets, embed_query per facet, search per facet, merge.
- `src/policycheck/retrieve/__init__.py`.
- `tests/test_retrieve.py`: 3-facet round-robin with overlaps, provenance, pool_k cut, clause dedupe, facets parse, unknown facet_type rejected, a0 zero LLM calls, setup a per-facet search, max_facets truncation, unknown setup rejected; `db` cosine test restricted to one policy; two `live` tests (a0, a) on the knee scenario.

CHECKS:
- `uv run policycheck ask --policy hdfc-optima-secure --setup a0 --retrieval-only "..."`: PASS, prints setup, timings, facts none, top-10 (output below).
- `uv run pytest -q -p no:warnings tests/test_retrieve.py`: passes (db test ran, not skipped). PASS
- Round-robin hand example (F1=A,B,C,D; F2=B,E,A; F3=C,F; pool_k=6) gives A,B,C,E,F,D. PASS

NUMBERS:
- a0 retrieval, hdfc-optima-secure, knee scenario: embed 2985.3 ms (includes first-call model load), search 20.6 ms, merge 0.1 ms, total 3006.0 ms.
- Top-10 clause ids (merged, a0):
  1. hdfc-optima-secure:wording:B.1.6.t4r1 | p.28 | Limit of Cover
  2. hdfc-optima-secure:wording:B.2.7 | pp.18-19 | Aggregate Deductible
  3. hdfc-optima-secure:wording:B.2.2 | p.15 | Daily Cash for Shared Room
  4. hdfc-optima-secure:wording:B.g2.2 | p.24 | Accommodation Expenses
  5. hdfc-optima-secure:wording:B.1.6.t5r1 | p.28 | Limit of Cover
  6. hdfc-optima-secure:wording:D.g3.1.7 | pp.43-52 | List of documents required for a Claim
  7. hdfc-optima-secure:wording:D.t20r16 | p.51 | Sum Insured
  8. hdfc-optima-secure:wording:D.t19r1 | p.50 | All figures in ₹
  9. hdfc-optima-secure:wording:B.2.8 | pp.19-22 | E-Opinion for Critical Illness
  10. hdfc-optima-secure:wording:B.1.1.1 | pp.11-12 | Other Expenses

SKIPPED/DEVIATIONS:
- Setup a was NOT run live (no API key). Its facets path is covered by mocked tests only.
- FacetOutput.facets has no min/max length in the JSON schema. The pipeline keeps at most config.retrieval.max_facets and raises ValueError when the model returns zero facets.
- `per_facet` is a dict keyed by query text, so two identical facet queries would collapse into one entry.
- Headings come from clause.heading in the DB. Some headings carry body text (for example "Aggregate Deductible The Insured Person shall ..."). Printed as stored. Cleaning them belongs to ingest/, which this step does not touch.

QUESTIONS: none

## STEP S9: Minimal verdict (+ ask CLI)

STEP: S9
DONE:
- `src/policycheck/llm/prompts/verdict.md`: verdict system prompt (all rules from the plan kept).
- `src/policycheck/answer/verdict.py`: `Finding`, `Params`, `VerdictOutput`, `VerdictRun`; `clause_block`, `build_verdict_user_prompt`, `drop_unsupported_findings`, `run_verdict` (role "verdict").
- `src/policycheck/answer/context.py`: `ClauseRow`, `fetch_clauses` (clause.text from the DB, never chunks).
- `src/policycheck/answer/render.py`: plain-text output for retrieval-only and for the verdict.
- `src/policycheck/answer/__init__.py`.
- `src/policycheck/cli.py`: `policycheck ask <scenario> --policy <id> --setup {a0,a} [--retrieval-only]`. Replaces the placeholder. Checks the policy exists (exit 1 if not).
- `tests/test_verdict.py`: hallucinated clause id dropped and counted; drop helper; prompt has exactly final_k `<clause>` blocks with exact clause text and no headings; prompt builder without facts; verdict and facets prompt rule checks.
- `tests/test_cli.py`: `ask` removed from the placeholder test; new tests for `ask --help` and an invalid `--setup`.

CHECKS:
- `uv run pytest -q -p no:warnings tests/test_verdict.py tests/test_cli.py`: passes. PASS
- `uv run pytest -q -p no:warnings`: `162 passed, 3 deselected`. PASS
- Live verdict run: NOT run (no API key). Manav runs it (see report).

NUMBERS:
- Full suite: 162 passed, 3 deselected (live).

SKIPPED/DEVIATIONS:
- Setup a0 verdict has no facts JSON. The user message says "not available (setup a0)" and includes the raw scenario.
- Verdict context = the first final_k (config: 5) merged clauses, in merged rank order.
- Post-check only drops findings. The verdict itself is not changed when every finding is dropped (V3 abstention).
- Part A: `estimate_cost` now bills cache-read tokens at 10% of the input price (`CACHE_READ_PRICE_FRACTION`); test added. `results/llm_usage.jsonl` added to .gitignore.

QUESTIONS: none

## STEP Part A (before S10): heading cut at body sentence starters

STEP: S4 fix (Part A)
DONE:
- `src/policycheck/ingest/segment.py`: `_heading_display(rest)` gives the stored `Clause.heading`. Without a ":" in the first 120 characters, it is cut before the first word in SENTENCE_STARTERS (The|We|Our|You|Your|In|If|This|Any|All|Such|It|Where|When|Subject|Expenses, whole word, case-sensitive) that follows at least 2 heading words. `_heading_of` (raw heading) still drives clause_type, defines_term and section context, so those do not change. `text` keeps the full body.
- Definition headings containing the word "means" are not cut (see deviations).
- `tests/test_segment.py`: cut rules, the "means" exception, raw-vs-stored heading, full text kept.
- Re-run: `ingest segment`, `ingest refs`, `ingest chunk`, `index --rebuild` (all exit 0).

CHECKS:
- `uv run pytest -q -p no:warnings tests/test_segment.py`: 30 passed. PASS
- `uv run policycheck ingest refs`: "Overall wording R1+R2: 92.4%", "GATE PASS". PASS (gate 70%)
- `uv run policycheck index --rebuild`: policy 6, clause 3041, chunk 3152, term_index 420, unresolved_ref 24. PASS

NUMBERS:
- Stored heading changed for 179 of 3041 clauses (all 179 non-table; before the "means" exception it was 192).
- clause_type changed: 0. defines_term changed: 0. clause text changed: 0. Clause IDs: unchanged (3041).
- Non-table headings that still contain a starter after 2 words: 33 (colon-terminated headings, and "means" definitions, both left alone by design).
- Examples (before -> after):
  - hdfc-optima-secure:wording:A.1.1: "Standard Definitions The terms defined below and at other junctures ..." -> "Standard Definitions"
  - hdfc-optima-secure:wording:D.1.13: "Premium Payment in Instalments If the Insured Person has opted ..." -> "Premium Payment in Instalments"
  - hdfc-optima-secure:wording:B.1.1: "Hospitalization Expenses The Company shall indemnify Medical Expenses ..." -> "Hospitalization Expenses"
  - hdfc-optima-secure:wording:D.g3.1.2: "Procedure for Cashless Claims In India" -> "Procedure for Cashless Claims"
  - hdfc-optima-secure:wording:A.36: "Pre-hospitalization Medical Expenses means Medical Expenses incurred ..." -> unchanged (definition, see deviations)

SKIPPED/DEVIATIONS:
- "Expenses" as a starter would have cut 29 defined terms ("Pre-hospitalization Medical Expenses means ..." became "Pre-hospitalization Medical"). Headings that contain the word "means" are therefore not cut. This is a deviation from the literal rule.
- The stored heading is cut but the rules use the raw heading. Without this, 23 clause_types (benefit -> other, e.g. "In-Patient Treatment") and 3 defines_term values changed as a side effect. Now they do not change.
- Known false cut kept by the literal rule: "In" in "Procedure for Cashless Claims In India" is cut.

QUESTIONS: none

## STEP S10: Evaluation harness + labelling helper

STEP: S10
DONE:
- `src/policycheck/eval/cases.py`: `Case` (pydantic), `load_cases`, `known_clause_ids`, `validate_case`, `validate_cases`. Rejects unknown clause ids (checked against the clause table), clause ids of another policy, non-draft cases whose labelled_by is not "manav" or that lack gold_verdict, drafts with any gold field filled, duplicate case_ids.
- `data/cases/cases.jsonl`: 3 draft examples (draft true, gold fields empty, labelled_by null). Scenario text only.
- `src/policycheck/eval/labelhelper.py` + `policycheck label-helper`: dense top 15 (same query path as retrieval) and keyword top 15 (ILIKE on each 4+ letter word, ranked by number of matching words); `--show <clause_id>` prints one clause.
- `src/policycheck/eval/trace.py`: `CaseTrace`, `RankEntry`, `LlmCall`, `GoldLabel`.
- `src/policycheck/eval/runner.py` + `policycheck eval --setup a0|a --split dev [--limit] [--include-drafts] [--dry-run] [--retrieval-only]`; `policycheck eval compare <run_id> ...`. Writes results/<run_id>/traces.jsonl (rank log per gold clause: per-facet rank, merged rank, in final context) and summary.md.
- `src/policycheck/eval/metrics.py`: recall@5/10/30, hit@5, verdict accuracy + confusion, citation precision/recall, unsupported answer (part 1, part 2, combined), latency p50/p95 per stage, tokens and estimated cost via `estimate_cost`.
- `src/policycheck/eval/report.py`: summary.md (metric table, per category, confusion matrix, 5 worst cases with rank logs) and the compare table.
- `src/policycheck/cli.py`: `eval` is now a command group (run options + `compare`); `label-helper` implemented. Placeholder tests in `tests/test_cli.py` replaced.
- Tests: `tests/test_eval_metrics.py`, `test_eval_cases.py`, `test_eval_runner.py`, `test_eval_report.py`, `test_label_helper.py`.

CHECKS:
- `uv run pytest -q -p no:warnings`: 216 passed, 3 deselected (live). PASS
- `uv run policycheck eval --setup a0 --split dev --include-drafts --dry-run`: run_id 20261129-2133_a0_dev_b3fc63e, 3 traces, status dry_run 3, no summary. PASS
- No live LLM call anywhere: the Anthropic client constructor is replaced by a failing stub in every eval test; setup a is tested with facets and verdict `call_structured` mocked. PASS
- Runner with a tiny fake labelled case in a tmp file, `--retrieval-only` on a0: recall checked against a direct `search_dense` query. PASS

NUMBERS:
- label-helper and dry-run outputs are shown in the report; no evaluation metrics yet (no labelled cases).

SKIPPED/DEVIATIONS:
- `--dry-run` makes no retrieval call and no LLM call; it validates the cases, selects them and writes traces with status "dry_run". It does not write summary.md.
- Metrics conventions (not fixed by the plan): cases with empty gold are left out of recall, hit@5 and citation recall averages; verdict accuracy and unsupported rates use cases that have a verdict; errored cases and drafts are left out; a combined unsupported rate is (cases flagged by part 1 or part 2) / scored cases.
- Latency: nearest-rank percentiles. The facets stage is counted only for setup a.
- run_id uses the HEAD short SHA only; uncommitted changes are not shown in it. A run folder is never overwritten (FileExistsError).
- Keyword search uses the literal rule (every 4+ letter word); there is no stop-word list, so common words such as "with" or "that" match widely. Ranking by match count limits the effect.
- Validator also requires a clause id to belong to the case's own policy (not only to exist).
- Setup a was not run live (no API key); its path is covered by mocked tests.

QUESTIONS: none

## STEP E1: clause dependency graph (deterministic build)

STEP: E1
DONE:
- `src/policycheck/ingest/link.py`: `Edge` model, `classify_cue`, `split_sentences`, rule pass (cue + explicit clause ref -> typed edge; plain ref -> REFERS_TO; cue without one -> unresolved cue), structure pass (HAS_NOTE, LIMITED_BY_TABLE, SUMMARISED_BY), term pass (USES_DEFINITION, in-degree), `build_graph`, `render_edge_report`. Reuses `normalize_key`, `clause_keys`, `write_clauses` and the refs already in `clause.refs_raw` from `ingest/refs.py`; nothing re-resolved.
- `policycheck ingest link` in `src/policycheck/cli.py`. Outputs: `data/processed/edges.jsonl` (3888), `unresolved_cues.jsonl` (423), `clause_indegree.json`, `edge_report.md`, and `clauses.jsonl` with `has_inline_exception` only.
- `src/policycheck/ingest/segment.py`: `Clause.has_inline_exception: bool = False`.
- `src/policycheck/index/schema.sql`, `db.py`, `load.py`: `clause_edge` table (type and method checks, src<>dst, indexes on src and dst), `clause.has_inline_exception` column, edges loaded by `index --rebuild`.
- `src/policycheck/index/graph.py`: `Graph`, `load_graph(conn, policy_id)`, `out_edges`, `in_edges`, `indegree`.
- `src/policycheck/eval/cases.py`: `gold_dependency_ids`, `decided_by_exception`, `failure_hint`; validator checks dependency ids exist, belong to the policy, do not repeat gold clauses, and are not duplicated; drafts keep them empty.
- Tests: `tests/test_link.py` (new, 1 db test), `tests/test_eval_cases.py` (dependency cases).

CHECKS:
- `uv run pytest -q -p no:warnings`: 251 passed, 3 deselected (live). PASS
- clauses.jsonl: 3041 before and after; every field except has_inline_exception identical. PASS
- Edge check on edges.jsonl: 0 missing endpoints, 0 cross-policy, 0 self, 0 duplicate (src,dst,type), 8 types present. PASS
- HDFC B.2.3 -> C.2 OVERRIDES present in edges.jsonl and in clause_edge. PASS
- `index --rebuild`: clause_edge 3888 = edges.jsonl; clause 3041; chunk 3152; term_index 420; unresolved_ref 24; exit 0. PASS

NUMBERS:
- Edges by type: USES_DEFINITION 2294, HAS_NOTE 1195, SUMMARISED_BY 193, LIMITED_BY_TABLE 93, REFERS_TO 81, SUBJECT_TO 17, OVERRIDES 11, EXCEPTION_OF 4.
- Unresolved cue sentences: 423. Clauses with has_inline_exception: 305.
- Cue sentences with an explicit resolved clause reference: 17.

SKIPPED/DEVIATIONS:
- Cue edges use only explicit clause references (R1-R3). A cue sentence whose only resolved reference is a defined term (R4) is an unresolved cue, not an edge. Otherwise "Notwithstanding ... Insured Person" became OVERRIDES to a definition.
- R1 does not match hyphenated section forms such as "Section B-2.9" (refs.py, not changed; flagged for a later fix).
- HAS_NOTE follows the parent rule literally (any child of a parent with >=80 chars of body text, cap 3 per source), so it is numerous (1195).
- `method` is limited to rule | structure | term for now; E2 adds llm.

QUESTIONS: none

## STEP E1-FIX: hyphenated section refs, PARENT_CONTEXT, true-note HAS_NOTE

STEP: E1-FIX
DONE:
- `src/policycheck/ingest/refs.py`: R1 accepts a letter with "." or "-" ("B-1.1" -> key "B.1.1"); the match stops before "(". `normalize_key` reads "B-1" as "B.1". Tests in `tests/test_refs.py`.
- `src/policycheck/ingest/link.py`: new edge type PARENT_CONTEXT (parent clause with >= 80 characters of body, weight 0.4 for E3). HAS_NOTE only for note headings: Note(s), Special Condition(s), Proportionate Deduction, or a bare "Condition(s)" (<= 3 words); "Condition Precedent..." is never a note. Tests in `tests/test_link.py`.
- `src/policycheck/index/schema.sql`: PARENT_CONTEXT added to the type check; the constraint is dropped and recreated on each rebuild so an existing table picks it up.

CHECKS:
- `uv run pytest -q -p no:warnings`: 256 passed, 3 deselected (live). PASS
- `ingest refs`: GATE PASS. Overall wording R1+R2 92.4% (of 132) -> 91.2% (of 159). HDFC 100% (of 15) -> 90.5% (of 42). Unresolved refs 24 -> 28.
- `index --rebuild`: clause_edge 3375 = edges.jsonl per type. PASS

NUMBERS (before -> after):
- USES_DEFINITION 2294 -> 2294; HAS_NOTE 1195 -> 66; PARENT_CONTEXT 0 -> 591; LIMITED_BY_TABLE 93 -> 93; REFERS_TO 81 -> 102; SUMMARISED_BY 193 -> 193; SUBJECT_TO 17 -> 19; OVERRIDES 11 -> 11; EXCEPTION_OF 4 -> 6. Total 3888 -> 3375.
- Unresolved cue sentences: 423 -> 418. Clauses with has_inline_exception: 305 -> 303.
- HAS_NOTE targets "Condition Precedent": 0.

SKIPPED/DEVIATIONS:
- Still unresolved hyphen refs: "Section B-2.9" (HDFC, 3x) and "Section E-1" (HDFC, 1x) point to clauses not present in the segmented wording.
- Concern, not changed: the sibling rule links every clause under one parent to a note sibling (e.g. "Fraud" and "AYUSH Hospital" -> "Note: 1.1 Note i. PROPORTIONATE PAYMENT CLAUSE", a room-rent note). Cap 3 per source limits it, but these are noisy. A note should probably attach only to clauses it names; decide before E3.
- HAS_NOTE targets are not parent-child in the note sense: the parent is used only when its own heading is a note heading.

QUESTIONS: Should a sibling note attach to every sibling under its parent (current) or only to clauses it refers to?

## STEP E1-FIX2: sibling notes attach only to relevant clauses

STEP: E1-FIX2
DONE:
- `src/policycheck/ingest/link.py`: a sibling note attaches to a clause only when (ii) the clause immediately precedes the note in document order, or (i) the note names the clause's section number, or the clause's title (first 4 heading words) shares a content word with the note. Content words: >= 4 letters, minus stopwords and generic words (policy, insured, person, company, cover, benefit, expenses, claim, hospital*, admission, medical, ...). A note-headed parent attaches to its children only under (i).
- Tests in `tests/test_link.py`: "Fraud" sibling gets no edge; "Room Rent" gets the proportionate-payment note; a sibling named by section number gets the note.
CHECKS:
- `uv run pytest -q -p no:warnings`: 256 passed at this step (before E2 tests).
- `index --rebuild`: clause_edge 3317 = edges.jsonl per type.
NUMBERS:
- HAS_NOTE 66 -> 8 (before this fix: 1195 at E1, 66 after E1-FIX; 31 with the first version of this fix, 20 with the title rule, 8 with domain generic words). PARENT_CONTEXT 591. Total edges 3317.
- The 8 HAS_NOTE edges: "Room Rent", "Emergency Care", "In-Patient Care", "ICU", "ICU Charges", "Network Provider", "In-patient Hospitalisation" (all to the UIIC note A.1.1), "Simpler version" (ABHI).
DEVIATIONS:
- Generic words are extended with hospital/hospitalisation/admission/admitted/medical (domain words in most wordings), and clause titles use the first 4 heading words, because definition headings carry body text.
- Parent-child note rule: applied as (i) only.

## STEP E2: LLM exception pass and edge QA tools

STEP: E2
DONE:
- `src/policycheck/ingest/link_llm.py`: candidate builder (exclusions, same-section benefits and conditions, heading noun overlap; ranked by shared nouns then same section; max 12); `ExceptionLink`; `run_link_llm` (role facets, call_structured; accepts target in candidates, not self, confidence >= 0.7; method llm); `dry_run` (counts, candidates, estimate through `estimate_cost` with the facets price; no call); `append_edges` (dedupe on src,dst,type).
- `src/policycheck/llm/prompts/link_exception.md`: the system prompt from the plan.
- `src/policycheck/ingest/edge_qa.py`: stats table (type x method), reproducible sample, edge_qa_<type>.csv with empty `correct`, precision from filled CSVs, clause in/out view.
- `src/policycheck/cli.py`: `ingest link-llm [--limit] [--dry-run] [--apply]`; `edges stats|sample|precision|show`.
- `src/policycheck/ingest/link.py`: Method adds "llm"; schema method check adds "llm" (constraint recreated on rebuild).
- Tests: `tests/test_link_llm.py` (fake call only), `tests/test_edge_qa.py`.
CHECKS:
- `uv run pytest -q -p no:warnings`: 273 passed, 3 deselected (live). PASS
- No API call anywhere: the LLM pass is only run with --dry-run; tests replace call_structured. PASS
NUMBERS:
- Dry run (no call): 418 sentences; candidates mean 12.0, max 12; est. input 692,947 tokens; output 33,440; est. cost $0.0860 (claude-haiku-5-5, input at full price).
- `edges stats`: OVERRIDES 11, EXCEPTION_OF 6, SUBJECT_TO 19, USES_DEFINITION 2294, HAS_NOTE 8, PARENT_CONTEXT 591, LIMITED_BY_TABLE 93, REFERS_TO 102, SUMMARISED_BY 193; total 3317 (all method rule, structure or term).
DEVIATIONS:
- Dry-run cost counts input at full price (prompt caching not counted), so it is an upper bound on input cost.
- Output tokens are estimated at 80 per call.
- Edges use `llm` method only after `--apply`; proposed edges go to edges_llm_proposed.jsonl by default.
LIVE COMMANDS FOR MANAV (not run here):
- `uv run policycheck ingest link-llm --dry-run`
- `uv run policycheck ingest link-llm --limit 20` (writes edges_llm_proposed.jsonl)
- `uv run policycheck ingest link-llm --apply` (after review; then `uv run policycheck index --rebuild`)
- `uv run policycheck edges sample --type EXCEPTION_OF --n 20`, fill `correct` with y/n, then `uv run policycheck edges precision`
QUESTIONS: none

## STEP E3 (incl. Part 0)

STEP: E3 (with Part 0 reference fixes)
DONE:
- Part 0, `src/policycheck/ingest/refs.py`: `extract_name` (parenthesised name or dash/colon name, up to 6 words, stops at punctuation; "(k)" is not a name); `name_anchor` (rapidfuzz token_set_ratio >= 85 against the clause heading; key candidates first, then all wording clauses of the policy); `_is_exact` (exact printed number beats group-alias keys); both wired into `resolve_section` before the tie-break chain.
- Part 0 tests in `tests/test_refs.py`: (a) B.1 "Base Coverage" beats B.g2.1 "Travel Expenses"; (b) C.g3.3 "Specific Exclusions" beats C.2 "Standard Exclusions"; name search without a key match; exact-first without a name; name extraction.
- `src/policycheck/retrieve/expand.py`: candidates (out-edges, in-edges of OVERRIDES/EXCEPTION_OF into primaries, 2nd hop on OVERRIDES/EXCEPTION_OF/USES_DEFINITION), score = w * 1/log2(2+indegree) * (0.5 + 0.5 rel), must-include up to 3, budget by clause count and bge tokens, weak-type drop, `Expansion` model with via/evidence.
- `config.py` + `config.yaml`: `expansion:` section (weights incl. PARENT_CONTEXT 0.4, budgets, toggles use_in_edges / types_enabled).
- `retrieve/pipeline.py`: setup d (a + expansion over final_k primaries); `facets_override` and `load_facets_file`; rel = (max cosine over chunks + 1)/2; tokens from the bge tokenizer.
- `answer/context.py` (`context_rows`, ClauseRow via/evidence/has_inline_exception), `answer/verdict.py` (via/evidence/inline_exception attributes in setup d only), `llm/prompts/verdict.md` (dependency rule).
- `eval/trace.py`, `eval/runner.py` (setup d, dependency types), `eval/metrics.py` (dependency_closure_recall, exception_recall, verdict_accuracy_exception, tokens_added_mean, classify_failure taxonomy, via_contribution), `eval/report.py` (rows + "Expansion contribution" table).
- `cli.py`: `ask --setup d` (expansions printed before verdict), `--facets-file`; `render.py` `render_expansions`.
- `data/cases/demo_facets_knee.json` (3 facets, knee scenario facts).
- Tests: tests/test_expand.py (18), tests/test_context_expansion.py, tests/test_eval_metrics_e3.py, tests/test_retrieve_pipeline.py, tests/test_eval_runner_d.py.
CHECKS:
- `uv run pytest -q -p no:warnings`: 318 passed, 3 deselected (live). PASS
- `uv run policycheck edges show hdfc-optima-secure:wording:B.2.3`: OVERRIDES [rule] -> C > C.g3.3 :: Specific Exclusions; REFERS_TO [rule] -> B > B.1 :: Base Coverage. PASS
- setup a0 retrieval output (4 scenarios, ranked ids, scores, per-facet) byte-identical before and after E3 (scratchpad baseline_a0). PASS
- No LLM call anywhere: facets and verdict are mocked in tests; the demo uses --retrieval-only with --facets-file. PASS
NUMBERS:
- `ingest refs` gate: PASS. WORDING R1+R2: abhi 96.1% (of 76), bajaj 100.0% (of 18), hdfc 90.5% (of 42), icici 100.0% (of 5), tata 71.4% (of 21), uiic 0.0% (of 0); overall 92.0%.
- `ingest link` edges (was E2): OVERRIDES 11 (11), EXCEPTION_OF 7 (6), SUBJECT_TO 17 (19), USES_DEFINITION 2294 (2294), HAS_NOTE 8 (8), PARENT_CONTEXT 591 (591), LIMITED_BY_TABLE 93 (93), REFERS_TO 97 (102), SUMMARISED_BY 193 (193); total 3311 (3317).
- Demo knee case (retrieval-only, facets file): 8 expansions, 811 tokens; no must-include edge (none of the 5 primaries has an OVERRIDES or EXCEPTION_OF edge). Expansion timings: expand 17.8 ms.
DEVIATIONS:
- The verdict system prompt for a0/a now also contains the dependency paragraph (verdict.md is one prompt; an existing test asserts the system prompt equals the whole file). Verdict cache keys for a0/a change once; no clause carries a via tag in those setups, so behaviour should be unchanged. Live a0/a verdicts will re-bill once.
- rel uses (max cosine + 1)/2 as specified; bge cosines cluster, so rel is 0.65-0.8 in practice and weak-type drops rarely fire. A reranker (V2) should replace it.
- Hop-2 candidates name a hop-1 clause as via; that clause is not always in the context (e.g. A.g2.20 via A.g2.22), so the via attribute can point outside the prompt.
- Changed edge counts vs E2 come from the name-anchor retargeting; only B.2.3 was hand-checked, the other changed edges were not audited.
- Ablation rows are run by editing config.yaml (use_in_edges, types_enabled), not by CLI flags.
- Not run live: `ask --setup d` and `eval --setup d` need the facets and verdict LLM calls.
LIVE COMMANDS FOR MANAV (not run here):
- `uv run policycheck ask --policy hdfc-optima-secure --setup d "My father is 62, admitted for knee replacement 18 months after we bought the policy, took a private room at 7000 per day, sum insured 5 lakh"`
- `uv run policycheck eval --setup d --split dev` (then `eval compare <a run> <d run>`)
QUESTIONS: none

## STEP E3-FIX

STEP: E3-FIX (expansion flood)
DONE:
- `retrieve/expand.py`: hop 1 = all enabled types from primaries (USES_DEFINITION never followed FROM a definition clause); hop 2 = only OVERRIDES/EXCEPTION_OF from hop-1 clauses; per-type caps (`expansion.type_caps`); rel = min-max of raw cosine over the case's candidates, per query, max over queries; rel drop now also for USES_DEFINITION; x1.3 bonus for a definition referenced by >= 2 primaries (before damping); `Expansion.path` (primary -> ... -> clause) and via_label built from it; `inline_exception_notes` for flagged primaries.
- `config.py`/`config.yaml`: type_caps, weak_types incl. USES_DEFINITION, second_hop_types [OVERRIDES, EXCEPTION_OF].
- `retrieve/pipeline.py`: raw cosine relevance, clause types from the policy, `RetrievalResult.inline_notes`.
- `answer/render.py`, `cli.py`: notes printed as "! inline exception in <clause>: <sentence>".
- `data/cases/demo_facets_protect.json` (1 facet: specific exclusions list non-medical items excluded).
- Tests: test_expand.py (hop-2 definitions blocked, definition-source blocked, flood cap, cap-0 off, shared bonus, normalised rel, weak USES_DEFINITION drop, inline note, full path via), test_retrieve_pipeline.py (clause-type stub).
CHECKS:
- `uv run pytest -q -p no:warnings`: 328 passed, 3 deselected (live). PASS
- a0 retrieval baseline still byte-identical. PASS
NUMBERS:
- Knee demo: 4 expansions (3 definitions at the cap + B.1.1 via REFERS_TO), 459 tokens; was 8 expansions, 811 tokens.
- Protect demo: C.g3.3 is primary rank 1; B.2.3 enters via OVERRIDES in-edge in the must-include slot; 4 expansions, 333 tokens.
DEVIATIONS:
- Excl02 "shall not be applicable for claims arising due to an Accident" is not reported: the cue patterns (E1 CUE_PATTERNS) do not match "not be applicable", and Excl02 is not flagged has_inline_exception. Notes shown are the flagged ones (Excl01, B.g4.1, C.g3.3).
- No score floor was added: the caps alone left the knee demo at 4 of 8 slots.
- Via path is written primary-outward; an in-edge candidate reads "OVERRIDES <primary>", with the edge direction in `direction`.
LIVE COMMANDS FOR MANAV (not run here):
- uv run policycheck ask --policy hdfc-optima-secure --setup d --facets-file data/cases/demo_facets_protect.json "Claim for non-medical expenses under the Protect Benefit" (needs the LLM verdict unless --retrieval-only)
QUESTIONS: none

## REVIEW FIX (E3, reviewer)
- retrieve/expand.py: definition candidates whose in-degree is in the policy's top decile are dropped, even when several primaries share them. Hub damping alone let "Sum Insured", "Policy Schedule" and "Insured Person" fill the definition cap. Test: test_top_decile_definition_hubs_are_dropped_even_when_shared.
- ingest/link.py: the OVERRIDES / inline-exception cue now also matches "shall/will not be applicable". HDFC Excl02 "shall not be applicable for claims arising due to an Accident" is now flagged as an inline exception.
- Knee demo: 1 expansion (B.1.1 via REFERS_TO), plus 3 inline-exception notes. Protect demo: B.2.3 via OVERRIDES in the must-include slot, plus 2 definitions.
- pytest: 329 passed, 3 deselected.

## STEP V2-SPARSE

STEP: V2-SPARSE (sparse half of the dual index, setup b = a + BM25 fused with RRF)
DONE:
- `src/policycheck/index/tokenize.py`: one tokenizer for documents and queries (NFKC, lowercase, section and excl codes kept whole, hyphenated words joined, thousands separators stripped, light plural stemming, small stopword list; not, no, nor, except, unless kept).
- `src/policycheck/index/bm25.py`: `BM25Index` (Okapi, k1 and b from config `sparse`), written out in full, no new dependency. `score`, `top`, `matched_terms`.
- `src/policycheck/retrieve/sparse.py`: one BM25 index per policy over clauses; document text = "product | section_path | heading\n text"; cache keyed by (policy_id, corpus_version), corpus_version = hash of (clause_id, length(text)); a changed corpus drops the old index. `sparse_search(query, policy_id, k, conn, settings)`.
- `src/policycheck/retrieve/fuse.py`: `rrf(rankings, k)`, score = sum 1/(k+rank), ties by best individual rank then clause_id.
- `src/policycheck/retrieve/pipeline.py`: setup b (per facet: dense top pool_k and BM25 top pool_k -> RRF -> top pool_k -> round-robin merge). `expansion.base_setup: a|b` (default a) decides the base for setup d. `RetrievalResult` gains `dense_per_facet` and `sparse_per_facet` (filled for b and d-on-b only). timings_ms gets `sparse` and `fuse` only for those setups.
- `src/policycheck/eval/trace.py`, `eval/runner.py`: `--setup b` accepted; RankEntry gets `sparse_per_facet` and `fused_per_facet` next to the dense `per_facet`.
- `src/policycheck/eval/labelhelper.py`, `cli.py`: the keyword list is now BM25 (`bm25_candidates`, the sparse search); `keywords()` and `keyword_candidates` removed.
- `src/policycheck/cli.py`: `ask --setup b` (with `--facets-file` as for d); new `policycheck sparse --policy P "<query>"` (top 10, scores, matched tokens, index size and build time).
- `src/policycheck/config.py`, `config.yaml`: `sparse: {k1: 1.5, b: 0.75}`, `fusion: {rrf_k: 60}`, `expansion.base_setup: a`.
- Tests: test_tokenize.py (each rule, must-not-change), test_bm25.py (hand-computed 3-doc example, arithmetic in the docstring), test_fuse.py (hand-computed RRF example and ties), test_sparse.py (fake DB: header, table rows, cache and invalidation), test_rank_log_b.py, test_eval_setup_b.py (mocked facets, real index, `eval compare` reads the run back), additions to test_retrieve_pipeline.py (b, base-b d, a/a0 never touch BM25) and test_label_helper.py.
CHECKS:
- `uv run pytest -q -p no:warnings`: 368 passed, 3 deselected (live). PASS
- a0 and a: retrieval output unchanged (test_a_and_a0_never_touch_bm25_and_keep_their_output_shape; existing a0 recall test). PASS
- `uv run policycheck sparse --policy hdfc-optima-secure "joint replacement waiting period"`: ran, top 10 printed (below). PASS
NUMBERS:
- BM25 build, cold cache, one run each (scratch script, not in repo): abhi-activ-one-max 974 clauses 260.5 ms, 3.57 MB; bajaj-health-guard 641 / 137.9 ms / 1.95 MB; hdfc-optima-secure 322 / 114.7 ms / 1.40 MB; icici-elevate 559 / 174.4 ms / 2.17 MB; tata-medicare-premier 237 / 90.1 ms / 1.22 MB; uiic-ihip 308 / 85.0 ms / 1.16 MB. All six: 862.6 ms and 11.2 MB of index memory; process peak RSS 55.7 MB.
- Warm lookup (version check only, largest policy): 81.6 ms. Each sparse_search call runs the version query, so this cost is paid per facet per case. Not optimised.
- Label helper, "knee replacement waiting period" on hdfc-optima-secure, top 5. Before (keyword count): A.17 Grace Period, A.29 Migration, A.34 Portability, A.40 Renewal, A.g2.30 Waiting Period. After (BM25): C.1 Waiting Periods, A.g2.30 Waiting Period definition, B.2.12 PED waiting period modification, Excl02 Specified Disease/Procedure waiting period, Excl03 30-day waiting period.
- Knee demo, merged top 10 (retrieval-only, facets from data/cases/demo_facets_knee.json). Setup a: Excl02, A.41 Room Rent, Excl01, A.g2.30, B.g4.1, A.35, Excl03, B.1.1.1, B.g3.1, B.2.2. Setup b: Excl02, B.1.1.1, Excl01, B.g3.1, B.g4.1, Excl03, B.g4.2, A.35, B.g3.2, A.g2.5. Excl02 is rank 1 in both (dense 1; BM25 2 for facets 1 and 3). In b, B.1.1.1 Other Expenses rises 8 -> 2 (BM25 rank 1 for the room-rent facet), B.g3.1 9 -> 4, Excl03 7 -> 6. A.41 Room Rent definition falls out of the top 10 (dense 1, BM25 14 for the room-rent facet, so RRF ranks it below clauses found by both lists). A.g2.30 falls out too.
- Clauses mentioning "joint replacement": only one in hdfc-optima-secure, C.t7r4 (a Hydrocele/Rectocele table row). It is absent from the merged top 30 in both a and b, so nothing with that wording moved up in b.
- `policycheck sparse` on "joint replacement waiting period" top 3: C.t7r4 (matched: joint, replacement; score 13.52), C.1 Waiting Periods (9.14), A.g2.30 (8.84). Rare words outweigh "waiting" and "period", so a table row with both rare words ranks first.
SKIPPED/DEVIATIONS:
- Plural stemming: the spec says drop "s" when len > 4, but its own example says "days" -> "day" is fine. Implemented len > 3, so "days" -> "day" and "has", "was", "bus" stay.
- RankEntry gained two fields (sparse_per_facet, fused_per_facet). For a and a0 they serialise as {} in traces.jsonl, so their trace bytes change by those keys. Retrieval output (ranked list, per_facet, timings keys) is unchanged and tested.
- `sparse_search` takes optional `conn` and `settings` in addition to the spec's arguments, since it needs the DB connection and config.
- Tests that used "b" as the example of an unknown setup now use "z" (test_cli.py x2, test_retrieve.py x1). Protected files not touched.
- Not run: `ask --setup b` without --facets-file and any `eval --setup b` without a mocked facets call (both make the live facets call). Covered by the mocked test instead.
- The side-by-side table was produced by a scratch script outside the repo (rank annotation via BM25 top 30 per facet), not a CLI command.
QUESTIONS: none

## STEP REVIEW-FIX (R1-R4)
- FIX-R1 (link.py): a typed cue or SUMMARISED_BY reference that resolves to a container no longer fans out. It goes to a specific child the sentence names (ExclNN via the R2 ref, sub-letter "(k)", or heading token_set_ratio >= 85), else the container clause itself, else the cue stays unresolved (reason container_no_specific_target). A cue sentence with an ExclNN code sends its typed edge to that code only; other section refs become REFERS_TO at most. Plain REFERS_TO fan-out capped at 3.
- FIX-R2 (link.py): page-proximity fallback removed. LIMITED_BY_TABLE needs a named annexure with a matching table group, or "table below" with >= 2 shared content words; cap 5 rows; else reason table_not_named.
- FIX-R3 (refs.py): a captured name that matches no candidate heading or defined term (token_set_ratio >= 85, or acronym of the heading/term) is left unresolved (reason name_mismatch). Nested parentheses in names are now read ("(Pre-Existing Disease (PED))").
- FIX-R4 (segment.py, tables.py, link.py, schema.sql, config): tables where >= 70% of cells are short non-numeric phrases, with no numeric column and no attribute header, become one list_item clause per cell ("<governing prose heading>: <cell>", section_no "<parent>.t<n>i<k>"). PART_OF edge list_item -> nearest preceding prose clause (weight 0.9, cap 1). Numeric-only rows carry "Row label" and the table heading.
- Refs gate: PASS. Overall wording 95.8%; abhi 98.0 (of 100), bajaj 100 (18), hdfc 90.5 (42), icici 100 (5), tata 94.0 (84), uiic 100 (14). Name-mismatch guard flipped 5 refs to unresolved.
- Edge stats before -> after: OVERRIDES 14->9, EXCEPTION_OF 7->7, SUBJECT_TO 17->11, USES_DEFINITION 2294->2349, HAS_NOTE 8->8, PARENT_CONTEXT 591->591, LIMITED_BY_TABLE 93->27, REFERS_TO 94->93, SUMMARISED_BY 193->193, PART_OF 0->197, total 3311->3485.
- Clauses table_row -> table_row / list_item: abhi 508->500 / 26; bajaj 417->406 / 24; hdfc 155->141 / 45; icici 256->256 / 0; tata 97->59 / 76; uiic 173->163 / 26; total 1606->1525 / 197.
- hdfc-optima-secure:wording:C.t7i14 "Specified Disease/Procedure waiting period: Joint replacement surgeries" -> PART_OF Excl02.
- Knee demo (setup b and d, base b): C.t7i14 ranks 1; Excl02 (its PART_OF target) ranks 4.
- Protect demo (setup d, base b): top 10 still dominated by D.t17 numeric-start rows (not numeric-only, so serialisation kept); B.2.3 added via OVERRIDES from C.g3.3. Open issue.
- Edge QA sample: data/processed/edge_qa_after_fix.md (seed 7, 20 per type).
- Tests: 371 passed, 3 deselected. Updated test_link (container fan-out, table-below), test_refs (acronym/mismatch added; hyphen fixture gets a heading), test_segment (table-row fixture changed to an attribute header; list-grid and numeric-row tests added). No a0/a regression test needed changes.
- Deviations: base_setup set to b only for the setup-d runs (temporary edit, restored to a). docs/ not updated (out of scope): ARCHITECTURE still lists the old enums.

## STEP P1: reranker, setup c, expansion rel from the reranker, k-sweep
- Done: src/policycheck/retrieve/rerank.py (CrossEncoder BAAI/bge-reranker-base, lazy load, mps or cpu, max_length 512, batch 16, text cut to 2,000 chars, sigmoid scores; on-disk score cache under .cache/rerank/ keyed by sha256 of model, max_length, query, clause_id and clause text).
- Done: pipeline.py setup c (b per facet, rerank the fused top 30, per-facet order by reranker score, round-robin merge; RetrievalResult.rerank_scores, fused_per_facet, rerank cache counts, timings "rerank"); setup d on base c (expansion rel = reranker score, max over facets, then min-max over candidates). config: rerank block, expansion.base_setup default c.
- Done: trace/rank log (reranked_per_facet, fused_pool_clause_ids), metrics (recall@30 of fused pool, latency rows for sparse, fuse, rerank, expand, rerank cache counts), report (sweep table, rank-log reranked column), `eval sweep` (k_sweep.csv, traces_k<k>.jsonl, summary.md), `ask --setup c`, `rerank` debug command.
- Tests: tests/test_rerank.py, tests/test_retrieve_rerank.py, tests/test_eval_sweep.py, tests/test_eval_latency_p1.py added; tests/test_retrieve_pipeline.py fixture gained fake reranker and BM25 (default base is now c). Full suite: 405 passed, 3 deselected.
- Real check (no LLM; facets from --facets-file; reranker local): knee, setup c cold: rerank 7315 ms (model load + 90 pairs), warm: rerank 2.6 ms (90 cache hits). Setup c top 10 differs from b: C.t7i14 "Joint replacement surgeries" is b rank 1 and c rank 26 (c rank 11 inside its facet; reranker scores it 0.44 vs Excl02 0.93).
- Real check setup d (base c), knee: 2 expansions (A.g2.5 via USES_DEFINITION, B.1.1 via REFERS_TO rel 0.21), expand 4977 ms. Protect (hdfc-optima-secure, "Claim for non-medical expenses under the Protect Benefit"): 0 expansions; top 10 dominated by D.t17 numeric table rows (open issue carried from earlier runs).
- Deviations: rerank cache key includes max_length (in addition to the spec's model, query, clause id and text sha) so a max_length change cannot serve stale scores. Sweep takes no --facets-file (facets come from the LLM cache). Sweep on the dev split was run with --retrieval-only and scored nothing: cases.jsonl has no labelled dev cases yet. No live sweep run.

## STEP P2: answer trust (Part 0: P1 follow-ups; Part 1: quotes, reasoning, cost math, abstention, confidence, provenance)

STEP: P2 (Part 0 and Part 1)
DONE:
- Part 0a, PART_OF in-edges: `retrieve/expand.py` takes in-edges of type PART_OF into each primary (list items). At most `expansion.part_of_in_cap` (2) per primary, by relevance (reranker under base c, embedding otherwise). Via PART_OF, evidence = the list item text, path [primary, item]. `config.py`/`config.yaml`: `part_of_in_cap: 2`, PART_OF type cap 1 -> 2. `retrieve/pipeline.py`: under base c a list item is scored on its own heading (`clause_headings`), see deviations.
- Part 0b, graph cache: `index/graph.py` `load_graph` caches per policy_id; the version is (edge count, total edge text length), one cheap query per call. `clear_graph_cache()`.
- Part 0c: `tests/test_eval_runner_d.py` uses a fake reranker. `pyproject.toml`: marker `model`, addopts `-m 'not live and not model'`. One `model` test: `tests/test_eval_runner.py::test_retrieval_only_a0_recall_matches_a_direct_db_query` (real bge). `tests/test_label_helper.py` uses a fake encoder (it loaded bge before).
- `llm/prompt_files.py`: `prompt_version(name, prompts_dir)` = sha256(file text)[:12]. `llm/provenance.py`: `Provenance` (prompt versions for facets and verdict, model ids, sha256 of config.yaml, reasoning flag), recorded in every trace and in summary.md; `eval compare` prints them and warns on a prompt-version difference.
- `answer/verdict.py`: `ReasoningStep` (5 literal steps, note cut to 60 words), `VerdictOutput.reasoning` first in the schema; `VerdictOutputNoReasoning` for `answer.reasoning: false`; the prompt's steps section is dropped for the ablation. `llm/prompts/verdict.md` explains the 5 steps and the OVERRIDES/EXCEPTION_OF check.
- `answer/verify.py`: rapidfuzz partial_ratio on normalised text; >=90 verified, 75-90 partial, <75 failed. Failed quotes are not supporting; partial are kept. `CheckedFinding` in the trace.
- `answer/costmath.py`: `compute_cost(facts, params, clause_texts)` -> `CostResult` (payable_inr, deduction_inr, steps, assumptions, missing, reason). Waiting period, room-rent cap (min of the two caps, proportionate ratio on the whole bill), co-pay, sub-limit; rounding to the nearest rupee at each step.
- `answer/abstain.py`: gate1 (best primary reranker score < answer.tau 0.30: verdict call skipped), gate2 (model insufficient), gate3 (no supporting finding after verification). Gate results in the trace.
- `answer/confidence.py`: points rule in the docstring; High needs points >= 6 and max_rerank >= 0.60; abstained is Low.
- `answer/answer.py`: `answer_claim()` runs gates, verification, cost math and confidence. `eval/runner.py` and `cli.py ask` both use it.
- `answer/render.py`: `render_answer` in the order facts, clauses (+expansions), reasoning, verdict + confidence + gates, findings with [verified NN] marks, cost math, missing facts, timings + prompt versions.
- `eval/metrics.py`, `eval/report.py`: quote_verified_rate, abstention_rate, false_abstention_rate, payable_match (within 1%), calibration table; unsupported-answer part 2 uses verified quotes only.
- Tests: test_costmath.py, test_verify.py, test_abstain.py, test_confidence.py, test_prompt_version.py, test_reasoning_schema.py, test_expand_part_of.py, test_graph_cache.py, test_eval_p2_metrics.py, test_answer_cost.py. Changed: test_eval_runner.py (verbatim quote in the mock; checks the new trace fields), test_eval_runner_d.py (fake reranker), test_label_helper.py (fake encoder).
CHECKS:
- `uv run pytest -q -p no:warnings`: 465 passed, 4 deselected (3 live, 1 model). PASS
- `uv run pytest -q -p no:warnings -m model`: 1 passed (the real embedding model). PASS
- Knee setup d, retrieval-only, facets file: C.t7i14 "Joint replacement surgeries" via PART_OF -> Excl02 is in the expansions. PASS
- Costmath on the knee facts: 142857 then 114286 with a 20% co-pay (below). PASS
- Full `ask` with the verdict call replaced by a canned reply (scratch script outside the repo, no API key): output in the required order. PASS (pipeline only; the canned reply is not a model answer)
NUMBERS:
- Knee setup d, retrieval-only: expansions "C.t7i14 via PART_OF Excl02 | score 0.900 | rel 1.00", "C.t7i17 Hysterectomy via PART_OF Excl02 | score 0.532 | rel 0.18", "A.g2.5 via USES_DEFINITION B.1.1.1". 3 added, 165 tokens (before: 2 added, 381 tokens, with B.1.1 REFERS_TO).
- Expand stage, knee, warm, before: 11.3 and 12.4 ms. After: 11.5, 13.3 and 13.0, 15.8 ms (same order; the extra work is the reranker's cache hits on the new candidates).
- Expand stage, cold (first call in a process that needs new reranker pairs): 4.1 to 4.7 s, all the cross-encoder model load. That is the 5 s in the plan, and the graph cache does not change it.
- Graph load per call: rebuilt, 3.3 to 11.2 ms before; cached, 0.7 ms after (first call 4.1 ms).
- Costmath, knee facts (SI 500000, room rent 7000/day, cap 1% of SI, bill 200000 set by hand, proportionate note):
  room-rent allowance = min(1.0% of 500000) = 5000 per day
  proportionate deduction: ratio = 5000 / 7000 = 0.714286; 200000 * ratio = 142857 (deduction 57143)
  payable_inr 142857; with a 20% co-pay, round(142857 * 0.8) = 114286.
- Confidence and gates are only computed on the canned reply here, so no calibration number exists yet.
SKIPPED/DEVIATIONS:
- PART_OF list items under base c are scored on their own heading, not the full text. The full text (header line repeats the governing rule) ranked the siblings almost at random: for the specified-disease facet, Dilatation and curettage 0.162, Joint replacement 0.124. On the heading alone, Joint replacement scores 0.855 and the others about 0.003. The embedding path (bases a and b) still uses the full chunk text.
- type_caps PART_OF raised 1 -> 2 so that part_of_in_cap = 2 can apply (the cap is per type across all primaries).
- Side effect on the knee demo: the new list items push out REFERS_TO B.1.1 (Hospitalization Expenses), which was in the expansion before. Its normalised rel now falls under weak_min_rel or the budget. Not re-tuned.
- Gate1 needs reranker scores (setup c, or d on base c). Setups a, b and d on base a/b record it as not evaluated.
- Supporting findings = verified + partial quotes; the unsupported-answer rate counts verified only (as asked). Quote metrics use the checked list.
- Costmath: the proportionate ratio is applied to the whole bill (assumption recorded). A room-rent excess with no proportionate wording gives payable None (missing), not a guess. Sanity check: numbers not found verbatim in the clause text are listed as assumptions (loose: "1" matches any 1).
- tau = 0.30 is a starting value, not tuned on dev (no labelled dev cases yet).
- answer.reasoning false removes the steps section from the prompt as well as the schema field (so the ablation changes the prompt too). The trace records reasoning_enabled.
- Prompt versions recorded: facets and verdict (the two prompts the eval path loads); link_exception is an ingest prompt.
- No live LLM call (no API key). The reasoning on/off ablation, the verdict quality and the confidence calibration are not measured.
- tests/test_eval_runner.py's a0 integration test (real bge) is now deselected by default (the `model` marker), so the default run no longer loads the embedding model.
QUESTIONS: none

## STEP P4: product API and web app (2026-12-03)
- DONE: src/policycheck/api/{app.py, ask.py, answer_cache.py, __init__.py}; FastAPI routes GET /api/policies, GET /api/clause/{id}, POST /api/ask (SSE: facts, clauses, expansions, reasoning, verdict, cost, done; error {stage, message}), POST /api/compare.
- DONE: facts-keyed exact answer cache (.cache/answers/), key = sha256 of facts, policy, setup, prompt versions, config hash, clause-table version (count + max-id hash). Scenario text is not in the key (semantic cache banned; comment in answer_cache.py).
- DONE: web/ (Vite + React + TS): Check a claim view (policy, setup, scenario, examples, staged progress, verdict card, findings with quote marks and clause drawer, clauses, dependency expansions, reasoning, cost table, facts) and Compare policies view. Plain CSS, light/dark, checked at 375 px.
- DONE: deps fastapi, uvicorn (runtime), httpx (dev). .gitignore: web/node_modules/, web/dist/, .cache/answers/. README: "Run the app" section.
- CHECKS: tests/test_api.py 14 passed (run alone). Real run: /api/policies lists 6; POST /api/ask hdfc-optima-secure, setup d, facets from data/cases/demo_facets_knee.json streamed facts, clauses (5), expansions (3 + 4 inline notes), then error {stage: verdict, message: "LLM not configured: set ANTHROPIC_API_KEY"}. npm run build: tsc -b && vite build succeeded.
- DEVIATIONS: the facets are not in the cache key (the spec lists facts only), so two scenarios with identical facts but different facet queries share a cached answer; the replay shows the facets stored with the first answer. Verdict/cost/reasoning events are emitted together after the single answer_claim call, not during it. Without ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN) the API never calls the SDK; the SDK's profile login is not detected.
- NOTE: full suite on this run gave 8 failures in tests/test_eval_metrics.py, test_eval_p2_metrics.py and test_eval_report.py. They come from the other agent's in-progress edits to eval/ (metrics/report), not from P4 files. Not edited.
QUESTIONS: none

## STEP P3: evaluation (gap metrics, baselines, judge, statistics, repeats, table) (2026-12-03)
- DONE: src/policycheck/eval/gap.py: Phase-0 gap (N = gold + dependencies; R = final context; G = one-hop graph neighbours of the primaries, out-edges plus in-edges of OVERRIDES, EXCEPTION_OF, PART_OF). Missed, recoverable, noise, taxonomy by clause_type and by reachability, and the go/no-go line in every summary.md. The trace carries primary_clause_ids, gap_neighbour_ids and clause_types, so a saved run is re-scored without the DB.
- DONE: baselines/tokenmatch.py (tm: setup c, final_k raised until the bge-token count reaches setup d's context; target from --match-run or computed by running d; cap tm_cap_k), baselines/longcontext.py (lc: all wording clauses in clauses.jsonl order, one block with cache_control, 150k warning), baselines/agentic.py (agent: setup c primaries plus get_clause and search_clauses; manual loop; tool_choice auto; 8-call cap; one user message per turn of results), baselines/tokens.py.
- DONE: llm/client.py: create_turn (tool turns through the gateway, logged, cached by request), list-valued user content for call_structured, bypass_cache_roles context manager (repeats bypass the verdict role only; facets stay cached).
- DONE: eval/judge.py (role judge: claim split, per-claim faithfulness against the cited clauses only, sufficient_context; refuses a judge equal to the verdict model; judge.jsonl and the judge section of summary.md), eval/agreement.py (seeded judge_sample.csv with an empty human column; percent agreement and Cohen's kappa per judge type).
- DONE: eval/stats.py (seeded percentile bootstrap, 1000 resamples; CIs on recall@5/10, verdict accuracy, citation P/R, unsupported rate, exception recall; paired difference with significance when the CI excludes 0), eval/repeats.py (mean ± sample sd), eval/table.py (results table; "no labelled cases").
- DONE: runner accepts tm, lc, agent; CLI: eval --setup tm|lc|agent, --match-run, --repeats N, and the subcommands judge, judge-sample, agreement, table. compare prints paired differences against the first run. config.yaml: eval section.
- CHECKS: uv run pytest -q -p no:warnings -> 552 passed, 4 deselected (baseline before P3: 479 passed). New tests: test_eval_gap, test_baseline_tokenmatch, test_baseline_longcontext, test_baseline_agentic (fake SDK), test_eval_judge, test_eval_agreement, test_eval_stats, test_eval_repeats, test_eval_table, test_eval_report_p3.
- CHECKS: `policycheck eval --setup c --split dev --include-drafts --dry-run` -> 3 draft traces, status dry_run, no LLM, no summary. `policycheck eval table` with no runs -> "no labelled cases".
- CHECKS: `policycheck eval --setup lc --split dev --include-drafts --retrieval-only` (real DB, no LLM): 3 traces ok; context 353 wording clauses of hdfc-optima-secure in clauses.jsonl order, 34119 bge tokens (under 150000, no warning).
- NUMBERS: lc context 353 clauses, 34119 tokens (real command). Kappa example: 4 of 6 agree, kappa 0.333 (hand computed, test).
- SKIPPED/DEVIATIONS:
  - No live LLM call anywhere (no API key). tm, lc and agent verdicts, the judge and repeats are tested with mocks only; no live test marker was added.
  - tm: the merged list holds pool_k (30) clauses, so the effective cap is min(40, 30). tm starts at final_k (5) and only raises it, as specified, so a case whose setup c context already has more tokens than setup d keeps k = 5 (overshoot, not lowered).
  - lc: no retrieval and no facets call, so no facts and no cost math (the payable match counts as a miss, as for a0). Recall@k is not defined for lc (metrics return None). Document order comes from data/processed/clauses.jsonl (the DB has no ordinal column).
  - agent: when gate 1 would abstain, no tool loop runs. In --retrieval-only runs agent behaves as c. The tool-loop turns are cached like other calls; repeats bypass them.
  - repeats bypass is a process-level context manager, not a Settings field, because call_structured reads settings through load_settings().
  - judge-sample --n is the total, split evenly between faithfulness and sufficient_context (not n per type). --runs takes a repeated flag or a comma list, not space-separated ids.
  - gap go/no-go threshold (eval.gap_go_threshold = 0.5) is a placeholder, not a decided value.
  - tests/test_eval_report.py: the expected recall@5 cell now carries its CI ("100.0% [100.0, 100.0]"), as the spec requires CIs on headline shares.
  - Not touched: docs/, agent/, api/, web/, pyproject.toml, uv.lock, .gitignore, README.md, tests/test_review_s1_s3.py, tests/test_markers.py. (pyproject.toml and uv.lock show changes from the parallel agent, not from P3.)
- QUESTIONS: none

## STEP S1-S3 SUFFICIENCY (2026-12-03)
- DONE S1 (signal and gate, setup d): src/policycheck/answer/sufficiency.py (deterministic pre-checks: facet coverage on per-facet reranker scores, exclusion overrides via OVERRIDES/EXCEPTION_OF in-edges, list items via PART_OF; LLM rater role "sufficiency" with typed gaps primary/definition/exception/table/list_item and fact; decision and stage). src/policycheck/answer/abstain.py gate4_sufficiency (signal never changes the verdict; gate fires before the verdict call). src/policycheck/answer/answer.py takes a sufficiency hook (runs after gate 1). src/policycheck/llm/prompts/sufficiency.md (versioned). config.py / config.yaml: suff block (mode "off" by default, min_rerank 0.30, repair_max_clauses 4, repair_max_tokens 1500, rater_role sufficiency, prechecks/rater switches), models.sufficiency claude-haiku-5-5, effort.sufficiency low. llm/client.py role "sufficiency". llm/provenance.py records the sufficiency prompt only when the check runs.
- DONE S2 (typed repair, setup s): src/policycheck/retrieve/repair.py (definition: term_index then USES_DEFINITION; exception: hints, OVERRIDES/EXCEPTION_OF in-edges, restricted hybrid+rerank search; table: LIMITED_BY_TABLE/PART_OF out-edges then table search; list_item: PART_OF in-edges, reranked when more than 3; primary: hints then search; budget caps; one round). Setup s = d + gate + repair (eval runner, CLI, API). API SSE event sufficiency between expansions and reasoning. web/src/types.ts and CheckView.tsx: "Check sufficiency" stage and SufficiencyCard.
- DONE S3: src/policycheck/eval/suffmetrics.py (gate 4 fire and false-abstention rates, repair success and precision, context recall before/after, gap-link recovered share, rater calls, latency, cost), src/policycheck/eval/selective.py (selective curve: tau in 0.2/0.3/0.4/0.5 x suff off/on, from traces; unknown cases reported), eval/metrics.py (Metrics.sufficiency, Metrics.selective), eval/report.py (Sufficiency section in summary.md), eval/table.py (4 new columns), eval/agreement.py + cli (judge-sample --rater writes rater_sample.csv; agreement includes the rater row).
- CLI: policycheck ask --setup s, with --facets-file and --retrieval-only (prints the deterministic pre-checks only).
- TESTS: tests/test_sufficiency.py, tests/test_repair.py, tests/test_api_sufficiency.py, tests/test_eval_runner_s.py, tests/test_eval_sufficiency.py, tests/test_cli_sufficiency.py. Live (skipped by default): test_sufficiency_rater_live_returns_a_typed_output (the one new LLM path).
- CHECKS: uv run pytest -q -p no:warnings after S1: 586 passed, 5 deselected. After S2: 608 passed, 5 deselected. After S3: 621 passed, 5 deselected. Final: 631 passed, 5 deselected.
- CHECKS: cd web && npm run build exits 0 (tsc -b and vite build).
- CHECKS (real, no LLM): policycheck ask --policy hdfc-optima-secure --setup s --retrieval-only --facets-file data/cases/demo_facets_knee.json "...": pre-checks facet_coverage ok (3 of 3), exclusion_override ok (0 checked), list_item_rule ok (2 checked, 0 without rule).
- CHECKS (real, no LLM): same with data/cases/demo_facets_protect.json: facet_coverage ok (1 of 1), exclusion_override ok (1 checked, 0 without override), list_item_rule ok (0 checked).
- NUMBERS: the two pre-check counts above are from the real command output. No accuracy or repair numbers exist yet (no LLM run, no dev labels).
- SKIPPED / DEVIATIONS:
  - Ablation rows (prechecks only, rater only, d + gate without repair, token-matched) are not run. The switches exist (suff.prechecks, suff.rater, suff.mode) but running them needs LLM calls and labelled dev cases.
  - The check runs only on setups d and s. Other setups never get a hook, so their verdicts are unchanged even when suff.mode is signal or gate.
  - Regression: the existing 552 tests are unchanged and pass. For setups a0..agent with mode off there is no new code path (hook is None; gates unchanged, no sufficiency prompt in provenance). No baseline trace was re-generated, so the byte comparison of trace files is not done; the traces gain a null sufficiency key.
  - Rater output schema has no hint field (RaterMissing); hints come only from the graph checks.
  - eval sweep does not accept setup s (it accepts a0..d only).
  - Rater agreement with human labels is wired (judge-sample --rater, agreement) but there are no human labels yet.
  - Selective curve: coverage = answered / (answered + abstained); cases without a verdict call in the trace are unknown at that tau and are not counted (no re-run).
  - Pre-checks need per-facet reranker scores, so they are not evaluated on base a or b.
- QUESTIONS: none
