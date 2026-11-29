# Review: S1–S3 (Claude, 2026-11-29)

**Verdict: S1 and S2 are accepted. S3 is NOT accepted yet.** The cleaning works on easy pages, but 4 defects would corrupt S4 (clause splitting) and every number after it. The fixes are small.

Evidence: `tests/test_review_s1_s3.py` (22 tests written by the reviewer). Result: **31 passed, 10 failed** across the whole suite (all 19 of the agent's own tests pass).

## What's good
- Rule compliance is clean:
  - Python 3.12 pinned, no banned dependencies, PDFs and processed data git-ignored.
  - When port 5433 clashed, the agent asked instead of silently moving the port. That's exactly the behaviour we want.
- S2 fetch is correct. The verify-before-fetch order is right, rows marked "do not auto-refetch" are respected, and the `.part` file is cleaned up on failure. Tests cover a tampered file.
- S3 reported the 80–100% character-ratio check failure honestly, explained the cause (`sort=True` space padding), and added a whitespace-normalised column instead of hiding it. Accepted as a deviation.
- Excl codes and `%` signs survive cleaning in all 9 documents (test passes).
- Cleaning is deterministic (test passes).

## Findings (must fix before S4)

| # | Severity | Finding | Evidence | Why it matters |
|---|---|---|---|---|
| F1 | **High** | **Multi-line footers survive.** C2 only looks at the first and last 3 non-empty lines, but ICICI's footer is 6 lines and Tata's and Bajaj's are 4–5. | Footer text remains on 97/97 ICICI wording pages, 60/60 Tata, 32/32 Bajaj, 16/16 ICICI CIS (`test_no_repeated_boilerplate_line_survives`, `test_c2_removes_every_line_of_a_six_line_footer`) | The insurer address, CIN and UIN get glued onto the last clause of every page. They pollute embeddings and BM25 for about 200 pages. |
| F2 | **High** | **Two-column pages are interleaved.** ABHI prints the policy text beside a "Simpler version" column on 8 pages (15–20, 26–27); `sort=True` merges the two columns line by line. | `...legal represen- If the Company pays any amount for a claim to tative or assignee...` (ABHI E.1.16). 17 interleaved blocks, mostly ABHI (`test_two_column_pages_keep_each_block_contiguous`) | The text is garbled, so the clause can't be cited or quoted. Those pages hold general conditions (E section). |
| F3 | **High** | **Quantity lines are treated as clause markers.** C6's numbered-marker regex `^\d{1,2}...[.)]?\s+\S` matches "36 months prior to…", "30 days of discharge", "24 consecutive hours". Those lines are never unwrapped. | 30 lines in the corpus (`test_no_line_starts_with_a_wrapped_quantity` + 2 unit tests) | S4 uses the same marker, so each becomes a fake clause "36", "30", "24", and waiting-period text gets cut in half. This is the worst possible place for that to happen. |
| F4 | Medium | **"A " is read as lettered section A.** The marker `^[A-H](?:\.\d+){0,3}[\s.)\-–]+\S` allows zero numeric parts, so "A registered nominee…" or "A hospital means…" counts as structural. | `test_article_A_after_lowercase_line_is_unwrapped`; 16 corpus lines start "A x…" | Lines don't unwrap, and in S4 they'd become section "A". (The same bug is in the S4 spec I wrote; it's fixed in V1_PLAN.md now.) |
| F5 | Medium | **A hyphen break before a capital letter leaves "Pre- Existing".** C5 only joins when the next line starts lowercase. "Non-\nNetwork" and "Pre-\nExisting" go to C6, which joins them with a space. | 29 artifacts: `Pre- Existing` (HDFC), `Self- inflicted`, `pre- authorization` (ABHI), `co- payment` (Bajaj), `Non- Network` (ICICI) | "Pre-Existing Disease" is a defined term. With a stray space, term matching (S5) and BM25 (V2) miss it. |

## Notes for S4 (not S3 defects)
- N1. **Wording tables aren't extracted.** HDFC pages 50–51 hold plan-variant tables (pre-hospitalisation days and limits by plan), and they come out as flattened number soup: "60 days 1.5 Pre-Hospitalization 60 days 60 days…". Run `find_tables()` on wording pages too, and emit rows as `table_row` clauses the way the CIS does.
- N2. **Clauses cross page boundaries.** 29/56 ABHI pages and 25/53 HDFC pages end mid-sentence. S4 must join the last paragraph of page N with the first of page N+1 when page N's text doesn't end with `.`, `:` or `;`, while keeping `page_start` and `page_end`.
- N3. **doc_type naming.** The manifest uses `wording`/`cis`, while ARCHITECTURE.md said `pw`. Decision: **use `wording`**; clause_id = `{policy_id}:wording:{section_no}`. The docs are updated.
- N4. Insurance Ombudsman address annexures (HDFC pp. 46–48 and similar) are two-column too. They're not claim content: tag them `clause_type=other` and don't spend effort on them.
- N5. "Code- Excl01" (with a space) is how the source PDF prints it. That's fine; the M1 regex already allows `Code[\s-]*`.

## Fix prompt for the agent (paste as-is)

```
STEP S3-FIX: Fix the cleaning defects from agent/REVIEW_S1_S3.md. Do not start S4.
The reviewer added tests/test_review_s1_s3.py. All of it must pass. Do not edit or weaken those tests. If you believe a test is wrong, STOP and explain why.

F1 Header/footer detection (C2): replace the "first/last 3 non-empty lines" window with a position-based rule. Use pymupdf text blocks with their bbox: a block whose top is in the top 8% of the page height, or whose bottom is in the bottom 10%, is an edge candidate. Normalise each LINE of an edge candidate as before, and lines appearing on >= 40% of pages are boilerplate. Keep the text-only fallback (now with a window of 6 lines) for unit tests that have no bbox. This means extract.py must keep per-page block info (bbox + text) alongside text_raw. Store it in memory only; don't write it to jsonl.

F2 Column-aware extraction: for each page, detect side-by-side text: at least 2 blocks entirely in the left 55% and at least 2 entirely in the right 45%, with a vertical overlap > 5pt. On such pages, build the page text from blocks ordered column by column: left column top-to-bottom, then right column top-to-bottom (full-width blocks stay in reading order by y). On other pages keep the current get_text("text", sort=True). Log the page numbers handled as two-column in cleaning_report.md. For ABHI's "Simpler version" column: keep it, but prefix that column's text with the line "[Simpler version]" so S4 can tag or drop it.

F3 + F4 Clause-marker regexes, used by C6 now and by S4 later. Put them in ONE module, src/policycheck/ingest/markers.py, and import them in both places:
  M1 exclusion code: r"^(?:.*?)(?:Code[\s-]*)?(Excl\s?\d{2})\b"   (unchanged)
  M2 lettered section: r"^([A-H](?:\.\d+){1,3})[\s.)\-–]+\S"  OR  r"^([A-H])[.)]\s+[A-Z]"   (a lone letter needs "." or ")" plus an uppercase word)
  M3 numbered: r"^(\d{1,2}(?:\.\d{1,2}){1,3})\.?\s+[A-Z(]"  OR  r"^(\d{1,2})[.)]\s+[A-Z(\"']"   (a bare integer needs "." or ")" and then an uppercase/quote/paren)
  M3 must also NOT match when the token after the number is a unit: days|months|years|hours|lakhs?|crores?|%|consecutive (case-insensitive) — add a negative lookahead.
F5 Hyphenation (C5): also join when the next line starts uppercase, if the left fragment is in KEEP_HYPHEN_PREFIXES (case-insensitive) or the left fragment starts uppercase (e.g. "Pre-\nExisting" -> "Pre-Existing", "Non-\nNetwork" -> "Non-Network"). Then add a final pass C8 that rewrites r"\b(pre|post|co|non|self|sub|day|in|toll)- (?=[A-Za-z])" (case-insensitive) to remove the space, preserving case.

Then rerun `policycheck ingest clean`, regenerate cleaning_report.md, and report:
- uv run pytest -q (all tests, including the reviewer's)
- per document: chars before (ws_norm) and after, hf_removed, two-column pages handled
- the 5 reviewer corpus metrics: surviving boilerplate lines, quantity-start lines, hyphen artifacts, interleaved blocks, Excl/% survival
Then STOP for review.
```
