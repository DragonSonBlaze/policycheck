# PolicyCheck V1: Execution Plan for a Coding Agent

**How to use this file:**
- Give the agent **Prompt 0 (Master)** once at the start of the session.
- Then give it the step prompts **S1 → S10 one at a time**.
- After each step, the agent must stop and report, as described in "Report format".
- Steps marked **[CHECKPOINT]** wait for Claude's or Manav's review before the next step starts.

V1 goal: a clean clause corpus from 6 policies (9 PDFs), a working CLI `ask`, and an evaluation harness that produces the first dev-split numbers for setups **a0** and **a**.

Read first: `docs/ARCHITECTURE.md`, `docs/ASSUMPTIONS.md`, `docs/ROADMAP.md`, `data/manifest.csv`.

---

## Prompt 0: Master (give once)

```
You are implementing V1 of PolicyCheck, a Python project that checks Indian health-insurance claims against policy wordings using retrieval + an LLM. The repo root is /Users/manav/Downloads/resume/policycheck. Read docs/ARCHITECTURE.md, docs/ASSUMPTIONS.md, docs/ROADMAP.md and data/manifest.csv before writing any code.

HARD RULES (breaking any of these means the work is rejected):
1. Never invent gold labels, verdicts, clause IDs or numbers for evaluation cases. You build the tools; Manav writes the labels.
2. Never commit or copy PDFs outside data/raw/. data/raw/ and data/processed/ are git-ignored.
3. No LangChain, no LlamaIndex, no vector DB other than Postgres+pgvector, no CI config, no monitoring, no cloud, no Kubernetes/Terraform. Docker is allowed only for Postgres.
4. Python 3.12 via uv (`uv init`, `uv add`). Do not use the system Python 3.14.
5. Disk is tight (~8 GB free). Only download these models: BAAI/bge-base-en-v1.5 (V1) and later BAAI/bge-reranker-base (V2). Nothing else.
6. LLM calls go ONLY through src/policycheck/llm/client.py (built in S6). Use the official `anthropic` Python SDK and structured outputs via `client.messages.parse(..., output_format=<PydanticModel>)`. Do NOT pass `temperature`, `top_p` or `top_k` (current models reject them). Model IDs come from config.yaml; never hard-code them elsewhere. Use the exact IDs: claude-haiku-5-5, claude-opus-5-5, claude-sonnet-5-5.
7. Every module gets pytest tests. Run `uv run pytest -q` before reporting. Never report a step done with failing tests.
8. Never print or log the API key. Read credentials the SDK way (ANTHROPIC_API_KEY env or `ant auth login` profile).
9. If a spec is ambiguous or a check fails in a way you can't fix in 2 attempts, STOP and report the question. Do not guess silently, and do not weaken a test to make it pass.
10. Keep functions small and typed (type hints + pydantic models for data that crosses modules). No notebooks.

After EACH step, append to RUNLOG.md and reply using exactly this report format:
  STEP: <id>
  DONE: <bullets of what exists now, with file paths>
  CHECKS: <each acceptance check: PASS/FAIL + evidence (command + key output lines)>
  NUMBERS: <only numbers printed by a real command; else "none">
  SKIPPED/DEVIATIONS: <anything not done as specified, and why>
  QUESTIONS: <blocking questions, or "none">
Then stop and wait for the next step.
```

---

## Target layout (created over the steps)

```
policycheck/
  pyproject.toml  uv.lock  config.yaml  .env.example  .gitignore  docker-compose.yml  RUNLOG.md  README.md
  data/manifest.csv  data/raw/*.pdf (ignored)  data/processed/ (ignored)  data/cases/cases.jsonl
  src/policycheck/
    config.py
    ingest/  fetch.py  extract.py  clean.py  segment.py  refs.py  chunk.py  rules/<policy_id>.yaml
    index/   db.py  schema.sql  embed.py  load.py
    llm/     client.py  cache.py  prompts/facets.md  prompts/verdict.md
    retrieve/ facets.py  dense.py  merge.py  pipeline.py
    answer/  verdict.py
    eval/    cases.py  runner.py  metrics.py  report.py
    cli.py
  tests/  (mirrors src; fixtures/ holds small text snippets, never whole PDFs)
  results/<run_id>/  (ignored except summary.md)
```

---

## S1: Scaffold

```
STEP S1: Project scaffold.
Do:
- `uv init --package policycheck` inside the repo root (keep existing docs/, data/, agent/). Pin Python 3.12 (`uv python pin 3.12`).
- Add deps: pymupdf, rapidfuzz, pydantic, pyyaml, typer, psycopg[binary], pgvector, numpy, sentence-transformers, anthropic, python-dotenv. Do NOT add tiktoken; count tokens with the bge tokenizer. Dev deps: pytest.
- .gitignore: data/raw/, data/processed/, results/*/ except results/*/summary.md, .env, .cache/, __pycache__, .venv.
- .env.example with ANTHROPIC_API_KEY= and DATABASE_URL=postgresql://policycheck:policycheck@localhost:5433/policycheck
- docker-compose.yml: one service, image pgvector/pgvector:pg16, port 5433:5432, named volume, user/password/db = policycheck.
- config.yaml with keys:
    models: {facets: claude-haiku-5-5, verdict: claude-opus-5-5, judge: claude-sonnet-5-5}
    effort: {facets: low, verdict: medium}
    embedding: {model: BAAI/bge-base-en-v1.5, dim: 768, query_prefix: "Represent this sentence for searching relevant passages: "}
    retrieval: {pool_k: 30, final_k: 5, max_facets: 6}
    chunk: {max_tokens: 400}
    paths: {raw: data/raw, processed: data/processed, cases: data/cases/cases.jsonl, results: results, llm_cache: .cache/llm}
- src/policycheck/config.py: load config.yaml + .env into a pydantic Settings object.
- cli.py with typer app `policycheck` and placeholder commands: ingest, index, ask, eval, label-helper (each prints "not implemented").
- git init + first commit (only if the repo isn't already a git repo).
Acceptance checks:
- `uv run policycheck --help` lists the 5 commands.
- `docker compose up -d` then `docker compose exec db psql -U policycheck -c "select 1"` works.
- `uv run pytest -q` passes (add a trivial config-loading test).
- `git status` shows no PDFs staged.
```

---

## S2: Fetch and verify the corpus

```
STEP S2: Manifest-driven fetch + verify.
Inputs: data/manifest.csv (columns: policy_id,insurer,product,doc_type,uin,file,pages,sha256,source_url,downloaded,status).
Do (src/policycheck/ingest/fetch.py + CLI `policycheck ingest fetch`):
- For each row: if data/<file> exists, compute sha256 and compare with the manifest. Mismatch → error listing the file. Missing + status starts with "deferred" or "pending" → print "MISSING (deferred): <url>" and continue. Missing + status contains "do not auto-refetch" → print "MISSING (manual download needed): <url>" and never fetch it. Missing + status ok → try downloading from source_url with a normal browser User-Agent, verify the sha256, and fail loudly on mismatch.
- Never retry more than once, never bypass 403/CAPTCHA pages, never fetch from mirrors (only manifest URLs).
- Output a table: policy_id, doc_type, status (OK / MISSING / SHA_MISMATCH), pages.
Acceptance checks:
- With the current data/raw contents: 9 files OK (6 wordings + 3 CIS), 2 MISSING (Niva Bupa x2, deferred).
- A test that a tampered file (temp copy with one byte changed) is reported as SHA_MISMATCH.
Note: if Manav later drops the Niva/ICICI PDFs into data/raw, he fills in their sha256/uin/pages in the manifest; the fetch step must then report them OK.
```

---

## S3: Extract + clean (most important step) [CHECKPOINT]

```
STEP S3: Text extraction and cleaning.
Do (ingest/extract.py, ingest/clean.py, CLI `policycheck ingest clean`):

EXTRACT
- PyMuPDF (`import pymupdf`, not `fitz`). Per page, get text with `page.get_text("text", sort=True)`. Keep page numbers (1-based).
- For doc_type=cis, ALSO run `page.find_tables()`. Keep each table row as a list of cell strings with its page number (used in S4 to build cis_row clauses).
- Read the UIN from the text with regex r"[A-Z]{3,5}HLIP\d{5}V\d{6}" (after removing spaces) and compare it with the manifest UIN. On mismatch, warn; don't fail.

CLEAN (apply in this order; each rule is a separate small function with its own unit test using a short fixture string):
 C1. Unicode: NFKC normalize (fixes ligatures like "ﬁ" → "fi"), replace non-breaking spaces with spaces, curly quotes → straight, en/em dash → "-", "•"/"" bullets → "- ". Keep "₹" (NFKC keeps it; assert that in a test).
 C2. Repeated header/footer lines: normalise each line (lowercase, digits removed, whitespace collapsed). Any normalised line that appears on >= 40% of a document's pages AND is in the first 3 or last 3 lines of those pages is boilerplate: remove it everywhere. Log the removed lines and their counts. Known examples in this corpus: Tata AIG's contact line "1800 266 7780/1800 22 9966 (For Senior Citizens) • Email: ... IRDA of India Registration ...", United India's "1 | P a g e".
 C3. Page-number lines: drop lines matching r"^\s*\d+\s*\|\s*P\s*a\s*g\s*e\s*$", r"^\s*Page\s+\d+(\s+of\s+\d+)?\s*$", r"^\s*\d{1,3}\s*$".
 C4. Table of contents: drop lines with dot leaders followed by a page number (r"\.{4,}\s*\d+\s*$"). If >= 5 such lines sit on one page, drop that whole page's text block and log it.
 C5. Hyphenation at line end: if a line ends with "-" and the next line starts with a lowercase letter, join them. Keep the hyphen if the left fragment (lowercased) is in {pre, post, co, non, sub, day, in, re, self, multi, inter, intra, semi, well, long, short}; otherwise drop it. Tests: "pre-\nexisting" → "pre-existing"; "hospi-\ntalisation" → "hospitalisation".
 C6. Line unwrapping: join a line to the previous one with a single space UNLESS the line (stripped) starts with a clause marker (see S4 markers), a bullet "- ", a roman sub-item r"^\(?[ivxlc]+\)", a lettered sub-item r"^\(?[a-z]\)", or the previous line ends with ":" / "." AND the line starts with an uppercase letter. Keep blank lines as paragraph breaks.
 C7. Whitespace: collapse runs of spaces/tabs to one, strip lines, collapse 3+ blank lines to 1.
Output: data/processed/<policy_id>__<doc_type>.pages.jsonl, one record per page: {policy_id, doc_type, page, text_clean, tables (cis only)}.
Also write data/processed/cleaning_report.md: per document, chars before/after, number of removed header/footer lines (listing the 10 most frequent), TOC pages dropped, UIN check result.

Acceptance checks:
- All 9 available documents process without error.
- The grep check finds 0 occurrences of "ﬁ", "ﬂ", "| P a g e", and Tata's "IRDA of India Registration" footer line in data/processed/*.pages.jsonl.
- Chars after cleaning are between 80% and 100% of chars before, for every document (report the numbers).
- Unit tests for C1–C7 pass (at least 2 cases per rule, including one "must NOT change" case).
- Print 3 random cleaned paragraphs per document into the report for human eyeballing.
STOP after this step: Claude reviews cleaning_report.md and the code.
```

---

## S4: Segment into clauses [CHECKPOINT]

```
STEP S4: Clause segmentation + clause typing.
Do (ingest/segment.py, ingest/rules/<policy_id>.yaml, CLI `policycheck ingest segment`):
Input: the *.pages.jsonl files from S3. Output: data/processed/clauses.jsonl, one Clause per line:
  {clause_id, policy_id, doc_type, section_no, section_path, heading, text, page_start, page_end,
   clause_type, defines_term, refs_raw: [], refs_out: []}

Clause markers: import them from src/policycheck/ingest/markers.py (created in S3-FIX; the same regexes C6 uses). Summary:
  M1 exclusion code:   r"^(?:.*?)(?:Code[\s-]*)?(Excl\s?\d{2})\b"  → section_no = "Excl01".."Excl18" (normalised, no space)
  M2 lettered section: r"^([A-H](?:\.\d+){1,3})[\s.)\-–]+\S" or r"^([A-H])[.)]\s+[A-Z]"   (a lone letter needs "." or ")"; "A hospital means" is NOT a marker)
  M3 numbered:         r"^(\d{1,2}(?:\.\d{1,2}){1,3})\.?\s+[A-Z(]" or r"^(\d{1,2})[.)]\s+[A-Z(\"']", with a negative lookahead for units (days|months|years|hours|lakhs?|crores?|%|consecutive)   ("36 months prior to…" is NOT a marker)
Roman (i), (ii) and lettered (a), (b) sub-items NEVER start a new clause: they stay inside their parent clause.

Hierarchy:
- Keep a stack of open sections. A lettered section "C.2" closes "C.2.x" children. A numbered item that appears inside a lettered section (e.g. definition "22." inside "B.1") gets section_no = parent + "." + number ("B.1.22"), so IDs stay unique.
- section_path = " > ".join of ancestor headings' section_nos.
- clause_id = f"{policy_id}:{doc_type}:{section_no}"  (doc_type is 'wording' or 'cis', as in the manifest). If a duplicate occurs, append "#2", "#3" and log it (duplicates above 2% of clauses fail the check).
- heading = text after the marker up to the first ":" or line end (max 120 chars); text = full clause body including the heading line.

Per-insurer overrides: ingest/rules/<policy_id>.yaml may set {extra_markers: [...regex], disable_markers: [M3], section_aliases: {...}, skip_pages: [...]}. Start with an empty file per policy and add overrides only when a check below fails. Document every override with a comment explaining which text forced it.

Cross-page joins: if page N's text does not end with '.', ':' or ';', join its last paragraph with the first paragraph of page N+1 (page_start=N, page_end=N+1) unless that paragraph starts with a marker.
Wording tables: also run find_tables() on wording pages; emit each row as a clause with clause_type=table_row (section_no = f"{parent}.t{table}r{row}").
Pages tagged "[Simpler version]" (ABHI): keep that text in a separate clause with clause_type=other and heading "Simpler version"; it is never a required gold citation.

CIS documents: build one clause per table row (clause_type = cis_row, section_no = f"row{n}", heading = first cell, text = " | ".join(cells)). If no tables are found on a page, fall back to the text markers.

clause_type (rules first; nothing here uses an LLM):
  definition  - inside a section whose heading contains "Definition", or the text matches r"^[^:]{2,60}:\s*means\b"/r"\bmeans\b" in the first 150 chars
  exclusion   - section_no starts with "Excl" or the heading/path contains "Exclusion"
  waiting_period - heading/text first 200 chars contain "waiting period"
  sublimit    - "sub-limit"|"sublimit"|"limit of" + ("room"|"ICU"|"cataract"|"%")
  copay       - "co-pay"|"copay"|"co-payment"
  claims_process - heading contains "Claim" and ("procedure"|"process"|"intimation"|"documents")
  benefit     - heading/path contains "Benefit"|"Cover"|"Coverage"|"Expenses"
  condition   - heading/path contains "Condition"|"Terms"
  other       - otherwise
  Precedence when several match: definition > exclusion > waiting_period > copay > sublimit > claims_process > benefit > condition > other.
defines_term: for definitions, the term before ":"/"means", stripped of a leading number. E.g. "Pre-Existing Disease".

Write data/processed/segmentation_report.md with, per document:
- clause counts by clause_type; min/median/max clause length (in bge tokens);
- the 10 longest and 10 shortest clauses (id + first 80 chars);
- which Excl01..Excl18 codes were found and which are missing;
- the number of definition clauses, with the first 10 defines_term values;
- duplicate-ID count;
- REVIEW SAMPLE: for hdfc-optima-secure and bajaj-health-guard, 25 random clauses printed in full (id, path, type, page, text) so Manav can hand-check segmentation.

Acceptance checks (per wording document):
- Between 80 and 700 NON-table clauses (table_row and cis_row excluded; annexure tables can add hundreds of rows).
- At least 15 of the 18 Excl codes detected (list the missing ones).
- At least 25 definition clauses with defines_term set.
- Less than 3% of clauses under 40 characters; no clause over 1500 bge tokens except cis_row.
- Duplicate IDs at or under 2%.
- Every clause has page_start ≤ page_end and non-empty text.
- Unit tests with small synthetic text fixtures for M1–M3, sub-item non-splitting, ID composition and duplicate handling.
STOP: Manav hand-checks the 50 review-sample clauses; Claude reviews the code and report.
```

---

## S5: References, term index, chunks

```
STEP S5: Cross-reference extraction (stored for V3), term index, chunking.
Do (ingest/refs.py, ingest/chunk.py, CLI `policycheck ingest refs` and `policycheck ingest chunk`):

REFS (stored now, used in V3)
- Raw patterns over each clause text:
  R1 r"\b(?:Section|section|Clause|clause|Sr\.?\s?No\.?|point)\s+([A-H]?\.?\d+(?:\.\d+){0,3})"
  R2 r"\b(?:Code[\s-]*)?Excl\s?(\d{2})\b"
  R3 r"\bas defined (?:in|under) ([^,.;]{3,60})"
  R4 defined terms: for each defines_term of the same policy (length >= 4, excluding stop terms like "Policy", "Company", "Insured", "We", "You"), a case-sensitive whole-word match in the clause text. Record type "term".
- EXTERNAL filter: drop R1 matches followed within 40 chars by "of the Insurance Act", "Income Tax", "IRDAI", "Act," or "Act ". These are references to laws, not to clauses.
- Resolution: look up a section_no in the same policy + doc_type; for R1, also try with each lettered parent prefix ("2.9" → "C.2.9"); R2 → "{policy}:pw:ExclNN"; R4 → the term_index entry. Never resolve to a different policy and never to self.
- Resolution details (decided at S5 review): normalised lookup key (strip ".gN" and "#N", "B1" -> "B.1"); tie-break = same top-level letter as the referring clause > non-table > exclusion type for ExclNN > un-suffixed > longest; a container target resolves to its first 5 children; refs found in CIS clauses resolve against the same policy's WORDING (reported separately, not part of the gate).
- Store refs_raw as [{type, raw, target or null}] and refs_out as the sorted unique resolved clause_ids. Write unresolved ones to data/processed/unresolved_refs.csv with a reason.
- term_index.jsonl: {policy_id, term_norm (lowercase, hyphens/spaces collapsed), term, clause_id}.

CHUNKS
- For each clause, header = f"{product} | {section_path} | {heading}". Chunk text = header + "\n" + body.
- If the body exceeds chunk.max_tokens (bge tokenizer), split at sentence boundaries (". " followed by an uppercase letter, or "; ") into parts of at most max_tokens, each prefixed with the same header. No overlap needed.
- chunk_id = f"{clause_id}::{ord}". Output data/processed/chunks.jsonl.
Report (append to segmentation_report.md): refs found by type; resolved %; top 10 unresolved raw strings; chunks per policy; % of clauses split.
Acceptance checks:
- Resolution rate for R1+R2 at or above 70% per wording (report it; if lower, list the 10 unresolved examples and STOP with a question).
- 0 refs resolved across policies; 0 self-references.
- Tests: the external-Act filter ("Section 45 of the Insurance Act" is not a clause ref), the "2.9" → "C.2.9" prefix resolution, the sentence splitter keeping the header on every part.
```

---

## S6: LLM client with cache

```
STEP S6: The single LLM gateway.
Do (llm/client.py, llm/cache.py):
- `call_structured(role: Literal["facets","verdict","judge"], system: str, user: str, schema: type[BaseModel], max_tokens: int = 4000) -> tuple[BaseModel, CallMeta]`
  * model = config.models[role]; effort = config.effort.get(role) passed as output_config={"effort": effort} when set.
  * Uses client.messages.parse(model=..., max_tokens=..., system=[{"type":"text","text": system, "cache_control": {"type":"ephemeral"}}], messages=[{"role":"user","content": user}], output_format=schema, ...). No temperature/top_p/top_k.
  * After the call, before reading the parsed output: if response.stop_reason == "refusal", raise LLMRefusal; if it is "max_tokens", raise LLMTruncated. Catch anthropic.RateLimitError → wait and retry once; anthropic.APIConnectionError → retry once; anything else → raise.
  * CallMeta = {model, input_tokens, output_tokens, cache_read_tokens, latency_ms, cached_locally: bool}.
- Disk cache: key = sha256(model + effort + system + user + json(schema.model_json_schema())). Store {request_hash, parsed_json, meta} under paths.llm_cache/<first2>/<hash>.json. A cache hit returns without any API call and sets cached_locally=True. Add a `--no-cache` flag path (config or env POLICYCHECK_NO_CACHE=1).
- Usage log: append every call (hit or miss) to results/llm_usage.jsonl.
Acceptance checks:
- Unit tests with the Anthropic client mocked: a cache hit makes zero API calls; the key changes when the model or prompt changes; a refusal raises LLMRefusal.
- One live smoke test (marked @pytest.mark.live, skipped by default) with a 1-field schema, which Manav runs manually.
```

---

## S7: Index into pgvector

```
STEP S7: Postgres schema + embeddings.
Do (index/schema.sql, index/db.py, index/embed.py, index/load.py, CLI `policycheck index`):
- schema.sql exactly as the data model in docs/ARCHITECTURE.md (tables policy, clause, chunk, term_index, unresolved_ref) + `create extension if not exists vector`. NO ivfflat/hnsw index (exact scan is intended; write a SQL comment saying why).
- embed.py: SentenceTransformer(config.embedding.model, device="mps" if available else "cpu"); normalize_embeddings=True; batch 32. Passages are embedded WITHOUT the query prefix; queries WITH config.embedding.query_prefix.
- load.py: idempotent reload. Truncate and insert policy (from manifest, status ok only), clause, chunk (+embedding), term_index, unresolved_ref, in one transaction.
- CLI `policycheck index --rebuild`.
Acceptance checks:
- Row counts printed per table and match the jsonl files.
- A SQL smoke test: the top-3 chunks by cosine for query "room rent limit per day" within policy hdfc-optima-secure all have clause_type in (sublimit, benefit, condition, definition) (print them; if not, report, don't fail).
- Reload twice in a row gives identical counts (idempotent).
```

---

## S8: Facets + dense retrieval + merge (setups a0 and a)

```
STEP S8: Retrieval pipeline V1.
Do (retrieve/facets.py, retrieve/dense.py, retrieve/merge.py, retrieve/pipeline.py, llm/prompts/facets.md):

FACETS (LLM-1, role "facets")
Pydantic schema:
  Facts: age:int|None, sex:str|None, procedure_or_diagnosis:str|None, planned:bool|None,
         months_since_policy_start:int|None, pre_existing_conditions:list[str], ped_declared:bool|None,
         room_type:str|None, room_rent_per_day_inr:int|None, sum_insured_inr:int|None,
         hospital_city:str|None, network_hospital:bool|None, total_bill_inr:int|None, other_facts:list[str]
  Facet: facet_type: Literal["initial_waiting","specific_waiting","pre_existing","room_rent","copay","sublimit","exclusion","definition","day_care","pre_post_hospitalisation","other"], query:str
  FacetOutput: facts: Facts, facets: list[Facet] (1..config.retrieval.max_facets)
System prompt (save as llm/prompts/facets.md; the agent may refine the wording but must keep every rule):
  "You turn a user's description of a health-insurance claim in India into (1) structured facts and (2) search queries for the policy wording.
   Rules: Extract only facts the user stated; use null when not stated; never guess numbers. Convert lakhs to rupees (5 lakh = 500000).
   Write 2-6 facets, one per policy topic that could decide the claim (waiting periods, pre-existing disease, room rent limits, co-payment, sub-limits, exclusions, definitions such as hospitalisation/day care).
   Write each query in the vocabulary of Indian policy wordings (e.g. 'specific waiting period cataract surgery 24 months', 'room rent limit per day percentage of sum insured proportionate deduction'), not the user's words.
   Always include a facet for any waiting period when months_since_policy_start is given, and a room_rent facet when a room type or rent is given."

DENSE: per query, embed with the query prefix and SQL
  select c.clause_id, ch.chunk_id, 1 - (ch.embedding <=> %s) as score
  from chunk ch join clause c using(clause_id) where c.policy_id = %s
  order by ch.embedding <=> %s limit pool_k
Deduplicate to clause level (keep the best chunk score). Return the ranked list of (clause_id, score, rank).

MERGE: round-robin across facets: take rank-1 of facet1, rank-1 of facet2, ..., then rank-2s, skipping clause_ids already taken, until the list has pool_k items. Record for each merged item which facet(s) retrieved it and their per-facet ranks.

SETUPS
  a0: one query = the raw scenario text; no LLM call; dense only.
  a : LLM facets → dense per facet → merge.
pipeline.retrieve(scenario, policy_id, setup) returns RetrievalResult {setup, facts|None, facets|None, ranked: [ {clause_id, rank, score, facets} ], per_facet: {facet_query: [ranked clause_ids]}, timings_ms: {facets, embed, search, merge}}.
Acceptance checks:
- Tests: round-robin merge on a hand-built example (3 facets with overlaps) gives exactly the expected order; clause dedupe keeps the best score.
- With the LLM mocked: facets output parsed into the schema; a0 makes zero LLM calls.
- Live (manual): `policycheck ask --policy hdfc-optima-secure --setup a --retrieval-only "My father is 62, admitted for knee replacement 18 months after we bought the policy, took a private room at 7000 per day, sum insured 5 lakh"` prints the facts, the facets and the top-10 clause ids + headings.
```

---

## S9: Verdict (minimal) + ask CLI

```
STEP S9: Minimal verdict generation (cost math, abstention and quote verification come in V3).
Do (answer/verdict.py, llm/prompts/verdict.md, CLI `policycheck ask`):
Schema:
  Finding: facet_type:str, clause_id:str, effect: Literal["covers","excludes","limits","conditional"], quote:str (verbatim, max 40 words), explanation:str
  Params: room_rent_cap_pct_of_si:float|None, room_rent_cap_inr_per_day:int|None, copay_pct:float|None,
          applicable_waiting_months:int|None, sublimit_inr:int|None, notes:list[str]
  VerdictOutput: verdict: Literal["covered","not_covered","partly_covered","insufficient_information"],
                 summary:str (max 80 words), findings: list[Finding], params: Params, missing_facts: list[str]
Context given to the LLM: facts JSON + the top final_k merged clauses (exact clause.text, each wrapped as <clause id="..."> ... </clause>). Only cleaned clause text from the DB, never chunk headers or anything else.
System prompt (llm/prompts/verdict.md), rules to keep:
  "Decide whether the described claim is covered under THIS policy, using ONLY the clauses provided.
   Every finding must cite a clause_id from the provided clauses and quote its exact words.
   If the clauses do not contain what is needed to decide, answer insufficient_information and list missing_facts; never use outside knowledge of insurance.
   Do not do arithmetic; put limits/percentages into params exactly as written in the clause.
   partly_covered = the claim is payable but limited (sub-limit, co-pay, room-rent cap, proportionate deduction)."
Post-check (V1 level): drop any finding whose clause_id is not in the provided context; record the number dropped. (Quote matching is V3.)
CLI: `policycheck ask --policy <id> --setup {a0,a} "<scenario>"` prints the verdict, summary, findings (with page numbers from the clause table), params, missing facts, and timings.
Acceptance checks:
- Tests with the LLM mocked: a hallucinated clause_id is dropped; the prompt contains exactly final_k <clause> blocks.
- Live (manual) run of the knee-replacement scenario prints a full answer.
```

---

## S10: Evaluation harness + labelling helper [CHECKPOINT]

```
STEP S10: Cases, labelling helper, runner, metrics, report.
Do (eval/cases.py, eval/runner.py, eval/metrics.py, eval/report.py, CLI `policycheck label-helper` and `policycheck eval`):

CASES: data/cases/cases.jsonl, one per line, validated by pydantic:
  {case_id, policy_id, split: "dev"|"test", category: one of [initial_waiting, specific_waiting, pre_existing, room_rent, copay, sublimit, exclusion, definition, multi_facet, unanswerable],
   scenario, gold_verdict: covered|not_covered|partly_covered|insufficient_information,
   gold_clause_ids: [..] (required set), acceptable_clause_ids: [..], gold_payable_inr: int|null,
   needs_xref: bool, source: "manual"|"ombudsman:<award ref>", notes, labelled_by: "manav", draft: bool}
- The validator fails if any gold/acceptable clause_id doesn't exist in the clause table, or if labelled_by != "manav" on a non-draft case.
- YOU (the agent) may create at most 3 example cases, ALL with draft: true and gold fields left empty, purely to show the format. Never fill gold fields.

LABEL HELPER (for Manav): `policycheck label-helper --policy <id> "<text>"` prints the top-15 clauses from BOTH a dense search and a plain substring/keyword search (case-insensitive) with id, path, type, page and first 200 chars, so Manav can pick gold clause IDs fast. `policycheck label-helper --show <clause_id>` prints one full clause.

RUNNER: `policycheck eval --setup a0|a --split dev [--limit N]`
- run_id = f"{date}_{setup}_{split}_{short git sha}". For each non-draft case in the split: retrieve → verdict. Write results/<run_id>/traces.jsonl with everything: facts, facets, per_facet rankings, merged ranking, context clause_ids, verdict output, dropped findings, timings, LLM CallMeta.
- RANK LOG: for every gold clause, its rank in each facet list, in the merged list (null if absent), and whether it was in the final context.

METRICS (eval/metrics.py, pure functions with unit tests):
- recall@k (k=5,10,30): |gold ∩ merged[:k]| / |gold|, averaged over cases with a non-empty gold set. Acceptable ids don't count toward the denominator but are not penalised.
- hit@5: 1 if any gold in merged[:5].
- verdict_accuracy: exact match of verdict vs gold_verdict, over all cases; plus a confusion matrix.
- citation_precision: (cited ids ∩ (gold ∪ acceptable)) / cited ids; citation_recall: (cited ∩ gold) / gold. Averaged per case; cases with no citations count as precision = 1 only if gold_verdict is insufficient_information, else 0.
- unsupported_answer_rate: fraction of cases where gold_verdict == insufficient_information but the system gave another verdict, PLUS cases where the system answered (not insufficient) with zero findings whose clause is in gold ∪ acceptable. Report both parts separately and combined.
- latency p50/p95 per stage; total LLM tokens and estimated cost (prices in config.yaml).
REPORT: results/<run_id>/summary.md: the metric table, per-category breakdown, the confusion matrix, and the 5 worst cases (the gold clause missing from the top 30) with their rank logs. Also `policycheck eval compare <run_id> <run_id> ...` prints the metrics side by side.
Acceptance checks:
- Unit tests for every metric on hand-computed toy examples (including empty gold, all hits, no citations).
- The validator rejects a case with a non-existent clause_id and a non-draft case with labelled_by != manav.
- Runner works end-to-end on the 3 draft examples when run with --include-drafts --dry-run (no metrics, just traces).
STOP. V1 code is complete. Manav now labels >= 40 dev cases with label-helper; then the agent runs:
  policycheck eval --setup a0 --split dev   and   policycheck eval --setup a --split dev
and reports the two summary tables + `eval compare`. Those are the first real numbers.
```

---

## V1 exit gate (Claude reviews)
- Cleaning report and segmentation review sample accepted (S3, S4 checkpoints).
- `uv run pytest -q` passes.
- 40 or more dev cases labelled by Manav; a0 and a runs exist, each with a `run_id`.
- RUNLOG.md lists deviations and open questions.
- Ready for V2: BM25, RRF, reranker, k-sweep, latency columns.
