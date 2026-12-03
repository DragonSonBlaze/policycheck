-- S7: Postgres schema for the PolicyCheck corpus index.
--
-- Data model: docs/ARCHITECTURE.md ("Data model (Postgres)").
-- Every statement is idempotent so the schema can be applied on each rebuild.

create extension if not exists vector;

-- One row per policy. Built from the wording row of data/manifest.csv (status starts with "ok").
create table if not exists policy (
    policy_id   text primary key,
    insurer     text not null,
    product     text not null,
    uin         text,
    source_url  text,
    sha256      text
);

-- One row per clause (the unit of retrieval, labelling and metrics). text is the cleaned text the LLM reads.
create table if not exists clause (
    clause_id    text primary key,
    policy_id    text not null references policy(policy_id),
    doc_type     text not null check (doc_type in ('wording', 'cis')),
    section_no   text not null,
    section_path text not null,
    heading      text not null,
    text         text not null,
    page_start   integer not null,
    page_end     integer not null,
    clause_type  text not null check (clause_type in (
                     'definition', 'benefit', 'exclusion', 'waiting_period', 'sublimit', 'copay',
                     'condition', 'claims_process', 'cis_row', 'table_row', 'list_item', 'other')),
    defines_term text,
    refs_raw     jsonb not null default '[]'::jsonb,
    refs_out     text[] not null default '{}'
);
create index if not exists clause_policy_idx on clause(policy_id);
-- E1: set by `ingest link` when a sentence carries an exception/override cue with no resolved reference.
alter table clause add column if not exists has_inline_exception boolean not null default false;

-- One row per embedding chunk (contextual header + body part). Passages are embedded without a query prefix.
create table if not exists chunk (
    chunk_id  text primary key,
    clause_id text not null references clause(clause_id),
    ord       integer not null,
    text      text not null,
    embedding vector(768) not null
);
create index if not exists chunk_clause_idx on chunk(clause_id);

-- Defined terms: term_norm is the lookup key, term is the surface form as written.
create table if not exists term_index (
    policy_id text not null references policy(policy_id),
    term_norm text not null,
    term      text not null,
    clause_id text not null references clause(clause_id)
);
create index if not exists term_index_policy_term_idx on term_index(policy_id, term_norm);

-- R4: list_item clauses (list printed as a grid) need the type in the check; keep it current for existing tables.
alter table clause drop constraint if exists clause_clause_type_check;
alter table clause add constraint clause_clause_type_check check (clause_type in (
    'definition', 'benefit', 'exclusion', 'waiting_period', 'sublimit', 'copay',
    'condition', 'claims_process', 'cis_row', 'table_row', 'list_item', 'other'));

-- E1: typed clause dependency edges (data/processed/edges.jsonl). Same policy only (CIS -> wording: SUMMARISED_BY).
-- Edges are unique per (src, dst, type); in-edge lookups use the dst index.
create table if not exists clause_edge (
    src        text not null references clause(clause_id),
    dst        text not null references clause(clause_id),
    type       text not null check (type in (
                   'OVERRIDES', 'EXCEPTION_OF', 'SUBJECT_TO', 'USES_DEFINITION',
                   'HAS_NOTE', 'PARENT_CONTEXT', 'LIMITED_BY_TABLE', 'REFERS_TO', 'SUMMARISED_BY', 'PART_OF')),
    evidence   text not null,
    method     text not null check (method in ('rule', 'structure', 'term', 'llm')),
    confidence real not null default 1.0,
    primary key (src, dst, type),
    check (src <> dst)
);
-- Keep the type check current when the edge types change (the table may predate a type).
alter table clause_edge drop constraint if exists clause_edge_type_check;
alter table clause_edge add constraint clause_edge_type_check check (type in (
    'OVERRIDES', 'EXCEPTION_OF', 'SUBJECT_TO', 'USES_DEFINITION',
    'HAS_NOTE', 'PARENT_CONTEXT', 'LIMITED_BY_TABLE', 'REFERS_TO', 'SUMMARISED_BY', 'PART_OF'));
alter table clause_edge drop constraint if exists clause_edge_method_check;
alter table clause_edge add constraint clause_edge_method_check check (method in ('rule', 'structure', 'term', 'llm'));
create index if not exists clause_edge_src_idx on clause_edge(src);
create index if not exists clause_edge_dst_idx on clause_edge(dst);

-- Cross-references that could not be resolved (S5), kept for the gap report.
create table if not exists unresolved_ref (
    clause_id text not null references clause(clause_id),
    policy_id text not null references policy(policy_id),
    doc_type  text not null,
    ref_type  text not null,
    raw       text not null,
    reason    text not null
);

-- Deliberately NO ivfflat or hnsw index on chunk.embedding.
-- The corpus is about 3k chunks, so an exact sequential cosine scan (ORDER BY embedding <=> query) is fast
-- enough. An approximate index would only trade recall for speed that this corpus does not need.
