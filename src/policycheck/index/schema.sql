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
                     'condition', 'claims_process', 'cis_row', 'table_row', 'other')),
    defines_term text,
    refs_raw     jsonb not null default '[]'::jsonb,
    refs_out     text[] not null default '{}'
);
create index if not exists clause_policy_idx on clause(policy_id);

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
