"""Command-line interface for PolicyCheck."""

from __future__ import annotations

from collections import Counter
from enum import Enum

from pathlib import Path

import typer
from pgvector.psycopg import register_vector

from policycheck.answer.context import context_rows, fetch_clauses
from policycheck.answer.answer import answer_claim
from policycheck.answer.render import TOP_SHOWN, render_answer, render_expansions, render_prechecks, render_retrieval
from policycheck.answer.sufficiency import resolve_mode, run_prechecks, sufficiency_hook
from policycheck.index.graph import load_graph
from policycheck.retrieve.repair import make_db_repairer
from policycheck.llm.provenance import build_provenance
from policycheck.config import Settings, load_settings
from policycheck.eval.cases import CaseError
from policycheck.eval.labelhelper import (
    bm25_candidates,
    clause_by_id,
    dense_candidates,
    format_full,
    format_listing,
    query_tokens,
)
from policycheck.eval.agreement import (
    RATER_SAMPLE_CSV,
    SAMPLE_CSV,
    agreement_table,
    rater_items,
    rater_sample_items,
    read_sample_csv,
    sample_items,
    write_sample_csv,
)
from policycheck.eval.judge import load_judge, run_judge
from policycheck.eval.runner import TRACES_NAME, compare_runs, load_traces, run_eval, run_repeats, run_sweep
from policycheck.eval.table import results_table
from policycheck.index.db import connect
from policycheck.index.tokenize import tokenize
from policycheck.retrieve.pipeline import fused_candidates, load_facets_file, rerank_texts, retrieve
from policycheck.retrieve.rerank import CacheStats, rerank
from policycheck.retrieve.sparse import load_index
from policycheck.index.load import rebuild as rebuild_index
from policycheck.ingest.clean import clean_document, render_cleaning_report, write_pages_jsonl
from policycheck.ingest.extract import extract_pdf
from policycheck.ingest.fetch import fetch_corpus, format_fetch_table, load_manifest
from policycheck.ingest.chunk import (
    bge_token_counter,
    build_chunks,
    render_chunk_section,
    write_chunks,
)
from policycheck.ingest.refs import (
    REPORT_KEY,
    gate_passes,
    gate_status,
    render_refs_section,
    run_refs,
    upsert_report_section,
    write_clauses,
    write_term_index,
    write_unresolved,
)
from policycheck.ingest import edge_qa
from policycheck.ingest import link_llm as llm_pass
from policycheck.ingest.link import (
    EDGE_TYPES,
    SAMPLE_SEED,
    Edge,
    build_graph,
    render_edge_report,
    write_cues,
    write_edges,
    write_indegree,
)
from policycheck.ingest.segment import RULES_DIR, Clause
from policycheck.ingest.segment_report import evaluate, render_report, segment_corpus

REFS_GATE_PCT = 70.0
CHUNK_REPORT_KEY = "S5-chunks"

app = typer.Typer(
    name="policycheck",
    help="Check Indian health-insurance claims against policy wordings.",
    no_args_is_help=True,
)

ingest_app = typer.Typer(
    help="Fetch, clean, segment, and chunk policy documents.",
    no_args_is_help=True,
)
app.add_typer(ingest_app, name="ingest")

edges_app = typer.Typer(
    help="Edge QA: stats, samples to hand-check, precision from the filled CSVs, one clause's edges.",
    no_args_is_help=True,
)
app.add_typer(edges_app, name="edges")


@ingest_app.command("fetch")
def ingest_fetch() -> None:
    """Verify local PDFs against data/manifest.csv and fetch missing ok entries."""
    settings = load_settings()
    raw_dir = settings.resolve_path(settings.paths.raw)
    data_dir = raw_dir.parent
    manifest_path = data_dir / "manifest.csv"

    results = fetch_corpus(manifest_path=manifest_path, data_dir=data_dir, printer=typer.echo)
    typer.echo(format_fetch_table(results))

    ok_count = sum(1 for r in results if r.status == "OK")
    missing_count = sum(1 for r in results if r.status == "MISSING")
    mismatch_count = sum(1 for r in results if r.status == "SHA_MISMATCH")
    typer.echo(f"\nSummary: {ok_count} OK, {missing_count} MISSING, {mismatch_count} SHA_MISMATCH")

    mismatches = [r for r in results if r.status == "SHA_MISMATCH"]
    if mismatches:
        for item in mismatches:
            typer.echo(f"ERROR: {item.message}", err=True)
        raise typer.Exit(code=1)


@ingest_app.command("clean")
def ingest_clean() -> None:
    """Extract and clean all available PDFs into data/processed/*.pages.jsonl."""
    settings = load_settings()
    raw_dir = settings.resolve_path(settings.paths.raw)
    data_dir = raw_dir.parent
    processed_dir = settings.resolve_path(settings.paths.processed)
    manifest_path = data_dir / "manifest.csv"

    rows = load_manifest(manifest_path)
    stats_list = []
    for row in rows:
        pdf_path = data_dir / row.file
        if not pdf_path.is_file():
            typer.echo(f"SKIP (missing): {row.policy_id} ({row.doc_type})")
            continue

        extracted = extract_pdf(
            pdf_path=pdf_path,
            policy_id=row.policy_id,
            doc_type=row.doc_type,
            manifest_uin=row.uin,
        )
        if extracted.uin_check.warning:
            typer.echo(
                f"WARNING [{row.policy_id} {row.doc_type}]: {extracted.uin_check.warning}",
                err=True,
            )

        records, stats = clean_document(extracted)
        out_path = processed_dir / f"{row.policy_id}__{row.doc_type}.pages.jsonl"
        write_pages_jsonl(records, out_path)
        stats_list.append(stats)

        raw_pct = (100.0 * stats.chars_after / stats.chars_before_raw) if stats.chars_before_raw else 0.0
        ws_pct = (100.0 * stats.chars_after / stats.chars_before_ws) if stats.chars_before_ws else 0.0
        typer.echo(
            f"CLEANED {row.policy_id}__{row.doc_type}: pages={stats.pages}, "
            f"raw={stats.chars_before_raw}, ws={stats.chars_before_ws}, after={stats.chars_after} "
            f"({raw_pct:.1f}% raw, {ws_pct:.1f}% ws), hf_removed={stats.removed_hf_total}, "
            f"toc_dropped={stats.toc_pages_dropped}"
        )

    processed_dir.mkdir(parents=True, exist_ok=True)
    report_path = processed_dir / "cleaning_report.md"
    report_path.write_text(render_cleaning_report(stats_list), encoding="utf-8")
    typer.echo(f"Wrote {len(stats_list)} documents and {report_path}")


@ingest_app.command("segment")
def ingest_segment() -> None:
    """Segment cleaned pages into clauses: data/processed/clauses.jsonl and segmentation_report.md."""
    settings = load_settings()
    raw_dir = settings.resolve_path(settings.paths.raw)
    data_dir = raw_dir.parent
    processed_dir = settings.resolve_path(settings.paths.processed)
    rows = load_manifest(data_dir / "manifest.csv")

    docs, label = segment_corpus(rows, data_dir, processed_dir, RULES_DIR)
    checks = evaluate(docs)
    failed = [c for c in checks if not c.passed]
    for doc in docs:
        typer.echo(f"SEGMENTED {doc.policy_id} {doc.doc_type}: clauses={len(doc.clauses)}")
    typer.echo(f"Wrote {sum(len(d.clauses) for d in docs)} clauses to {processed_dir / 'clauses.jsonl'}")
    typer.echo(
        "WARNING: this rewrites clauses.jsonl and segmentation_report.md without refs or the S5 section. "
        "Re-run `policycheck ingest refs` and then `policycheck ingest chunk`.",
        err=True,
    )
    note = (
        f"**Failed checks ({len(failed)}):** "
        + "; ".join(f"{c.doc}: {c.name} ({c.evidence})" for c in failed)
        if failed
        else "**All acceptance checks passed.**"
    )
    report = render_report(docs, checks, label, note)
    (processed_dir / "segmentation_report.md").write_text(report, encoding="utf-8")
    typer.echo(f"Wrote {processed_dir / 'segmentation_report.md'}")
    for check in checks:
        typer.echo(f"{'PASS' if check.passed else 'FAIL'} {check.doc}: {check.name}: {check.evidence}")


@ingest_app.command("refs")
def ingest_refs() -> None:
    """Resolve cross-references and build the term index (S5).

    The R1+R2 gate is checked per wording (>= 70%). When it passes, the refs are written into
    data/processed/clauses.jsonl; when it fails, they go to clauses_refs.jsonl and the 15 first unresolved
    wording examples are printed. term_index.jsonl, unresolved_refs.csv and the S5 report section are always written.
    """
    settings = load_settings()
    processed_dir = settings.resolve_path(settings.paths.processed)
    clauses = [
        Clause.model_validate_json(line)
        for line in (processed_dir / "clauses.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    clauses, terms, unresolved, stats = run_refs(clauses)
    passed = gate_passes(stats, REFS_GATE_PCT)
    failing, overall, _ = gate_status(stats, REFS_GATE_PCT)
    clauses_path = processed_dir / ("clauses.jsonl" if passed else "clauses_refs.jsonl")
    write_clauses(clauses, clauses_path)
    if passed and (processed_dir / "clauses_refs.jsonl").exists():
        (processed_dir / "clauses_refs.jsonl").unlink()
    write_term_index(terms, processed_dir / "term_index.jsonl")
    write_unresolved(unresolved, processed_dir / "unresolved_refs.csv")
    upsert_report_section(
        processed_dir / "segmentation_report.md",
        REPORT_KEY,
        render_refs_section(terms, unresolved, stats, REFS_GATE_PCT),
    )
    for policy in stats.policies():
        _, total, pct = stats.pct(policy, "wording", ("R1", "R2"))
        typer.echo(f"WORDING R1+R2 {policy}: {pct:.1f}% of {total}")
    typer.echo(f"Wrote {clauses_path}, term_index.jsonl ({len(terms)}), unresolved_refs.csv ({len(unresolved)})")
    typer.echo(f"Overall wording R1+R2: {overall:.1f}%")
    if not passed:
        typer.echo(f"GATE FAIL: per-wording failures {failing}; overall {overall:.1f}%")
        typer.echo("First 15 unresolved wording R1/R2 examples (with 80 characters of context):")
        by_id = {c.clause_id: c for c in clauses}
        shown = [u for u in unresolved if u.doc_type == "wording" and u.ref_type in ("R1", "R2")][:15]
        for u in shown:
            text = by_id[u.clause_id].text
            at = text.find(u.raw)
            context = text[max(0, at - 30) : at + len(u.raw) + 50].replace("\n", " / ") if at >= 0 else ""
            typer.echo(f"  {u.policy_id} | {u.raw!r} | {u.clause_id} | {u.reason} | ...{context}...")
    else:
        typer.echo("GATE PASS")


@ingest_app.command("link")
def ingest_link() -> None:
    """Build the clause dependency graph (E1), after `ingest refs`.

    Writes edges.jsonl, unresolved_cues.jsonl, clause_indegree.json and edge_report.md, and rewrites
    clauses.jsonl with has_inline_exception set (every other field is unchanged).
    """
    settings = load_settings()
    processed_dir = settings.resolve_path(settings.paths.processed)
    clauses = [
        Clause.model_validate_json(line)
        for line in (processed_dir / "clauses.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    result = build_graph(clauses)
    write_clauses(result.clauses, processed_dir / "clauses.jsonl")
    write_edges(result.edges, processed_dir / "edges.jsonl")
    write_cues(result.cues, processed_dir / "unresolved_cues.jsonl")
    write_indegree(result.indegree, processed_dir / "clause_indegree.json")
    (processed_dir / "edge_report.md").write_text(render_edge_report(result), encoding="utf-8")
    by_type = Counter(edge.type for edge in result.edges)
    typer.echo(f"Wrote {len(result.edges)} edges to {processed_dir / 'edges.jsonl'}")
    for edge_type in EDGE_TYPES:
        typer.echo(f"  {edge_type}: {by_type.get(edge_type, 0)}")
    typer.echo(f"Unresolved cue sentences: {len(result.cues)}")
    typer.echo(f"Clauses with has_inline_exception: {sum(1 for c in result.clauses if c.has_inline_exception)}")
    typer.echo(f"Wrote {processed_dir / 'edge_report.md'}")


@ingest_app.command("link-llm")
def ingest_link_llm(
    limit: int | None = typer.Option(None, "--limit", min=1, help="Only the first N unresolved cue sentences."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Count sentences and candidates and estimate the cost. No call."),
    apply: bool = typer.Option(False, "--apply", help="Append accepted edges to edges.jsonl (default: edges_llm_proposed.jsonl)."),
) -> None:
    """LLM pass for exception cues without a resolved reference (E2). Uses the facets model."""
    settings = load_settings()
    processed_dir = settings.resolve_path(settings.paths.processed)
    clauses = [
        Clause.model_validate_json(line)
        for line in (processed_dir / "clauses.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cues = llm_pass.load_cues(processed_dir / "unresolved_cues.jsonl")
    if dry_run:
        report = llm_pass.dry_run(cues, clauses, limit=limit, settings=settings)
        typer.echo(f"Dry run (no call): model {report.model}")
        typer.echo(f"  sentences: {report.sentences}")
        typer.echo(f"  candidates per sentence: mean {report.candidates_mean:.1f}, max {report.candidates_max}")
        typer.echo(f"  estimated input tokens: {report.est_input_tokens}, output tokens: {report.est_output_tokens}")
        typer.echo(f"  estimated cost: ${report.est_cost_usd:.4f} (input priced in full, prompt caching not counted)")
        return
    result = llm_pass.run_link_llm(cues, clauses, limit=limit, settings=settings)
    stats = result.stats
    if apply:
        added = llm_pass.append_edges(result.edges, processed_dir / "edges.jsonl")
        typer.echo(f"Appended {added} llm edges to {processed_dir / 'edges.jsonl'} (rebuild the index to load them)")
    else:
        proposed = processed_dir / llm_pass.PROPOSED_FILE
        llm_pass.write_proposed(result.edges, proposed)
        typer.echo(f"Wrote {len(result.edges)} proposed edges to {proposed} (use --apply to add them to edges.jsonl)")
    typer.echo(
        f"sentences {stats.sentences}, calls {stats.calls}, accepted {stats.accepted}, NONE {stats.none_answers}, "
        f"below {llm_pass.MIN_CONFIDENCE} {stats.low_confidence}, outside candidates {stats.outside_candidates}, "
        f"cost ${stats.cost_usd:.4f}"
    )


def _load_edges_and_clauses(settings: Settings) -> tuple[list[Edge], dict[str, Clause]]:
    processed_dir = settings.resolve_path(settings.paths.processed)
    edges = [
        Edge.model_validate_json(line)
        for line in (processed_dir / "edges.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    clauses = {
        c.clause_id: c
        for c in (
            Clause.model_validate_json(line)
            for line in (processed_dir / "clauses.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    return edges, clauses


@edges_app.command("stats")
def edges_stats(policy: str | None = typer.Option(None, "--policy", help="policy_id, e.g. hdfc-optima-secure.")) -> None:
    """Edge counts per type and method (edges.jsonl)."""
    settings = load_settings()
    edges, _ = _load_edges_and_clauses(settings)
    typer.echo(edge_qa.stats_table(edge_qa.filter_policy(edges, policy)))


@edges_app.command("sample")
def edges_sample(
    edge_type: str = typer.Option(..., "--type", help="One of the edge types, e.g. SUBJECT_TO."),
    n: int = typer.Option(20, "--n", min=1, help="Number of edges to sample."),
    policy: str | None = typer.Option(None, "--policy", help="policy_id to sample from."),
    seed: int = typer.Option(SAMPLE_SEED, "--seed", help="Sampling seed (reproducible)."),
) -> None:
    """Print a sample of edges and write data/processed/edge_qa_<type>.csv with an empty `correct` column."""
    if edge_type not in EDGE_TYPES:
        typer.echo(f"ERROR: --type must be one of {', '.join(EDGE_TYPES)}", err=True)
        raise typer.Exit(code=2)
    settings = load_settings()
    edges, clauses = _load_edges_and_clauses(settings)
    sample = edge_qa.sample_edges(edge_qa.filter_policy(edges, policy), edge_type, n, seed)
    for edge in sample:
        src, dst = clauses[edge.src], clauses[edge.dst]
        typer.echo(f"{src.heading[:60]} -> {dst.heading[:60]} [{edge.method}]")
        typer.echo(f"    {edge.evidence}")
    out = edge_qa.qa_path(settings.resolve_path(settings.paths.processed), edge_type)
    edge_qa.write_qa_csv(edge_qa.qa_rows(sample, clauses), out)
    typer.echo(f"Sampled {len(sample)} {edge_type} edges (seed {seed}). Wrote {out}")


@edges_app.command("precision")
def edges_precision() -> None:
    """Precision per type from the filled data/processed/edge_qa_*.csv files (blank rows skipped)."""
    settings = load_settings()
    processed_dir = settings.resolve_path(settings.paths.processed)
    paths = sorted(processed_dir.glob("edge_qa_*.csv"))
    if not paths:
        typer.echo("No edge_qa_*.csv files yet. Run `policycheck edges sample --type <TYPE>` first.")
        return
    typer.echo(edge_qa.precision_table(edge_qa.precision_by_type(paths)))


@edges_app.command("show")
def edges_show(clause_id: str = typer.Argument(..., help="clause_id, e.g. hdfc-optima-secure:wording:B.2.3.")) -> None:
    """Out-edges and in-edges of one clause, with evidence."""
    settings = load_settings()
    edges, clauses = _load_edges_and_clauses(settings)
    if clause_id not in clauses:
        typer.echo(f"ERROR: unknown clause_id {clause_id!r}", err=True)
        raise typer.Exit(code=1)
    typer.echo(edge_qa.describe_clause(clause_id, edges, clauses))


@ingest_app.command("chunk")
def ingest_chunk() -> None:
    """Build embedding chunks (S5): data/processed/chunks.jsonl and the S5 chunk section of the report.
    Reads clauses.jsonl; run `ingest refs` first so the refs are in place."""
    settings = load_settings()
    processed_dir = settings.resolve_path(settings.paths.processed)
    data_dir = settings.resolve_path(settings.paths.raw).parent
    clauses = [
        Clause.model_validate_json(line)
        for line in (processed_dir / "clauses.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    products: dict[str, str] = {}
    for row in load_manifest(data_dir / "manifest.csv"):
        products.setdefault(row.policy_id, row.product)
    count = bge_token_counter()
    chunks = build_chunks(clauses, products, count, settings.chunk.max_tokens)
    write_chunks(chunks, processed_dir / "chunks.jsonl")
    upsert_report_section(
        processed_dir / "segmentation_report.md",
        CHUNK_REPORT_KEY,
        render_chunk_section(clauses, chunks, count),
    )
    typer.echo(f"Wrote {len(chunks)} chunks from {len(clauses)} clauses to {processed_dir / 'chunks.jsonl'}")


@app.command()
def index(
    rebuild: bool = typer.Option(False, "--rebuild", help="Truncate and reload all index tables (embeds chunks)."),
) -> None:
    """Embed chunks and load corpus tables into Postgres (S7)."""
    if not rebuild:
        typer.echo("Nothing to do. Use `policycheck index --rebuild`.", err=True)
        raise typer.Exit(code=2)
    settings = load_settings()
    result = rebuild_index(settings)
    typer.echo(f"Embedded chunks in {result.embed_seconds:.1f}s; index rebuilt in one transaction")
    for table, count in result.counts.items():
        note = f" (files: {result.expected[table]})" if table in result.expected else ""
        typer.echo(f"{table}: {count}{note}")
    mismatched = [t for t, n in result.counts.items() if t in result.expected and result.expected[t] != n]
    if mismatched:
        typer.echo(f"ERROR: row count mismatch for {', '.join(mismatched)}", err=True)
        raise typer.Exit(code=1)


class SetupChoice(str, Enum):
    """Retrieval setups: a0 and a (V1), b (V2: a plus BM25 fused by RRF), c (P1: b plus cross-encoder rerank),
    d (E3: a, b or c, plus expansion; expansion.base_setup). Baselines (P3): tm (c, token-matched), lc (whole policy),
    agent (c plus a get_clause / search_clauses tool loop)."""

    a0 = "a0"
    a = "a"
    b = "b"
    c = "c"
    d = "d"
    s = "s"
    tm = "tm"
    lc = "lc"
    agent = "agent"


@app.command()
def ask(
    scenario: str = typer.Argument(..., help="The claim, in plain English."),
    policy: str = typer.Option(..., "--policy", help="policy_id, e.g. hdfc-optima-secure."),
    setup: SetupChoice = typer.Option(
        ...,
        "--setup",
        help="a0: raw scenario. a: LLM facets. b: a + BM25 (RRF). c: b + reranker. d: c + expansion. "
        "s: d + sufficiency check with typed repair (gate 4).",
    ),
    retrieval_only: bool = typer.Option(
        False, "--retrieval-only",
        help="Stop after retrieval (no verdict call). With setup s, print the deterministic pre-checks only.",
    ),
    facets_file: Path | None = typer.Option(
        None,
        "--facets-file",
        help="JSON with facts and facets ({\"facts\": {...}, \"facets\": [...]}), used instead of the facets LLM call.",
    ),
) -> None:
    """Answer a claim scenario against one policy (S8 retrieval, S9 verdict, E3 expansion for setup d)."""
    settings = load_settings()
    conn = connect(settings.database_url)
    register_vector(conn)
    try:
        if conn.execute("select 1 from policy where policy_id = %s", (policy,)).fetchone() is None:
            typer.echo(f"ERROR: unknown policy_id {policy!r}", err=True)
            raise typer.Exit(code=1)
        if facets_file is not None and not facets_file.is_file():
            typer.echo(f"ERROR: facets file not found: {facets_file}", err=True)
            raise typer.Exit(code=1)
        facets_override = load_facets_file(facets_file) if facets_file is not None else None
        # Setup s retrieves as setup d; the check and the repair are added on top (sufficiency_hook).
        retrieval_setup = "d" if setup.value == "s" else setup.value
        try:
            result = retrieve(
                scenario, policy, retrieval_setup, settings=settings, conn=conn, facets_override=facets_override
            )
        except ValueError as exc:
            typer.echo(f"ERROR: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        top_ids = [item.clause_id for item in result.ranked]
        final_k = settings.retrieval.final_k
        if retrieval_only:
            shown = [*top_ids[:TOP_SHOWN], *(e.clause_id for e in result.expansions)]
            clauses = fetch_clauses(conn, shown)
            if setup.value == "s":
                typer.echo("Setup s: retrieval as setup d, then the deterministic pre-checks (no model call)")
            typer.echo(render_retrieval(result, clauses))
            if setup.value in ("d", "s"):
                typer.echo(render_expansions(result.expansions, clauses, result.inline_notes))
            if setup.value == "s" or resolve_mode(setup.value, settings.suff) != "off":
                context = context_rows(conn, top_ids[:final_k], result.expansions)
                checks = run_prechecks(
                    context, top_ids[:final_k], result.facets or [], result.facet_rerank,
                    load_graph(conn, policy), settings.suff.min_rerank,
                )
                typer.echo(render_prechecks(checks))
            return
        context = context_rows(conn, top_ids[:final_k], result.expansions)
        clauses = fetch_clauses(conn, top_ids)
        clauses.update({row.clause_id: row for row in context})
        hook = sufficiency_hook(
            setup=setup.value,
            scenario=scenario,
            facts=result.facts,
            facets=result.facets or [],
            primary_ids=top_ids[:final_k],
            facet_scores=result.facet_rerank,
            graph=load_graph(conn, policy),
            settings=settings,
            repairer=make_db_repairer(conn, settings, policy) if setup.value == "s" else None,
        )
        answer = answer_claim(
            scenario,
            result.facts,
            context,
            top_ids[:final_k],
            result.rerank_scores or None,
            result.expansions,
            [f.facet_type for f in result.facets or []],
            settings,
            dependency_tags=setup.value in ("d", "s"),
            sufficiency=hook,
        )
        if answer.sufficiency is not None:
            clauses.update({row.clause_id: row for row in answer.sufficiency.rows})
        typer.echo(render_answer(result, answer, clauses, build_provenance(settings, setup=setup.value)))
    finally:
        conn.close()


eval_app = typer.Typer(
    help="Evaluation harness: run a setup on a split (default), or `eval compare <run_id> ...`.",
    invoke_without_command=True,
)
app.add_typer(eval_app, name="eval")


@eval_app.callback()
def eval_run(
    ctx: typer.Context,
    setup: SetupChoice | None = typer.Option(
        None, "--setup", help="a0: raw scenario. a: LLM facets. b: a + BM25 (RRF). d: a + expansion."
    ),
    split: str | None = typer.Option(None, "--split", help="dev or test."),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Only the first N selected cases."),
    include_drafts: bool = typer.Option(False, "--include-drafts", help="Also run draft cases (no gold)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate and list the cases; no retrieval, no LLM."),
    retrieval_only: bool = typer.Option(False, "--retrieval-only", help="Skip the verdict (no verdict LLM call)."),
    match_run: str | None = typer.Option(
        None, "--match-run", help="tm only: run id whose setup d contexts set the token target per case."
    ),
    repeats: int = typer.Option(
        1, "--repeats", min=1, help="Run the split N times with the verdict cache bypassed; reports mean ± sd."
    ),
) -> None:
    """Run one setup on one split: traces.jsonl and summary.md under results/<run_id>/."""
    if ctx.invoked_subcommand is not None:
        return
    if setup is None or split is None:
        typer.echo("ERROR: --setup and --split are required", err=True)
        raise typer.Exit(code=2)
    if split not in ("dev", "test"):
        typer.echo(f"ERROR: --split must be dev or test, got {split!r}", err=True)
        raise typer.Exit(code=2)
    if match_run is not None and setup.value != "tm":
        typer.echo("ERROR: --match-run applies to --setup tm only", err=True)
        raise typer.Exit(code=2)
    if repeats > 1 and dry_run:
        typer.echo("ERROR: --repeats needs a real run (not --dry-run)", err=True)
        raise typer.Exit(code=2)
    settings = load_settings()
    if repeats > 1:
        try:
            group = run_repeats(
                setup.value,
                split,
                repeats,
                settings=settings,
                match_run=match_run,
                retrieval_only=retrieval_only,
                limit=limit,
                include_drafts=include_drafts,
            )
        except (CaseError, FileExistsError, ValueError) as exc:
            typer.echo(f"ERROR: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        for run in group.runs:
            typer.echo(f"run_id: {run.run_id}")
        typer.echo(f"Wrote {group.group_dir / 'repeats.md'} (mean ± sd over {repeats} runs)")
        return
    try:
        result = run_eval(
            setup.value,
            split,
            limit=limit,
            include_drafts=include_drafts,
            dry_run=dry_run,
            retrieval_only=retrieval_only,
            settings=settings,
            match_run=match_run,
        )
    except (CaseError, FileExistsError, ValueError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"run_id: {result.run_id}")
    typer.echo(f"Wrote {len(result.traces)} trace(s) to {result.run_dir / 'traces.jsonl'}")
    statuses: dict[str, int] = {}
    for trace in result.traces:
        statuses[trace.status] = statuses.get(trace.status, 0) + 1
    typer.echo("Status: " + (", ".join(f"{k} {v}" for k, v in sorted(statuses.items())) or "no cases selected"))
    if dry_run:
        for trace in result.traces:
            typer.echo(f"  {trace.case_id} | {trace.policy_id} | {trace.category} | draft={trace.gold.gold_verdict is None}")
        typer.echo("Dry run: no retrieval, no LLM call, no summary.")
    else:
        typer.echo(f"Wrote {result.run_dir / 'summary.md'}")


@eval_app.command("sweep")
def eval_sweep(
    setup: SetupChoice = typer.Option(..., "--setup", help="Retrieval setup to sweep, e.g. c."),
    split: str = typer.Option(..., "--split", help="dev or test."),
    k: str = typer.Option("3,5,10,20", "--k", help="Comma-separated final_k values to sweep."),
    retrieval_only: bool = typer.Option(False, "--retrieval-only", help="recall@k only; no verdict call."),
) -> None:
    """recall@k and verdict metrics for each final_k: results/<run_id>/k_sweep.csv and summary.md."""
    if split not in ("dev", "test"):
        typer.echo(f"ERROR: --split must be dev or test, got {split!r}", err=True)
        raise typer.Exit(code=2)
    try:
        ks = [int(part) for part in k.split(",") if part.strip()]
    except ValueError as exc:
        typer.echo(f"ERROR: --k must be a comma-separated list of integers, got {k!r}", err=True)
        raise typer.Exit(code=2) from exc
    settings = load_settings()
    try:
        result = run_sweep(setup.value, split, ks, retrieval_only=retrieval_only, settings=settings)
    except (CaseError, FileExistsError, ValueError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"run_id: {result.run_id}")
    for row in result.rows:
        recall = "n/a" if row["recall_at_k"] is None else f"{row['recall_at_k'] * 100:.1f}%"
        typer.echo(f"  k={row['k']}: recall@k {recall}, cases with a verdict {row['n_scored']}")
    typer.echo(f"Wrote {result.run_dir / 'k_sweep.csv'} and {result.run_dir / 'summary.md'}")


def _run_dir(run: str) -> Path:
    settings = load_settings()
    path = settings.resolve_path(settings.paths.results) / run
    if not (path / TRACES_NAME).is_file():
        typer.echo(f"ERROR: no traces for run {run!r} under {path.parent}", err=True)
        raise typer.Exit(code=1)
    return path


@eval_app.command("judge")
def eval_judge(run: str = typer.Option(..., "--run", help="Run id under results/.")) -> None:
    """LLM judge (models.judge): faithfulness and sufficient context. Writes judge.jsonl and the summary section."""
    run_dir = _run_dir(run)
    settings = load_settings()
    conn = connect(settings.database_url)
    register_vector(conn)
    try:
        cases = run_judge(
            run_dir,
            load_traces(run_dir),
            settings,
            lookup=lambda ids: {cid: row.text for cid, row in fetch_clauses(conn, list(ids)).items()},
        )
    except ValueError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        conn.close()
    typer.echo(f"Judged {len(cases)} case(s) with {settings.models.judge}")
    typer.echo(f"Wrote {run_dir / 'judge.jsonl'} and the judge section of {run_dir / 'summary.md'}")


@eval_app.command("judge-sample")
def eval_judge_sample(
    run: str = typer.Option(..., "--run", help="Run id with a judge.jsonl (or with sufficiency records, for --rater)."),
    n: int = typer.Option(30, "--n", min=1, help="Items to sample in total (split evenly between the judge types)."),
    seed: int = typer.Option(1, "--seed", help="Sampling seed."),
    rater: bool = typer.Option(
        False, "--rater",
        help="S3: sample the sufficiency rater's decisions instead (writes rater_sample.csv; no judge.jsonl needed).",
    ),
) -> None:
    """Write results/<run_id>/judge_sample.csv for a person to label (the human column is left empty)."""
    run_dir = _run_dir(run)
    if rater:
        items = rater_sample_items(rater_items(load_traces(run_dir)), n, seed)
        if not items:
            typer.echo(f"ERROR: no sufficiency records in {run_dir}; run setup s or suff.mode gate/signal first", err=True)
            raise typer.Exit(code=1)
        write_sample_csv(run_dir / RATER_SAMPLE_CSV, items)
        typer.echo(f"Wrote {len(items)} rater item(s) to {run_dir / RATER_SAMPLE_CSV} (seed {seed}); fill the human column")
        return
    judge_file = run_dir / "judge.jsonl"
    if not judge_file.is_file():
        typer.echo(f"ERROR: no judge.jsonl in {run_dir}; run `policycheck eval judge --run {run}` first", err=True)
        raise typer.Exit(code=1)
    try:
        items = sample_items(load_judge(run_dir), n, seed)
    except ValueError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    write_sample_csv(run_dir / SAMPLE_CSV, items)
    typer.echo(f"Wrote {len(items)} item(s) to {run_dir / SAMPLE_CSV} (seed {seed}); fill the human column")


@eval_app.command("agreement")
def eval_agreement(run: str = typer.Option(..., "--run", help="Run id with a filled judge_sample.csv.")) -> None:
    """Percent agreement and Cohen's kappa between the judge and the human labels, per judge type."""
    run_dir = _run_dir(run)
    samples = [run_dir / SAMPLE_CSV, run_dir / RATER_SAMPLE_CSV]
    present = [path for path in samples if path.is_file()]
    if not present:
        typer.echo(f"ERROR: no {SAMPLE_CSV} or {RATER_SAMPLE_CSV} in {run_dir}; run `policycheck eval judge-sample` first", err=True)
        raise typer.Exit(code=1)
    rows = [row for path in present for row in read_sample_csv(path)]
    typer.echo(agreement_table(rows))


@eval_app.command("table")
def eval_table(
    runs: list[str] | None = typer.Option(
        None, "--runs", help="Run ids. Repeat the flag or separate ids with commas. Default: every run on disk."
    ),
) -> None:
    """Markdown results table (recall, verdict accuracy with CI, citations, cost) from the runs on disk."""
    settings = load_settings()
    ids = None
    if runs:
        ids = [part.strip() for raw in runs for part in raw.split(",") if part.strip()]
    typer.echo(results_table(ids, settings))


@eval_app.command("compare")
def eval_compare(
    run_ids: list[str] = typer.Argument(..., help="Run ids under results/ to compare side by side."),
) -> None:
    """Print the metrics of several runs side by side (recomputed from their saved traces)."""
    settings = load_settings()
    try:
        typer.echo(compare_runs(run_ids, settings))
    except FileNotFoundError as exc:
        typer.echo(f"ERROR: no traces for run: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="sparse")
def sparse_cmd(
    query: str = typer.Argument(..., help="Query text, tokenized the same way as the index."),
    policy: str = typer.Option(..., "--policy", help="policy_id, e.g. hdfc-optima-secure."),
) -> None:
    """Top 10 clauses by BM25 (the sparse index of setup b) with scores and the query tokens each one matches."""
    settings = load_settings()
    conn = connect(settings.database_url)
    register_vector(conn)
    try:
        if conn.execute("select 1 from policy where policy_id = %s", (policy,)).fetchone() is None:
            typer.echo(f"ERROR: unknown policy_id {policy!r}", err=True)
            raise typer.Exit(code=1)
        entry = load_index(policy, conn=conn, settings=settings)
        tokens = tokenize(query)
        ranked = entry.index.top(query, 10)
        clauses = fetch_clauses(conn, [cid for cid, _ in ranked])
        typer.echo(f"Query tokens: {', '.join(tokens) or '(none)'}")
        typer.echo(
            f"Index: {len(entry.index)} clauses of {policy}, avgdl {entry.index.avgdl:.1f} tokens, "
            f"k1 {settings.sparse.k1}, b {settings.sparse.b}, built in {entry.build_ms} ms (cached per process)"
        )
        for rank, (clause_id, score) in enumerate(ranked, start=1):
            clause = clauses.get(clause_id)
            heading = clause.heading if clause is not None else "(not in clause table)"
            matched = entry.index.matched_terms(tokens, clause_id)
            typer.echo(f"{rank:>2}. {score:8.4f} {clause_id} | {heading}")
            typer.echo(f"      matched: {', '.join(matched) or '-'}")
    finally:
        conn.close()


@app.command(name="rerank")
def rerank_cmd(
    query: str = typer.Argument(..., help="Query text."),
    policy: str = typer.Option(..., "--policy", help="policy_id, e.g. hdfc-optima-secure."),
) -> None:
    """Debug: BM25 + dense fused top 30 for the query, then the reranker's top 10 with scores."""
    settings = load_settings()
    conn = connect(settings.database_url)
    register_vector(conn)
    try:
        if conn.execute("select 1 from policy where policy_id = %s", (policy,)).fetchone() is None:
            typer.echo(f"ERROR: unknown policy_id {policy!r}", err=True)
            raise typer.Exit(code=1)
        pool = fused_candidates(conn, settings, query, policy)
        fused_rank = {hit.clause_id: hit.rank for hit in pool}
        texts = rerank_texts(conn, [hit.clause_id for hit in pool])
        stats = CacheStats()
        scored = rerank(
            query, [hit.clause_id for hit in pool], [texts.get(hit.clause_id, "") for hit in pool],
            settings=settings, stats=stats,
        )
        clauses = fetch_clauses(conn, [cid for cid, _ in scored[:10]])
        typer.echo(f"Fused pool: {len(pool)} clauses (BM25 + dense, RRF k={settings.fusion.rrf_k}); reranker {settings.rerank.model}")
        typer.echo(f"Rerank cache: {stats.hits} hit(s), {stats.misses} miss(es)")
        for rank, (clause_id, score) in enumerate(scored[:10], start=1):
            clause = clauses.get(clause_id)
            heading = clause.heading if clause is not None else "(not in clause table)"
            typer.echo(f"{rank:>2}. {score:.4f} fused#{fused_rank[clause_id]:<2} {clause_id} | {heading}")
    finally:
        conn.close()


@app.command(name="label-helper")
def label_helper(
    text: str | None = typer.Argument(None, help="Phrase to search for (used with --policy)."),
    policy: str | None = typer.Option(None, "--policy", help="policy_id to search, e.g. hdfc-optima-secure."),
    show: str | None = typer.Option(None, "--show", help="Print one full clause by clause_id."),
) -> None:
    """Candidate clauses for labelling: top 15 by dense search and top 15 by BM25 (sparse) search."""
    settings = load_settings()
    conn = connect(settings.database_url)
    register_vector(conn)
    try:
        if show is not None:
            clause = clause_by_id(conn, show)
            if clause is None:
                typer.echo(f"ERROR: unknown clause_id {show!r}", err=True)
                raise typer.Exit(code=1)
            typer.echo(format_full(clause))
            return
        if not policy or not text:
            typer.echo('ERROR: give --policy <id> "<text>", or --show <clause_id>', err=True)
            raise typer.Exit(code=2)
        if conn.execute("select 1 from policy where policy_id = %s", (policy,)).fetchone() is None:
            typer.echo(f"ERROR: unknown policy_id {policy!r}", err=True)
            raise typer.Exit(code=1)
        typer.echo(format_listing("DENSE", dense_candidates(conn, text, policy, settings)))
        typer.echo("")
        tokens = ", ".join(query_tokens(text)) or "no searchable tokens"
        typer.echo(format_listing(f"BM25 ({tokens})", bm25_candidates(conn, text, policy, settings)))
    finally:
        conn.close()
