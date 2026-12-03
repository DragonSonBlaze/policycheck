"""P3 LLM judge (role "judge", models.judge). Two checks, each cached like every other call:

- faithfulness: the answer (summary and finding explanations) is split into atomic claims; each claim is judged
  supported / not_supported against ONLY the text of the clauses the answer cites. Score = supported share.
- sufficient_context: is the final context enough to decide coverage? yes / no, with a reason.

The judge must not be the verdict model, so a judge that grades its own answers is refused.
Results go to results/<run_id>/judge.jsonl and a judge section at the end of summary.md.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from policycheck.config import Settings
from policycheck.eval.stats import bootstrap_interval
from policycheck.eval.trace import CaseTrace
from policycheck.llm.client import call_structured
from policycheck.llm.prompt_files import load_prompt, prompt_version

JUDGE_MAX_TOKENS = 2000
JUDGE_FILE = "judge.jsonl"
JUDGE_SECTION = "## LLM judge"
JUDGE_PROMPTS: tuple[str, ...] = ("judge_claims", "judge_claim", "judge_sufficiency")

ClaimLabel = Literal["supported", "not_supported"]
Sufficiency = Literal["yes", "no"]
TextLookup = Callable[[Sequence[str]], Mapping[str, str]]


class ClaimSplit(BaseModel):
    """The atomic claims of one answer."""

    claims: list[str] = Field(default_factory=list)


class ClaimJudgement(BaseModel):
    """One claim against the cited clauses."""

    label: ClaimLabel
    reason: str


class SufficiencyJudgement(BaseModel):
    """Whether the context is enough to decide coverage."""

    answer: Sufficiency
    reason: str


class JudgedClaim(BaseModel):
    index: int
    text: str
    label: ClaimLabel
    reason: str


class JudgeCase(BaseModel):
    """The judge's result for one case: every claim, the faithfulness score, and the sufficiency answer."""

    case_id: str
    policy_id: str
    scenario: str
    cited_clause_ids: list[str] = Field(default_factory=list)
    context_clause_ids: list[str] = Field(default_factory=list)
    claims: list[JudgedClaim] = Field(default_factory=list)
    faithfulness: float | None = None
    sufficient: Sufficiency | None = None
    sufficiency_reason: str = ""


def check_judge_model(settings: Settings) -> None:
    """Refuse a judge that is the verdict model: the judge must be a different model from the one it grades."""
    if settings.models.judge == settings.models.verdict:
        raise ValueError(
            f"models.judge ({settings.models.judge}) must differ from models.verdict ({settings.models.verdict})"
        )


def answer_text(trace: CaseTrace) -> str:
    """The text the judge splits: the summary, then each supporting finding's explanation."""
    parts = [trace.system_summary or "", *(f.explanation for f in trace.findings)]
    return "\n".join(part for part in parts if part.strip())


def clause_blocks(clause_ids: Sequence[str], texts: Mapping[str, str]) -> str:
    """The clauses as <clause id=...> blocks, in the given order. Unknown ids are skipped."""
    return "\n\n".join(f'<clause id="{cid}">\n{texts[cid]}\n</clause>' for cid in clause_ids if cid in texts)


def split_claims(answer: str) -> list[str]:
    """Atomic claims of an answer (one judge call)."""
    parsed, _meta = call_structured("judge", load_prompt("judge_claims"), answer, ClaimSplit, JUDGE_MAX_TOKENS)
    return [claim.strip() for claim in parsed.claims if claim.strip()]


def judge_claim(claim: str, cited_blocks: str) -> ClaimJudgement:
    """One claim against the cited clauses only (one judge call)."""
    user = (
        f"Claim:\n{claim}\n\n"
        f"Cited clauses (the only text you may rely on):\n{cited_blocks or '(the answer cites no clause)'}\n"
    )
    parsed, _meta = call_structured("judge", load_prompt("judge_claim"), user, ClaimJudgement, JUDGE_MAX_TOKENS)
    return parsed


def judge_sufficiency(scenario: str, context_blocks: str) -> SufficiencyJudgement:
    """Is the context sufficient to decide coverage for the scenario? (one judge call)."""
    user = f"Claim scenario:\n{scenario}\n\nPolicy clauses in the context:\n{context_blocks or '(none)'}\n"
    parsed, _meta = call_structured(
        "judge", load_prompt("judge_sufficiency"), user, SufficiencyJudgement, JUDGE_MAX_TOKENS
    )
    return parsed


def faithfulness_score(labels: Sequence[ClaimLabel]) -> float | None:
    """Share of supported claims. None when the answer made no claim."""
    if not labels:
        return None
    return sum(1 for label in labels if label == "supported") / len(labels)


def judge_trace(trace: CaseTrace, texts: Mapping[str, str]) -> JudgeCase:
    """Judge one traced case. texts maps clause_id to clause text for every cited or context clause."""
    cited = trace.cited_clause_ids()
    cited_blocks = clause_blocks(cited, texts)
    text = answer_text(trace)
    claims: list[JudgedClaim] = []
    for index, claim in enumerate(split_claims(text) if text else []):
        judgement = judge_claim(claim, cited_blocks)
        claims.append(JudgedClaim(index=index, text=claim, label=judgement.label, reason=judgement.reason))
    sufficiency = judge_sufficiency(trace.scenario, clause_blocks(trace.context_clause_ids, texts))
    return JudgeCase(
        case_id=trace.case_id,
        policy_id=trace.policy_id,
        scenario=trace.scenario,
        cited_clause_ids=cited,
        context_clause_ids=list(trace.context_clause_ids),
        claims=claims,
        faithfulness=faithfulness_score([c.label for c in claims]),
        sufficient=sufficiency.answer,
        sufficiency_reason=sufficiency.reason,
    )


def judgeable(traces: Sequence[CaseTrace]) -> list[CaseTrace]:
    """Traces with a verdict to judge (status ok, not a retrieval-only run)."""
    return [t for t in traces if t.status == "ok" and t.system_verdict is not None]


def judge_traces(traces: Sequence[CaseTrace], lookup: TextLookup) -> list[JudgeCase]:
    """Judge every judgeable trace. The clause texts for all of them are looked up once."""
    selected = judgeable(traces)
    ids = list(dict.fromkeys(cid for t in selected for cid in [*t.cited_clause_ids(), *t.context_clause_ids]))
    texts = dict(lookup(ids))
    return [judge_trace(t, texts) for t in selected]


def write_judge(run_dir: Path, cases: Sequence[JudgeCase]) -> Path:
    """judge.jsonl, one JSON line per case."""
    path = run_dir / JUDGE_FILE
    path.write_text("".join(c.model_dump_json() + "\n" for c in cases), encoding="utf-8")
    return path


def load_judge(run_dir: Path) -> list[JudgeCase]:
    """Read judge.jsonl back."""
    path = run_dir / JUDGE_FILE
    return [JudgeCase.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def judge_section(cases: Sequence[JudgeCase], settings: Settings) -> str:
    """The judge section of summary.md: faithfulness (mean over cases with claims, with a bootstrap 95% CI), the share
    of sufficient contexts (with CI), the judge model and the prompt versions."""
    def pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value * 100:.1f}%"

    faith = [c.faithfulness for c in cases if c.faithfulness is not None]
    suff = [1.0 if c.sufficient == "yes" else 0.0 for c in cases if c.sufficient is not None]
    faith_ci = bootstrap_interval(faith, resamples=settings.eval.bootstrap_resamples, seed=settings.eval.bootstrap_seed)
    suff_ci = bootstrap_interval(suff, resamples=settings.eval.bootstrap_resamples, seed=settings.eval.bootstrap_seed)

    def cell(interval) -> str:  # noqa: ANN001 - Interval or None
        if interval is None:
            return "n/a"
        return f"{interval.point * 100:.1f}% [{interval.lo * 100:.1f}, {interval.hi * 100:.1f}]"

    prompts = ", ".join(f"{name} {prompt_version(name)}" for name in JUDGE_PROMPTS)
    return "\n".join([
        JUDGE_SECTION,
        "",
        f"- judge model: {settings.models.judge} (verdict model: {settings.models.verdict})",
        f"- judge prompts: {prompts}",
        f"- cases judged: {len(cases)}; claims: {sum(len(c.claims) for c in cases)}",
        "",
        "| check | value (95% CI) | n |",
        "|---|---|---|",
        f"| faithfulness (supported share of claims, mean per case) | {cell(faith_ci)} | {len(faith)} |",
        f"| sufficient context (share judged yes) | {cell(suff_ci)} | {len(suff)} |",
        "",
        "Judge agreement with human labels: run `policycheck eval agreement --run <run_id>` (judge_sample.csv).",
        "",
    ])


def write_summary_with_judge(run_dir: Path, section: str) -> None:
    """summary.md with the judge section replaced (or appended when absent). Everything before the section is kept."""
    path = run_dir / "summary.md"
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    head, marker, _tail = text.partition(JUDGE_SECTION)
    base = head.rstrip() + "\n\n" if marker else (text.rstrip() + "\n\n" if text else "")
    path.write_text(base + section, encoding="utf-8")


def run_judge(
    run_dir: Path,
    traces: Sequence[CaseTrace],
    settings: Settings,
    lookup: TextLookup,
) -> list[JudgeCase]:
    """Judge a loaded run: writes judge.jsonl and the judge section of its summary.md. Returns the judged cases."""
    check_judge_model(settings)
    cases = judge_traces(traces, lookup)
    write_judge(run_dir, cases)
    write_summary_with_judge(run_dir, judge_section(cases, settings))
    return cases

