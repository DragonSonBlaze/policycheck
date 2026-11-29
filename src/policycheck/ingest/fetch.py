"""Manifest-driven PDF verification and fetching."""

from __future__ import annotations

import csv
import hashlib
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, field_validator

FetchStatus = Literal["OK", "MISSING", "SHA_MISMATCH"]

BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


class ManifestRow(BaseModel):
    """Single document entry from data/manifest.csv."""

    policy_id: str
    insurer: str
    product: str
    doc_type: str
    uin: str
    file: str
    pages: int | None = None
    sha256: str
    source_url: str
    downloaded: str
    status: str

    @field_validator("pages", mode="before")
    @classmethod
    def _empty_pages_to_none(cls, value: object) -> int | None:
        if value is None or value == "":
            return None
        return int(value)  # type: ignore[arg-type]


class FetchResult(BaseModel):
    """Outcome of verifying or fetching a single manifest entry."""

    policy_id: str
    doc_type: str
    file: Path
    status: FetchStatus
    pages: int | None = None
    message: str | None = None


def load_manifest(manifest_path: Path) -> list[ManifestRow]:
    """Read and validate rows from manifest.csv."""
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return [ManifestRow.model_validate(row) for row in reader]


def compute_sha256(path: Path) -> str:
    """Compute lowercase hex SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, dest: Path, timeout: float = 30.0) -> None:
    """Download a single URL once using a standard browser User-Agent."""
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"Refusing non-HTTP URL: {url}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": BROWSER_USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with dest.open("wb") as out_fh:
                while chunk := response.read(65536):
                    out_fh.write(chunk)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} fetching {url}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error fetching {url}: {exc.reason}") from exc


def verify_or_fetch_row(
    row: ManifestRow,
    data_dir: Path,
    downloader: Callable[[str, Path], None] = download_file,
    printer: Callable[[str], None] = print,
) -> FetchResult:
    """Verify an existing file against its manifest SHA-256 or fetch if allowed."""
    target = data_dir / row.file
    expected_sha = row.sha256.strip().lower()

    if target.is_file():
        actual_sha = compute_sha256(target)
        if not expected_sha or actual_sha != expected_sha:
            msg = (
                f"SHA_MISMATCH: {target} "
                f"(expected={expected_sha or '<empty>'}, actual={actual_sha})"
            )
            return FetchResult(
                policy_id=row.policy_id,
                doc_type=row.doc_type,
                file=target,
                status="SHA_MISMATCH",
                pages=row.pages,
                message=msg,
            )
        return FetchResult(
            policy_id=row.policy_id,
            doc_type=row.doc_type,
            file=target,
            status="OK",
            pages=row.pages,
        )

    status_lower = row.status.strip().lower()
    if status_lower.startswith(("deferred", "pending")):
        printer(f"MISSING (deferred): {row.source_url}")
        return FetchResult(
            policy_id=row.policy_id,
            doc_type=row.doc_type,
            file=target,
            status="MISSING",
            pages=row.pages,
        )

    if "do not auto-refetch" in status_lower:
        printer(f"MISSING (manual download needed): {row.source_url}")
        return FetchResult(
            policy_id=row.policy_id,
            doc_type=row.doc_type,
            file=target,
            status="MISSING",
            pages=row.pages,
        )

    if status_lower.startswith("ok"):
        part_path = target.with_suffix(f"{target.suffix}.part")
        try:
            downloader(row.source_url, part_path)
            actual_sha = compute_sha256(part_path)
            if not expected_sha or actual_sha != expected_sha:
                part_path.unlink(missing_ok=True)
                msg = (
                    f"SHA_MISMATCH after downloading {row.source_url} to {target} "
                    f"(expected={expected_sha or '<empty>'}, actual={actual_sha})"
                )
                return FetchResult(
                    policy_id=row.policy_id,
                    doc_type=row.doc_type,
                    file=target,
                    status="SHA_MISMATCH",
                    pages=row.pages,
                    message=msg,
                )
            part_path.replace(target)
        except Exception:
            part_path.unlink(missing_ok=True)
            raise
        return FetchResult(
            policy_id=row.policy_id,
            doc_type=row.doc_type,
            file=target,
            status="OK",
            pages=row.pages,
        )

    printer(f"MISSING ({row.status}): {row.source_url}")
    return FetchResult(
        policy_id=row.policy_id,
        doc_type=row.doc_type,
        file=target,
        status="MISSING",
        pages=row.pages,
    )


def format_fetch_table(results: list[FetchResult]) -> str:
    """Format fetch/verification results as an aligned text table."""
    headers = ("policy_id", "doc_type", "status", "pages")
    rows = [
        (
            r.policy_id,
            r.doc_type,
            r.status,
            str(r.pages) if r.pages is not None else "-",
        )
        for r in results
    ]
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i])
        for i in range(4)
    ]
    fmt = f"{{:<{widths[0]}}}  {{:<{widths[1]}}}  {{:<{widths[2]}}}  {{:>{widths[3]}}}"
    lines = [
        fmt.format(*headers),
        fmt.format(*("-" * w for w in widths)),
        *(fmt.format(*row) for row in rows),
    ]
    return "\n".join(lines)


def fetch_corpus(
    manifest_path: Path,
    data_dir: Path,
    downloader: Callable[[str, Path], None] = download_file,
    printer: Callable[[str], None] = print,
) -> list[FetchResult]:
    """Verify and fetch all corpus documents defined in manifest.csv."""
    rows = load_manifest(manifest_path)
    return [
        verify_or_fetch_row(row, data_dir, downloader=downloader, printer=printer)
        for row in rows
    ]
