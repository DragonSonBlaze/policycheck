"""Tests for manifest-driven fetch and SHA-256 verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

from policycheck.ingest.fetch import fetch_corpus, format_fetch_table, load_manifest


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    header = "policy_id,insurer,product,doc_type,uin,file,pages,sha256,source_url,downloaded,status\n"
    lines = [header]
    for r in rows:
        vals = [
            r.get("policy_id", "p1"),
            r.get("insurer", "Ins"),
            r.get("product", "Prod"),
            r.get("doc_type", "wording"),
            r.get("uin", "UIN1"),
            r.get("file", "raw/p1_pw.pdf"),
            r.get("pages", "10"),
            r.get("sha256", ""),
            r.get("source_url", "https://example.com/p1.pdf"),
            r.get("downloaded", "2026-11-29"),
            r.get("status", "ok"),
        ]
        lines.append(",".join(vals) + "\n")
    path.write_text("".join(lines), encoding="utf-8")


def test_tampered_file_reported_as_sha_mismatch(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True)

    original = b"%PDF-1.4 original content"
    expected_sha = hashlib.sha256(original).hexdigest()
    tampered = b"%PDF-1.4 original contenT"  # 1 byte changed
    pdf_path = raw_dir / "p1_pw.pdf"
    pdf_path.write_bytes(tampered)

    manifest = data_dir / "manifest.csv"
    _write_manifest(manifest, [{"file": "raw/p1_pw.pdf", "sha256": expected_sha}])

    results = fetch_corpus(manifest, data_dir)
    assert len(results) == 1
    assert results[0].status == "SHA_MISMATCH"
    assert str(pdf_path) in (results[0].message or "")
    assert "SHA_MISMATCH" in format_fetch_table(results)


def test_missing_deferred_and_manual_never_fetch(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "raw").mkdir(parents=True)
    manifest = data_dir / "manifest.csv"
    _write_manifest(
        manifest,
        [
            {
                "policy_id": "niva",
                "file": "raw/niva_pw.pdf",
                "pages": "",
                "status": "deferred-v2 (502)",
                "source_url": "https://example.com/niva.pdf",
            },
            {
                "policy_id": "icici",
                "file": "raw/icici_pw.pdf",
                "pages": "97",
                "status": "ok-manual-download (do not auto-refetch)",
                "source_url": "https://example.com/icici.pdf",
            },
        ],
    )

    called: list[str] = []

    def fake_downloader(url: str, dest: Path) -> None:
        called.append(url)

    messages: list[str] = []
    results = fetch_corpus(manifest, data_dir, downloader=fake_downloader, printer=messages.append)

    assert called == []
    assert [r.status for r in results] == ["MISSING", "MISSING"]
    assert messages == [
        "MISSING (deferred): https://example.com/niva.pdf",
        "MISSING (manual download needed): https://example.com/icici.pdf",
    ]


def test_missing_ok_downloads_once_and_verifies_sha(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "raw").mkdir(parents=True)
    content = b"%PDF-1.4 downloaded"
    expected_sha = hashlib.sha256(content).hexdigest()
    manifest = data_dir / "manifest.csv"
    _write_manifest(
        manifest,
        [{"policy_id": "p1", "file": "raw/p1_pw.pdf", "sha256": expected_sha, "status": "ok"}],
    )

    def fake_downloader(url: str, dest: Path) -> None:
        dest.write_bytes(content)

    results = fetch_corpus(manifest, data_dir, downloader=fake_downloader)
    assert len(results) == 1
    assert results[0].status == "OK"
    assert (data_dir / "raw/p1_pw.pdf").read_bytes() == content


def test_missing_ok_download_mismatch_fails_and_cleans_part(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "raw").mkdir(parents=True)
    expected_sha = hashlib.sha256(b"expected").hexdigest()
    manifest = data_dir / "manifest.csv"
    _write_manifest(
        manifest,
        [{"policy_id": "p1", "file": "raw/p1_pw.pdf", "sha256": expected_sha, "status": "ok"}],
    )

    def bad_downloader(url: str, dest: Path) -> None:
        dest.write_bytes(b"corrupted")

    results = fetch_corpus(manifest, data_dir, downloader=bad_downloader)
    assert results[0].status == "SHA_MISMATCH"
    assert not (data_dir / "raw/p1_pw.pdf").exists()
    assert not (data_dir / "raw/p1_pw.pdf.part").exists()


def test_repo_manifest_parses() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    rows = load_manifest(repo_root / "data" / "manifest.csv")
    assert len(rows) == 11
