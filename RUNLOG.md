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
