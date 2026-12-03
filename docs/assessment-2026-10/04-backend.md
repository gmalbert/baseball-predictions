# 16 backend enhancements

Prefer improving the existing typed Python, DuckDB, Parquet, and read-service foundation before adding infrastructure. Proposed modules/tables below are new integration points unless marked existing. Examples show the important boundary, not all production error handling. See [assessment](01-current-site-assessment.md) and [research](06-research-and-inspiration.md).

## B01 — One canonical read model for every surface

**Priority P0 · Effort M · Extend `src/api/service.py` and presenters.** Have Home, Today, API, and exports consume a versioned decision view assembled from canonical predictions/quotes/decisions. Stop recomputing forecasts inside page scripts. Include blocked rows and provenance. Depends on M01/M02; enables F01/F02.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class ReleaseView:
    release_id: str
    snapshot_id: str
    model_run_id: str
    decisions: tuple[dict, ...]

def load_release_view(repository, release_id):
    manifest = repository.release_manifest(release_id)
    rows = repository.decision_view(release_id)
    return ReleaseView(release_id, manifest["snapshot_id"],
                       manifest["model_run_id"], tuple(rows))
```

**Acceptance:** parity fixtures compare all consumer outputs. Repository methods are proposed additions; enforce selection/line consistency in the stored view, not in page-specific string matching. Treat returned nested dictionaries as read-only or replace them with frozen domain models.

## B02 — Atomic publication of a whole release

**Priority P0 · Effort M · Extend gold publisher.** Existing atomic file replacements do not guarantee an atomic four-file release. Write a unique immutable release directory, validate every file, then atomically switch a small manifest pointer. Readers resolve it once per request. Keep prior releases for rollback.

```python
import json
import os
from uuid import uuid4

def publish_bundle(root, frames, validate):
    release_id = uuid4().hex
    bundle = root / "releases" / release_id
    bundle.mkdir(parents=True)
    for name, frame in frames.items():
        if name not in {"game_distributions", "bullpen", "lineups", "eligibility"}:
            raise ValueError("Unknown artifact")
        frame.to_parquet(bundle / f"{name}.parquet", index=False)
    validate(bundle)
    pointer = root / f"current.{release_id}.tmp"
    pointer.write_text(json.dumps({"release_id": release_id}), encoding="utf-8")
    os.replace(pointer, root / "current.json")
    return release_id
```

**Acceptance:** kill a publisher between any two writes; readers see either previous or complete new release. `validate` must require the complete set, schemas, row integrity, checksums, and provenance. A single writer and monotonic promotion rule prevent an older run winning a race. For object storage, use conditional pointer updates instead of assuming rename semantics; fsync policy determines power-loss durability.

## B03 — Canonical game and market identity

**Priority P0 · Effort M · Extend normalization/quote contracts.** Eliminate name-fragment joins and implicit handicaps. Every market identity includes game ID, period, side, actual point, player if relevant, and ruleset. Provider event mapping must include opponent/date/doubleheader. Book prices must not determine handicap sign.

```python
from decimal import Decimal

def market_key(game_id, market_id, selection, point, ruleset_id, player_id=None):
    if not game_id or not market_id or not ruleset_id:
        raise ValueError("Incomplete contract identity")
    normalized_point = None if point is None else Decimal(str(point)).normalize()
    if normalized_point is not None and not normalized_point.is_finite():
        raise ValueError("Non-finite point")
    return (str(game_id), market_id, selection, normalized_point,
            ruleset_id, player_id)
```

**Acceptance:** doubleheaders and opposing handicap signs produce distinct IDs; provider aliases resolve through audited mappings. SQL uniqueness must handle null points explicitly, since nullable unique keys differ across databases.

## B04 — Bitemporal facts and source revisions

**Priority P1 · Effort L · Extend existing observation/as-of modules.** Retain when a fact happened, when it was observed, and when it became available to this system. Corrections append revisions. An “as known then” forecast must never use a correction collected later. These fields are additions/adaptations to current raw contracts.

```python
def known_facts(frame, clock):
    visible = frame.loc[(frame["effective_at"] <= clock)
                        & (frame["available_at"] <= clock)]
    return (visible.sort_values(["available_at", "revision"])
            .drop_duplicates(["entity_id", "fact_type", "effective_at"], keep="last"))
```

**Acceptance:** archived correction fixtures produce different values before/after availability. Distinguish projected future facts from observed completed events in separate types; scheduled future starts need not satisfy this kernel's effective-time cutoff.

## B05 — Resilient provider adapters with bounded retry

**Priority P1 · Effort M · Extend ingestion base/provider clients.** Centralize HTTP timeouts, safe retries, source errors, caching headers, and rate-limit budgets. Replace broad silent exception handling with explicit unavailable states. Retry idempotent reads only; preserve provider payloads for replay.

```python
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

def provider_session():
    retry = Retry(total=3, backoff_factor=0.5,
                  status_forcelist=[429, 502, 503, 504],
                  allowed_methods=["GET"], respect_retry_after_header=True)
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session

def fetch_json(session, url):
    response = session.get(url, timeout=(3, 15))
    response.raise_for_status()
    return response.json()
```

**Acceptance:** simulate timeout, 429, malformed payload, and valid empty response. Add an adapter deadline/rate budget so repeated Retry-After values cannot stall an entire daily run. Record errors without credentials or authenticated URLs.

## B06 — Freshness-aware caching and revision invalidation

**Priority P1 · Effort M · Replace unversioned page caches.** Cache analytical tables by release ID, and quotes on a short bounded TTL. Eligibility always uses original observation time regardless of cache age. Load only the tables needed for a page.

```python
from pathlib import Path
import pandas as pd
import streamlit as st

@st.cache_data(ttl=3600, max_entries=32, show_spinner=False)
def load_release_table(root: str, release_id: str, artifact: str):
    if artifact not in {"game_distributions", "bullpen", "lineups", "eligibility"}:
        raise ValueError("Unknown artifact")
    if len(release_id) != 32 or any(c not in "0123456789abcdef" for c in release_id):
        raise ValueError("Invalid release ID")
    return pd.read_parquet(Path(root) / "releases" / release_id / f"{artifact}.parquet")
```

**Acceptance:** switching release IDs invalidates cached content without restart; filtered copies cannot mutate source state. `root` comes from server configuration, never a URL input. Quote cache time is not a substitute for quote age; stale data can remain visible as informational but not actionable.

## B07 — Durable change events and notification outbox

**Priority P2 · Effort L · Extend refresh/orchestration.** Emit lineup, starter, quote, and eligibility events with stable deduplication keys. Persist downstream notifications before sending, and track delivery attempts. This avoids double alerts and supports F06/F11. Start with an in-app inbox.

```sql
-- Proposed operational schema; PostgreSQL is an option if multi-worker writes are needed.
CREATE TABLE change_event (
  event_id TEXT PRIMARY KEY,
  game_id TEXT NOT NULL,
  event_type TEXT NOT NULL,
  observed_at TIMESTAMPTZ NOT NULL,
  payload JSONB NOT NULL
);
CREATE TABLE notification_outbox (
  user_id TEXT NOT NULL,
  event_id TEXT NOT NULL REFERENCES change_event(event_id),
  channel TEXT NOT NULL,
  delivered_at TIMESTAMPTZ,
  attempts INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (user_id, event_id, channel)
);
```

**Acceptance:** event + outbox insert share a transaction; retries are idempotent and recovery resumes undelivered entries. Add consent, lease/backoff/dead-letter logic before external channel delivery. No need for Kafka at current scale.

## B08 — Typed, bounded, versioned API resources

**Priority P1 · Effort M · Extend optional FastAPI app.** Replace the catch-all resource route with documented endpoints, response models, bounded pagination, and correct 404/422 behavior. Keep service semantics identical to UI. Optional `api` dependencies are already declared.

```python
from datetime import date
from fastapi import APIRouter, Query
from pydantic import BaseModel

class DecisionPage(BaseModel):
    release_id: str
    data: list[dict]
    next_after: str | None = None

def decision_router(repository):
    router = APIRouter(prefix="/v1")
    @router.get("/decisions", response_model=DecisionPage)
    def decisions(target_date: date, after: str | None = None,
                  limit: int = Query(100, ge=1, le=500)):
        return repository.decision_page(target_date, after, limit)
    return router
```

**Acceptance:** replace `list[dict]` with explicit domain response DTOs before release; cursor includes/pins release identity and deterministic ordering. Reject malformed/expired cursors, document unavailable/stale responses, and add request budgets for public endpoints.

## B09 — Append-only decisions, execution, and settlement revisions

**Priority P1 · Effort M · Extend `src/backtesting/ledger.py`.** Use distinct IDs for published decision, user execution, and settlement. Preserve corrections with revision events rather than updating a historic wager in place. Build projections for dashboard reporting.

```sql
-- Proposed DuckDB catalog migration; only the designated writer inserts.
CREATE TABLE journal_event (
  event_id VARCHAR PRIMARY KEY,
  user_id VARCHAR NOT NULL,
  execution_id VARCHAR NOT NULL,
  event_type VARCHAR NOT NULL,
  revision INTEGER NOT NULL,
  observed_at TIMESTAMPTZ NOT NULL,
  payload JSON NOT NULL,
  UNIQUE (user_id, execution_id, revision)
);
-- Replay the ordered events to derive an execution's current projection.
SELECT * FROM journal_event
WHERE user_id = ? AND execution_id = ?
ORDER BY revision, event_id;
```

**Acceptance:** duplicate settlement ingestion is harmless, void/push corrections are traceable, and user holdings are distinct from published recommendations. This is a development/single-writer option; B10/B13 are prerequisites for concurrent private use.

## B10 — Explicit analytical versus operational database boundaries

**Priority P1 · Effort M · Extend catalog connections/deployment.** Keep a dedicated writer for catalog/Parquet publication and serve immutable snapshots to analytical readers. If private journals/watchlists require multi-process writes, use an operational store such as PostgreSQL rather than pretending a Python lock protects all DuckDB workers. See [DuckDB concurrency documentation](https://duckdb.org/docs/lts/connect/concurrency).

```python
from contextlib import contextmanager
import duckdb

@contextmanager
def analytical_reader(snapshot_database):
    connection = duckdb.connect(str(snapshot_database), read_only=True)
    try:
        yield connection
    finally:
        connection.close()
```

**Acceptance:** readers access a completed snapshot DB, not a file simultaneously mutated by another process. Test deployment worker counts, locking, and restart behavior. Read-only mode alone does not make arbitrary read/write multi-process access safe. Avoid a shared mutable cached connection across sessions.

## B11 — Reproducible model and data manifests

**Priority P1 · Effort M · Extend existing model checksums/registry.** Attach input checksums, schema/feature version, git revision, lock hash, parameters, seed, training dates, and calibration selection record to each release. Verify before promotion or load. Record source access/retention constraints alongside assets.

```python
import hashlib

def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def verified_artifact(path, expected_hash):
    if file_sha256(path) != expected_hash:
        raise ValueError("Artifact checksum mismatch")
    return path
```

**Acceptance:** altered artifact bytes block loading; dataset/model versions in receipts match manifest. Checksums prove consistency only against a trusted manifest; they do not make untrusted pickle/joblib safe. Optional MLflow is an interface adapter, not a replacement for current registry contracts.

## B12 — Data and decision health that users can inspect

**Priority P1 · Effort M · Surface monitoring/incident modules.** Add health by provider, dataset, feature snapshot, model, quote contract, and release. Track availability, age, expected rows, failures, and blocked decisions; avoid a single “pipeline green” status when one source is stale.

```python
def health_grade(observed_at, now, max_age_seconds, valid_rows, expected_rows):
    if observed_at is None:
        return "unavailable"
    age = (now - observed_at).total_seconds()
    if age < 0:
        return "invalid_timestamp"
    if age > max_age_seconds:
        return "stale"
    if valid_rows < expected_rows:
        return "partial"
    return "healthy"
```

**Acceptance:** valid empty schedule can be healthy with expected rows zero; missing source is unavailable. Readiness checks include active model/release, while liveness checks stay independent of optional providers. Use per-source thresholds, not universal 180-second expiry.

## B13 — Private user data and server-side authorization

**Priority P1 when accounts launch · Effort L · New identity adapter.** Journal/watchlist features require authenticated identity, tenant-scoped repository methods, quotas, and private exports. Never trust a `user_id` received from a widget or URL. Public analytical views can remain anonymous.

```python
def private_journal(connection, principal, execution_id):
    # principal is supplied by verified server-side authentication middleware.
    if principal is None or not principal.authenticated:
        raise PermissionError("Authentication required")
    return connection.execute(
        "SELECT * FROM journal_event WHERE user_id = ? AND execution_id = ? "
        "ORDER BY revision", [principal.subject, execution_id]
    ).fetchall()
```

**Acceptance:** cross-user ID substitution returns no private data; tests cover every write/download endpoint. Use a standard identity provider and validated sessions/tokens; include row-level controls where supported. Do not cache private data without user identity in the key.

## B14 — Structured operational traces and latency budgets

**Priority P2 · Effort M · Extend orchestration logging.** Correlate run → source → feature → model → decision → release. Measure per-stage latency and failures, plus page load/rerun timings. This tells you whether the next investment should be data, compute, or layout.

```python
import logging
import time
from contextlib import contextmanager

@contextmanager
def timed_stage(run_id, stage):
    started = time.perf_counter()
    status = "ok"
    try:
        yield
    except Exception:
        status = "failed"
        raise
    finally:
        logging.info("stage_complete", extra={"run_id": run_id, "stage": stage,
                     "status": status, "elapsed_s": time.perf_counter()-started})
```

**Acceptance:** configure a JSON formatter to preserve extra fields; trace IDs appear in failures and health events. Log whitelisted metadata, never credentials, raw private journals, or query strings. Define observed p50/p95 before optimizing.

## B15 — Behavioral CI and disaster-recovery rehearsals

**Priority P1 · Effort M · Extend current strong CI.** Add market semantic fixtures, UI/export parity, correction replay, partial publication recovery, and degraded-provider journeys. Periodically restore an archived release and replay receipts. Smoke rendering alone misses the P0 findings.

```python
import numpy as np
from src.models.score_distribution import ScoreDistribution

def test_away_favorite_handicap_orientation():
    matrix = np.zeros((8, 8))
    matrix[5, 3] = 1.0  # Away wins by two.
    dist = ScoreDistribution(matrix)
    home_plus, away_minus, push = dist.run_line_probabilities(+1.5)
    assert (home_plus, away_minus, push) == (0.0, 1.0, 0.0)
```

**Acceptance:** add the companion away-win-by-one fixture, where away −1.5 must lose. Exercise consumers, not only this helper. Restore rehearsal verifies manifests/checksums and time-to-recovery using a temporary isolated destination; never overwrite production to test recovery.

## B16 — An executable capability inventory

**Priority P2 · Effort S · Align README/Info/roadmaps.** Publish which capabilities are wired, experimental, degraded, or unavailable, with model/source provenance. Generate page labels and docs from one release capability manifest. Current roadmap completion prose overstates some integration.

```python
def capability_inventory(release):
    return {
        "full_game": {"state": "active" if release["validated_full_game"] else "research",
                      "model_run_id": release["model_run_id"]},
        "props": {"state": "active" if release["validated_props"] else "research"},
        "live_quotes": {"state": "active" if release["quotes_fresh"] else "degraded"},
        "journal": {"state": "active" if release["private_store_ready"] else "unavailable"},
    }
```

**Acceptance:** capability status derives from validation/access/health records, not a manual boolean set by page code. CI catches documentation links to nonexistent modules, and Info shows current model/data revision plus research boundaries.
