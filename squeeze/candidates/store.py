"""Experiment memory for candidate configs: SQLite, content-hash keyed.

Every candidate is stored once (by content hash) with its config JSON,
lineage, status, metrics, artifact receipt, and failure reason. The store
answers the two questions the search loop asks constantly: "has this exact
recipe been tried?" and "which finished candidates are Pareto-optimal?".
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from squeeze.candidates.schema import CandidateConfig

_SCHEMA = """
CREATE TABLE IF NOT EXISTS candidates (
    config_hash TEXT PRIMARY KEY,
    config_json TEXT NOT NULL,
    parent_hash TEXT,
    status TEXT NOT NULL DEFAULT 'proposed',
    failure_reason TEXT,
    artifact_path TEXT,
    artifact_sha256 TEXT,
    metrics_json TEXT,
    created_at REAL NOT NULL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS idx_candidates_status ON candidates(status);
"""

VALID_STATUSES = frozenset({"proposed", "running", "measured", "failed", "rejected"})

# Objectives are all minimized. Keys index into the metrics dict.
DEFAULT_OBJECTIVES = ("quality_loss", "generation_time_s", "peak_vram_mb", "model_size_mb")


@dataclass(frozen=True)
class CandidateRecord:
    config_hash: str
    config: CandidateConfig
    parent_hash: str | None
    status: str
    failure_reason: str | None
    artifact_path: str | None
    artifact_sha256: str | None
    metrics: dict | None


class ExperimentStore:
    def __init__(self, db_path: str | Path):
        self._conn = sqlite3.connect(str(db_path))
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def propose(self, config: CandidateConfig) -> str:
        """Insert a candidate if unseen. Returns its content hash either way."""
        digest = config.content_hash()
        self._conn.execute(
            "INSERT OR IGNORE INTO candidates"
            " (config_hash, config_json, parent_hash, created_at)"
            " VALUES (?, ?, ?, ?)",
            (digest, config.canonical_json(), config.parent_hash, time.time()),
        )
        self._conn.commit()
        return digest

    def seen(self, config: CandidateConfig) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM candidates WHERE config_hash = ?", (config.content_hash(),)
        ).fetchone()
        return row is not None

    def mark_running(self, config_hash: str) -> None:
        self._set_status(config_hash, "running")

    def record_failure(self, config_hash: str, reason: str) -> None:
        self._conn.execute(
            "UPDATE candidates SET status='failed', failure_reason=?, finished_at=?"
            " WHERE config_hash=?",
            (reason, time.time(), config_hash),
        )
        self._conn.commit()

    def record_measurement(
        self,
        config_hash: str,
        metrics: dict,
        artifact_path: str | None = None,
        artifact_sha256: str | None = None,
    ) -> None:
        self._conn.execute(
            "UPDATE candidates SET status='measured', metrics_json=?,"
            " artifact_path=?, artifact_sha256=?, finished_at=? WHERE config_hash=?",
            (
                json.dumps(metrics, sort_keys=True),
                artifact_path,
                artifact_sha256,
                time.time(),
                config_hash,
            ),
        )
        self._conn.commit()

    def get(self, config_hash: str) -> CandidateRecord | None:
        row = self._conn.execute(
            "SELECT config_hash, config_json, parent_hash, status, failure_reason,"
            " artifact_path, artifact_sha256, metrics_json"
            " FROM candidates WHERE config_hash=?",
            (config_hash,),
        ).fetchone()
        if row is None:
            return None
        return CandidateRecord(
            config_hash=row[0],
            config=CandidateConfig.from_dict(json.loads(row[1])),
            parent_hash=row[2],
            status=row[3],
            failure_reason=row[4],
            artifact_path=row[5],
            artifact_sha256=row[6],
            metrics=json.loads(row[7]) if row[7] else None,
        )

    def measured(self) -> list[CandidateRecord]:
        rows = self._conn.execute(
            "SELECT config_hash FROM candidates WHERE status='measured'"
        ).fetchall()
        return [self.get(r[0]) for r in rows]

    def failed_hashes(self) -> set[str]:
        rows = self._conn.execute(
            "SELECT config_hash FROM candidates WHERE status='failed'"
        ).fetchall()
        return {r[0] for r in rows}

    def pareto_frontier(
        self, objectives: tuple[str, ...] = DEFAULT_OBJECTIVES
    ) -> list[CandidateRecord]:
        """Non-dominated measured candidates over minimized objectives.

        A record missing any objective metric is excluded rather than guessed.
        """
        complete = [
            r
            for r in self.measured()
            if r.metrics and all(k in r.metrics for k in objectives)
        ]

        def dominates(a: CandidateRecord, b: CandidateRecord) -> bool:
            at = [a.metrics[k] for k in objectives]
            bt = [b.metrics[k] for k in objectives]
            return all(x <= y for x, y in zip(at, bt)) and any(
                x < y for x, y in zip(at, bt)
            )

        return [
            r
            for r in complete
            if not any(dominates(other, r) for other in complete if other is not r)
        ]

    def _set_status(self, config_hash: str, status: str) -> None:
        if status not in VALID_STATUSES:
            raise ValueError(f"unknown status {status!r}")
        self._conn.execute(
            "UPDATE candidates SET status=? WHERE config_hash=?", (status, config_hash)
        )
        self._conn.commit()
