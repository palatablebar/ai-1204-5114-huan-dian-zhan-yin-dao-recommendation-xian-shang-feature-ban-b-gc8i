"""WAL-backed durable Welford reference statistics and idempotent ingestion ledger."""

from __future__ import annotations

import json
from typing import Any, Iterable

from charging_rec_feats.core.swap_wal_db import SwapWalStore, canonical_json_digest

# Envelope keys that describe a reference sample but are not canonical metric values.
REFERENCE_ENVELOPE_KEYS: frozenset[str] = frozenset(
    {
        "event_ts",
        "ts",
        "timestamp",
        "observed_at",
        "label_available_ts",
        "reference_ts",
        "schema_version",
        "source_schema",
        "metrics",
    }
)
_REFERENCE_TS_KEYS: tuple[str, ...] = (
    "event_ts",
    "reference_ts",
    "observed_at",
    "timestamp",
    "ts",
)


def extract_reference_event_ts(raw_row: dict[str, Any]) -> int | None:
    """Extract the observation timestamp of a reference row, or None when untimed."""
    for key in _REFERENCE_TS_KEYS:
        value = raw_row.get(key)
        if value is not None:
            return int(value)
    nested = raw_row.get("metrics")
    if isinstance(nested, dict):
        for key in _REFERENCE_TS_KEYS:
            value = nested.get(key)
            if value is not None:
                return int(value)
    return None


def reference_row_digest(canonical_metrics: dict[str, float]) -> str:
    """Compute the stable content digest used to make re-submitted batches idempotent."""
    return canonical_json_digest(canonical_metrics, length=24)


class ReferenceStatsRepository:
    """Durable per-generation Welford reference stats with content-hash idempotency."""

    def __init__(self, store: SwapWalStore) -> None:
        self._store = store

    def load_states(
        self,
        schema_generation: int,
        param_digest: str,
    ) -> dict[str, tuple[int, float, float]]:
        """Load persisted (count, mean, m2) Welford triples for one schema generation."""
        with self._store.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT feature_name, sample_count, mean, m2
                FROM norm_reference_stats
                WHERE schema_generation = ? AND param_digest = ?
                ORDER BY feature_name ASC;
                """,
                (schema_generation, param_digest),
            ).fetchall()
        return {
            str(row["feature_name"]): (
                int(row["sample_count"]),
                float(row["mean"]),
                float(row["m2"]),
            )
            for row in rows
        }

    def known_digests(
        self,
        schema_generation: int,
        row_digests: Iterable[str],
    ) -> set[str]:
        """Return the subset of content digests already ingested for this generation."""
        digests = list(dict.fromkeys(row_digests))
        if not digests:
            return set()
        placeholders = ",".join("?" for _ in digests)
        with self._store.read_connection() as conn:
            rows = conn.execute(
                f"""
                SELECT row_digest FROM norm_reference_ingest_ledger
                WHERE schema_generation = ? AND row_digest IN ({placeholders});
                """,
                (schema_generation, *digests),
            ).fetchall()
        return {str(row["row_digest"]) for row in rows}

    def commit_ingestion(
        self,
        schema_generation: int,
        param_digest: str,
        ledger_entries: Iterable[tuple[str, list[str], int | None, int]],
        welford_states: dict[str, tuple[int, float, float]],
        now_ts: int,
    ) -> None:
        """Atomically upsert ingested ledger rows and the resulting Welford states."""
        entries = list(ledger_entries)
        with self._store.transaction() as conn:
            for row_digest, feature_names, event_ts, ingested_at in entries:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO norm_reference_ingest_ledger (
                        schema_generation, row_digest, feature_names_json, event_ts, ingested_at
                    ) VALUES (?, ?, ?, ?, ?);
                    """,
                    (
                        schema_generation,
                        row_digest,
                        json.dumps(sorted(feature_names), ensure_ascii=False),
                        event_ts,
                        ingested_at,
                    ),
                )
            for feature_name in sorted(welford_states):
                count, mean, m2 = welford_states[feature_name]
                conn.execute(
                    """
                    INSERT INTO norm_reference_stats (
                        schema_generation, param_digest, feature_name,
                        sample_count, mean, m2, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(schema_generation, param_digest, feature_name) DO UPDATE SET
                        sample_count = excluded.sample_count,
                        mean = excluded.mean,
                        m2 = excluded.m2,
                        updated_at = excluded.updated_at;
                    """,
                    (
                        schema_generation,
                        param_digest,
                        feature_name,
                        int(count),
                        float(mean),
                        float(m2),
                        int(now_ts),
                    ),
                )

    def list_ledger(
        self,
        schema_generation: int,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List recent ingested reference digests for audit and inspection."""
        with self._store.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT row_digest, feature_names_json, event_ts, ingested_at
                FROM norm_reference_ingest_ledger
                WHERE schema_generation = ?
                ORDER BY ingested_at DESC, row_digest DESC
                LIMIT ?;
                """,
                (schema_generation, max(1, int(limit))),
            ).fetchall()
        return [
            {
                "row_digest": str(row["row_digest"]),
                "feature_names": json.loads(row["feature_names_json"]),
                "event_ts": None if row["event_ts"] is None else int(row["event_ts"]),
                "ingested_at": int(row["ingested_at"]),
            }
            for row in rows
        ]
