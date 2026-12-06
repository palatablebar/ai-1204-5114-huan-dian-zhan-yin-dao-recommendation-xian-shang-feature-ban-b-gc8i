"""Service facade for Welford battery telemetry standardization and OOD screening."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from charging_rec_feats.battery_norm_encoder.contracts import (
    EncodedStationFeatures,
    NormEncoderConfig,
    ReferenceIngestionReport,
    WelfordMetricState,
)
from charging_rec_feats.battery_norm_encoder.reference_repository import (
    ReferenceStatsRepository,
    extract_reference_event_ts,
    reference_row_digest,
)
from charging_rec_feats.battery_norm_encoder.welford_encoder import WelfordNormEncoder
from charging_rec_feats.core.swap_wal_db import SwapWalStore
from charging_rec_feats.station_schema_evolver.contracts import SchemaGenerationSnapshot
from charging_rec_feats.swap_event_window.contracts import StationWindowFeatures


class BatteryNormEncoderService:
    """Fits Welford reference statistics and encodes station feature batches safely.

    When constructed with a :class:`SwapWalStore`, reference statistics are durably
    persisted per schema generation: re-submitting the same reference history is
    idempotent (content-hash ledger), reference samples at/after the decision
    timestamp are rejected as future leakage, legacy-unit rows are bridged via the
    active schema generation, and a service restart hydrates identical stats so
    ranking output stays stable. Without a store it keeps the original in-memory
    behavior for lightweight unit-test usage.
    """

    def __init__(
        self,
        policy: dict[str, Any] | None = None,
        store: SwapWalStore | None = None,
    ) -> None:
        self._config = NormEncoderConfig.from_policy(policy)
        self._encoder = WelfordNormEncoder(self._config)
        self._store = store
        self._repository = ReferenceStatsRepository(store) if store is not None else None
        self._hydrated_generation: int | None = None
        self._hydrated_digest: str | None = None

    @property
    def config(self) -> NormEncoderConfig:
        return self._config

    @property
    def is_durable(self) -> bool:
        return self._repository is not None

    # ------------------------------------------------------------------ in-memory
    def fit_reference(
        self,
        reference_rows: Iterable[Mapping[str, float]],
    ) -> dict[str, WelfordMetricState]:
        """Fit or update in-memory Welford reference statistics (non-durable mode)."""
        return self._encoder.fit_observations(reference_rows)

    def fit_from_window_features(
        self,
        station_windows: Iterable[StationWindowFeatures],
    ) -> dict[str, WelfordMetricState]:
        """Fit Welford statistics from non-empty historical station windows."""
        rows = [
            wf.canonical_features for wf in station_windows if not wf.bucket_empty
        ]
        return self._encoder.fit_observations(rows)

    # ------------------------------------------------------------------- durable
    def hydrate_generation(self, snapshot: SchemaGenerationSnapshot) -> dict[str, WelfordMetricState]:
        """Load durable Welford stats for the active generation into the in-memory encoder."""
        if self._repository is None:
            return self.stats_snapshot()
        persisted = self._repository.load_states(snapshot.generation, snapshot.param_digest)
        self._encoder.load_accumulator_states(persisted)
        self._hydrated_generation = snapshot.generation
        self._hydrated_digest = snapshot.param_digest
        return self.stats_snapshot()

    def ingest_reference_history(
        self,
        reference_rows: Sequence[dict[str, Any]],
        snapshot: SchemaGenerationSnapshot,
        decision_ts: int,
        bridge_callable: Any,
        recorded_at: int | None = None,
    ) -> ReferenceIngestionReport:
        """Fence, bridge, de-duplicate, and durably fold reference rows into Welford stats.

        - Rows carrying an observation timestamp >= ``decision_ts`` are blocked as
          future information (strict half-open point-in-time boundary).
        - Legacy fields are bridged into canonical units through the active schema
          generation's field bridge rules before touching any statistic.
        - Re-submitted identical rows are skipped via a per-generation content digest
          ledger, so repeated submissions can never drift mean/variance.
        """
        if self._repository is None:
            raise RuntimeError(
                "Durable reference ingestion requires a SwapWalStore-backed service."
            )

        # Always encode against the stats of the active generation, even if empty.
        self.hydrate_generation(snapshot)
        now_ts = int(recorded_at) if recorded_at is not None else int(decision_ts)

        received = len(reference_rows)
        blocked_digests: list[str] = []
        duplicate_digests: list[str] = []
        invalid_rows = 0
        future_blocked = 0
        ingested_rows = 0
        observations = 0
        pending: list[tuple[str, dict[str, float], int | None]] = []
        all_digests: list[str] = []

        bridged_rows: list[tuple[dict[str, float], int | None, str]] = []
        for raw_row in reference_rows:
            event_ts = extract_reference_event_ts(raw_row)
            canonical, _bridged = bridge_callable(raw_row, snapshot)
            if not canonical:
                invalid_rows += 1
                continue
            digest = reference_row_digest(canonical)
            bridged_rows.append((canonical, event_ts, digest))
            all_digests.append(digest)

        known = self._repository.known_digests(snapshot.generation, all_digests)

        for canonical, event_ts, digest in bridged_rows:
            if event_ts is not None and event_ts >= decision_ts:
                future_blocked += 1
                blocked_digests.append(digest)
                continue
            if digest in known:
                duplicate_digests.append(digest)
                continue
            known.add(digest)
            pending.append((digest, canonical, event_ts))

        ledger_entries: list[tuple[str, list[str], int | None, int]] = []
        for digest, canonical, event_ts in pending:
            absorbed = self._encoder.absorb_row(canonical)
            if not absorbed:
                # Every metric was non-finite or outside physical bounds.
                invalid_rows += 1
                continue
            ingested_rows += 1
            observations += len(absorbed)
            ledger_entries.append((digest, absorbed, event_ts, now_ts))

        if ledger_entries:
            self._repository.commit_ingestion(
                schema_generation=snapshot.generation,
                param_digest=snapshot.param_digest,
                ledger_entries=ledger_entries,
                welford_states=self._encoder.accumulator_states(),
                now_ts=now_ts,
            )

        return ReferenceIngestionReport(
            schema_generation=snapshot.generation,
            param_digest=snapshot.param_digest,
            decision_ts=int(decision_ts),
            rows_received=received,
            rows_duplicate_skipped=len(duplicate_digests),
            rows_future_blocked=future_blocked,
            rows_invalid_skipped=invalid_rows,
            rows_ingested=ingested_rows,
            feature_observations_ingested=observations,
            persisted_feature_count=len(self._encoder.accumulator_states()),
            blocked_row_digests=tuple(blocked_digests),
            duplicate_row_digests=tuple(duplicate_digests),
        )

    def stats_snapshot(self) -> dict[str, WelfordMetricState]:
        """Return immutable Welford state snapshot for inspection or audit."""
        return self._encoder.stats_snapshot()

    def encode_station(
        self,
        window_features: StationWindowFeatures,
        ood_z_threshold: float | None = None,
    ) -> EncodedStationFeatures:
        """Encode a single station window with zero-variance and OOD guards."""
        return self._encoder.encode_station(window_features, ood_z_override=ood_z_threshold)

    def encode_batch(
        self,
        station_windows: Mapping[str, StationWindowFeatures],
        ood_z_threshold: float | None = None,
    ) -> dict[str, EncodedStationFeatures]:
        """Encode all stations in deterministic sorted order with single-station invariance."""
        return {
            sid: self._encoder.encode_station(station_windows[sid], ood_z_override=ood_z_threshold)
            for sid in sorted(station_windows)
        }
