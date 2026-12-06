"""Tests for durable, idempotent, point-in-time-safe normalization reference statistics."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from charging_rec_feats import PROJECT_ROOT, SwapFeaturePipeline


def _payload() -> dict:
    return json.loads(
        (PROJECT_ROOT / "sample_data" / "swap_station_events_normal.json").read_text(
            encoding="utf-8"
        )
    )


class TestDurableReferenceDistribution(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "ref_state.sqlite3"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _pipeline(self) -> SwapFeaturePipeline:
        return SwapFeaturePipeline(db_path=self.db_path)

    def test_resubmitting_same_reference_history_never_drifts_stats_or_ranking(self) -> None:
        payload = _payload()
        pipeline = self._pipeline()
        first = pipeline.build_feature_batch(copy.deepcopy(payload), use_cache=False, export=False)
        stats_after_first = pipeline.norm_service.stats_snapshot()
        self.assertEqual(first["reference_ingestion"]["rows_ingested"], 4)

        for _ in range(3):
            repeated = pipeline.build_feature_batch(
                copy.deepcopy(payload), use_cache=False, export=False
            )
            self.assertEqual(repeated["reference_ingestion"]["rows_ingested"], 0)
            self.assertEqual(repeated["reference_ingestion"]["rows_duplicate_skipped"], 4)
            self.assertEqual(pipeline.norm_service.stats_snapshot(), stats_after_first)
            self.assertEqual(repeated["recommendations"], first["recommendations"])

        bays = stats_after_first["full_charged_bays"]
        self.assertEqual(bays.count, 4)
        self.assertAlmostEqual(bays.mean, 9.0, places=9)

    def test_service_restart_hydrates_identical_stats_and_ranking(self) -> None:
        payload = _payload()
        first_pipeline = self._pipeline()
        first = first_pipeline.build_feature_batch(
            copy.deepcopy(payload), use_cache=False, export=False
        )
        persisted_stats = first_pipeline.norm_service.stats_snapshot()

        # Simulate service restart: brand-new pipeline instance over the same WAL file.
        restarted = self._pipeline()
        restarted.norm_service.hydrate_generation(restarted.current_schema())
        self.assertEqual(restarted.norm_service.stats_snapshot(), persisted_stats)

        restarted_result = restarted.build_feature_batch(
            copy.deepcopy(payload), use_cache=False, export=False
        )
        self.assertEqual(restarted_result["reference_ingestion"]["rows_duplicate_skipped"], 4)
        self.assertEqual(restarted_result["recommendations"], first["recommendations"])

    def test_reference_samples_at_or_after_decision_ts_are_blocked(self) -> None:
        payload = _payload()
        decision_ts = int(payload["request_ts"])
        pipeline = self._pipeline()
        pipeline.build_feature_batch(copy.deepcopy(payload), use_cache=False)
        baseline_stats = pipeline.norm_service.stats_snapshot()

        leakage_payload = copy.deepcopy(payload)
        leakage_payload["batch_id"] = "ref-future-leak"
        leakage_payload["reference_history"] = [
            {
                "event_ts": decision_ts,  # exact boundary: strict half-open, must block
                "full_charged_bays": 1.0,
                "queue_length": 50.0,
                "queue_wait_sec": 3000.0,
                "swap_cycle_sec": 300.0,
                "pack_soh_ratio": 0.6,
                "grid_load_kw": 1500.0,
            },
            {
                "event_ts": decision_ts + 120,  # future: must block
                "full_charged_bays": 2.0,
                "queue_length": 40.0,
                "queue_wait_sec": 2400.0,
                "swap_cycle_sec": 280.0,
                "pack_soh_ratio": 0.62,
                "grid_load_kw": 1300.0,
            },
            {
                "event_ts": decision_ts - 1,  # strictly past: admitted
                "full_charged_bays": 11.0,
                "queue_length": 2.0,
                "queue_wait_sec": 150.0,
                "swap_cycle_sec": 215.0,
                "pack_soh_ratio": 0.94,
                "grid_load_kw": 380.0,
            },
        ]
        report = pipeline.build_feature_batch(leakage_payload, use_cache=False)
        ingestion = report["reference_ingestion"]
        self.assertEqual(ingestion["rows_future_blocked"], 2)
        self.assertEqual(ingestion["rows_ingested"], 1)
        self.assertEqual(len(ingestion["blocked_row_digests"]), 2)

        grown = pipeline.norm_service.stats_snapshot()
        # Only the single legitimate historical row was folded in.
        self.assertEqual(grown["full_charged_bays"].count, baseline_stats["full_charged_bays"].count + 1)

    def test_legacy_unit_reference_rows_are_bridged_before_entering_stats(self) -> None:
        payload = _payload()
        pipeline = self._pipeline()
        pipeline.build_feature_batch(copy.deepcopy(payload), use_cache=False)

        legacy_payload = copy.deepcopy(payload)
        legacy_payload["batch_id"] = "ref-legacy-units"
        legacy_payload["reference_history"] = [
            {
                "event_ts": int(payload["request_ts"]) - 600,
                "schema_version": "v1",
                "available_packs": 9.0,
                "waiting_cars": 3.0,
                "avg_wait_min": 5.0,          # minutes -> 300 seconds
                "swap_duration_ms": 220000.0,  # ms -> 220 seconds
                "battery_health_pct": 93.0,    # percent -> 0.93 ratio
                "power_draw_w": 400000.0,      # watts -> 400 kW
            }
        ]
        report = pipeline.build_feature_batch(legacy_payload, use_cache=False)
        self.assertEqual(report["reference_ingestion"]["rows_ingested"], 1)
        self.assertEqual(report["reference_ingestion"]["feature_observations_ingested"], 6)

        stats = pipeline.norm_service.stats_snapshot()
        # Base waits 160, 320, 110, 450 plus bridged 300 -> mean over 5.
        self.assertAlmostEqual(stats["queue_wait_sec"].mean, (160 + 320 + 110 + 450 + 300) / 5, places=9)
        self.assertAlmostEqual(stats["swap_cycle_sec"].mean, (210 + 235 + 200 + 250 + 220) / 5, places=9)
        self.assertAlmostEqual(stats["pack_soh_ratio"].mean, (0.94 + 0.92 + 0.95 + 0.91 + 0.93) / 5, places=9)
        self.assertAlmostEqual(stats["grid_load_kw"].mean, (360 + 470 + 320 + 520 + 400) / 5, places=9)

    def test_new_distinct_rows_grow_stats_but_duplicate_content_is_deduped(self) -> None:
        payload = _payload()
        pipeline = self._pipeline()
        pipeline.build_feature_batch(copy.deepcopy(payload), use_cache=False)

        grown_payload = copy.deepcopy(payload)
        grown_payload["batch_id"] = "ref-extra-rows"
        grown_payload["reference_history"] = [
            # Same content as an existing row -> ledger digest hits, skipped.
            payload["reference_history"][0],
            # Genuinely new in-bounds row -> absorbed.
            {
                "event_ts": int(payload["request_ts"]) - 30,
                "full_charged_bays": 15.0,
                "queue_length": 1.0,
                "queue_wait_sec": 95.0,
                "swap_cycle_sec": 190.0,
                "pack_soh_ratio": 0.96,
                "grid_load_kw": 290.0,
            },
            # Physically impossible glitch row -> rejected by bounds, no stat mutation.
            {
                "event_ts": int(payload["request_ts"]) - 20,
                "full_charged_bays": -9.0,
                "queue_wait_sec": 99999.0,
            },
        ]
        report = pipeline.build_feature_batch(grown_payload, use_cache=False)
        ingestion = report["reference_ingestion"]
        self.assertEqual(ingestion["rows_duplicate_skipped"], 1)
        self.assertEqual(ingestion["rows_ingested"], 1)
        self.assertEqual(ingestion["rows_invalid_skipped"], 1)
        stats = pipeline.norm_service.stats_snapshot()
        self.assertEqual(stats["full_charged_bays"].count, 5)

    def test_reference_stats_are_isolated_per_schema_generation(self) -> None:
        payload = _payload()
        pipeline = self._pipeline()
        pipeline.build_feature_batch(copy.deepcopy(payload), use_cache=False)
        gen1_stats = pipeline.norm_service.stats_snapshot()
        self.assertEqual(gen1_stats["full_charged_bays"].count, 4)

        pipeline.evolve_schema(
            expected_generation=1,
            schema_version="v2.1",
            operator_params={"window_sec": 900},
            change_note="generation isolation test",
            now_ts=int(payload["request_ts"]) + 5,
        )
        snapshot_gen2 = pipeline.current_schema()
        pipeline.norm_service.hydrate_generation(snapshot_gen2)
        self.assertEqual(pipeline.norm_service.stats_snapshot(), {})

        gen2_result = pipeline.build_feature_batch(copy.deepcopy(payload), use_cache=False)
        self.assertEqual(gen2_result["reference_ingestion"]["schema_generation"], 2)
        self.assertEqual(gen2_result["reference_ingestion"]["rows_ingested"], 4)

        # Gen 1 durable stats remain untouched in WAL and still hydrate deterministically.
        gen1_snapshot = pipeline.schema_service.history()[0]
        from charging_rec_feats.station_schema_evolver.contracts import SchemaGenerationSnapshot

        legacy_snapshot = SchemaGenerationSnapshot(
            generation=int(gen1_snapshot["generation"]),
            schema_version=str(gen1_snapshot["schema_version"]),
            param_digest=str(gen1_snapshot["param_digest"]),
            operator_params=dict(gen1_snapshot["operator_params"]),
            bridge_rules=pipeline.current_schema().bridge_rules,
            updated_by="test",
            updated_at=int(gen1_snapshot["updated_at"]),
        )
        pipeline.norm_service.hydrate_generation(legacy_snapshot)
        self.assertEqual(
            pipeline.norm_service.stats_snapshot()["full_charged_bays"].count,
            gen1_stats["full_charged_bays"].count,
        )

    def test_untimed_reference_rows_remain_supported_and_stay_idempotent(self) -> None:
        payload = _payload()
        # Existing sample rows carry no timestamp; they must keep working.
        self.assertNotIn("event_ts", payload["reference_history"][0])
        pipeline = self._pipeline()
        first = pipeline.build_feature_batch(copy.deepcopy(payload), use_cache=False)
        self.assertEqual(first["reference_ingestion"]["rows_future_blocked"], 0)
        self.assertEqual(first["reference_ingestion"]["rows_ingested"], 4)

        second = pipeline.build_feature_batch(copy.deepcopy(payload), use_cache=False)
        self.assertEqual(second["reference_ingestion"]["rows_duplicate_skipped"], 4)
        self.assertEqual(second["recommendations"], first["recommendations"])


if __name__ == "__main__":
    unittest.main()
