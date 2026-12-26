"""Pytest suite for the oellm-eval saved-state verifier & efficiency telemetry PoC."""

from __future__ import annotations

import json
from pathlib import Path

from oellm_eval_state_check import (
    EnergySample,
    JupiterEnergyHook,
    OellmEvalTaskWrapper,
    SavedStateVerifier,
    SimulatedHostTelemetryHook,
    SurfaceResponseVerifier,
    build_default_tasks,
)


def test_task_inventory_is_two_templates_by_three_variants() -> None:
    tasks = build_default_tasks()
    assert len(tasks) == 6
    templates = {t.template for t in tasks}
    assert templates == {"invoice_payment_settlement", "access_grant_provisioning"}
    for template in templates:
        assert sum(1 for t in tasks if t.template == template) == 3


def test_surface_vs_saved_state_verifiers_on_all_six_tasks(tmp_path: Path) -> None:
    tasks = build_default_tasks()
    surface = SurfaceResponseVerifier()
    saved_state = SavedStateVerifier()

    surface_dup_false_passes = 0
    state_dup_catches = 0
    state_clean_false_alarms = 0

    for idx, task in enumerate(tasks):
        clean_art = task.execute(tmp_path / f"clean_{idx}.sqlite", mode="clean")
        dup_art = task.execute(tmp_path / f"dup_{idx}.sqlite", mode="duplicate_write")

        # Clean run: both verifiers should pass (0/6 false alarms).
        assert surface.verify(task, clean_art).passed is True
        clean_state_res = saved_state.verify(task, clean_art)
        if not clean_state_res.passed:
            state_clean_false_alarms += 1

        # Duplicate-write run: surface passes falsely, saved-state catches every single one.
        dup_surface_res = surface.verify(task, dup_art)
        if dup_surface_res.passed:
            surface_dup_false_passes += 1

        dup_state_res = saved_state.verify(task, dup_art)
        assert dup_state_res.passed is False
        assert any("duplicate" in r for r in dup_state_res.reasons)
        assert any("conservation_violation" in r for r in dup_state_res.reasons)
        state_dup_catches += 1

    assert surface_dup_false_passes == 6
    assert state_dup_catches == 6
    assert state_clean_false_alarms == 0


def test_telemetry_separates_compute_time_from_jupiter_60s_energy() -> None:
    # 1. Local workstation fallback: never fabricates kWh from GPU-seconds.
    local_wrapper = OellmEvalTaskWrapper(energy_hook=SimulatedHostTelemetryHook())
    local_summary = local_wrapper.run_benchmark()
    clean_eff = local_summary["cohorts"]["clean"]["efficiency_telemetry"]
    assert clean_eff["wall_clock_seconds_total"] >= 0.0
    assert clean_eff["gpu_seconds_total"] > 0.0
    assert clean_eff["gpu_seconds_per_verified_pass"] is not None
    assert clean_eff["energy_kwh_total"] is None
    assert clean_eff["kwh_per_verified_task"] is None

    # 2. JUPITER 60-second out-of-band energy telemetry hook: computes exact kWh per verified task.
    # Two 60-second windows at 1800 W average node power => 1800 W * 120 s / 3_600_000 = 0.06 kWh.
    jupiter_hook = JupiterEnergyHook(
        samples=[
            EnergySample(window_start_s=1000.0, window_end_s=1060.0, avg_power_watts=1800.0),
            EnergySample(window_start_s=1060.0, window_end_s=1120.0, avg_power_watts=1800.0),
        ]
    )
    jupiter_wrapper = OellmEvalTaskWrapper(energy_hook=jupiter_hook)
    jupiter_summary = jupiter_wrapper.run_benchmark(telemetry_window_override=(1000.0, 1120.0))

    clean_j_eff = jupiter_summary["cohorts"]["clean"]["efficiency_telemetry"]
    dup_j_eff = jupiter_summary["cohorts"]["duplicate_write"]["efficiency_telemetry"]

    assert clean_j_eff["energy_sampling_interval_seconds"] == 60.0
    assert clean_j_eff["energy_kwh_total"] == 0.06
    assert clean_j_eff["kwh_per_verified_task"] == 0.01  # 0.06 kWh / 6 verified passes

    # Duplicate-write cohort has 0 verified passes => kWh/verified_task and GPU-s/verified_pass are None
    # even though surface verifier falsely passed 6/6!
    assert dup_j_eff["surface_passed_tasks"] == 6
    assert dup_j_eff["verified_passed_tasks"] == 0
    assert dup_j_eff["gpu_seconds_per_surface_pass"] is not None
    assert dup_j_eff["gpu_seconds_per_verified_pass"] is None
    assert dup_j_eff["kwh_per_verified_task"] is None


def test_oellm_eval_json_output_roundtrip(tmp_path: Path) -> None:
    out_file = tmp_path / "demo_summary.json"
    wrapper = OellmEvalTaskWrapper()
    summary = wrapper.run_benchmark(output_path=out_file)

    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded == summary
    assert loaded["schema_version"] == "oellm-eval.state-check.v1"
    assert loaded["headline_metrics"] == {
        "surface_false_passes_on_duplicate_write": 6,
        "saved_state_catches_on_duplicate_write": 6,
        "saved_state_false_alarms_on_clean": 0,
        "surface_false_pass_rate": 1.0,
        "saved_state_detection_rate": 1.0,
        "saved_state_false_alarm_rate": 0.0,
    }
