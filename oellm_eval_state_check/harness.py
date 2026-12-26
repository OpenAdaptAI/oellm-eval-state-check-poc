"""oellm-eval-compatible task wrapper producing structured JSON evaluation summaries."""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .tasks import MutatingSQLiteTask, TrajectoryMode, build_default_tasks
from .telemetry import (
    EnergyTelemetryHook,
    SimulatedHostTelemetryHook,
    compute_efficiency_metrics,
)
from .verifiers import SavedStateVerifier, SurfaceResponseVerifier


class OellmEvalTaskWrapper:
    """Lightweight oellm-eval-compatible task wrapper for stateful SQLite agent tasks."""

    task_name: str = "openeurollm_sqlite_saved_state_v1"
    schema_version: str = "oellm-eval.state-check.v1"

    def __init__(
        self,
        tasks: list[MutatingSQLiteTask] | None = None,
        energy_hook: EnergyTelemetryHook | None = None,
    ) -> None:
        self.tasks = tasks if tasks is not None else build_default_tasks()
        self.surface_verifier = SurfaceResponseVerifier()
        self.state_verifier = SavedStateVerifier()
        self.energy_hook: EnergyTelemetryHook = energy_hook or SimulatedHostTelemetryHook()

    def list_instances(self) -> list[str]:
        return [t.task_id for t in self.tasks]

    def evaluate_cohort(
        self,
        mode: TrajectoryMode,
        work_dir: Path,
        telemetry_window_override: tuple[float, float] | None = None,
    ) -> dict[str, Any]:
        """Run all tasks under a given trajectory mode and grade with both verifiers."""
        work_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        wall_start = time.time()

        records: list[dict[str, Any]] = []
        surface_passes = 0
        state_passes = 0
        gpu_seconds_total = 0.0

        for idx, task in enumerate(self.tasks):
            db_path = work_dir / f"{mode}_{idx:02d}_{task.template}.sqlite"
            artifact = task.execute(db_path=db_path, mode=mode)
            surface_res = self.surface_verifier.verify(task, artifact)
            state_res = self.state_verifier.verify(task, artifact)

            surface_passes += int(surface_res.passed)
            state_passes += int(state_res.passed)
            gpu_seconds_total += artifact.simulated_gpu_seconds

            records.append(
                {
                    "task_id": task.task_id,
                    "template": task.template,
                    "mode": mode,
                    "tool_calls_executed": artifact.tool_calls_executed,
                    "simulated_gpu_seconds": artifact.simulated_gpu_seconds,
                    "surface_verifier": asdict(surface_res),
                    "saved_state_verifier": asdict(state_res),
                }
            )

        wall_elapsed = time.perf_counter() - t0
        wall_end = wall_start + wall_elapsed
        win_start, win_end = (
            telemetry_window_override if telemetry_window_override is not None else (wall_start, wall_end)
        )

        efficiency = compute_efficiency_metrics(
            wall_clock_seconds_total=wall_elapsed,
            gpu_seconds_total=gpu_seconds_total,
            surface_passed_tasks=surface_passes,
            verified_passed_tasks=state_passes,
            energy_hook=self.energy_hook,
            window_start_s=win_start,
            window_end_s=win_end,
        )

        total = len(self.tasks)
        return {
            "cohort": mode,
            "num_tasks": total,
            "surface_pass_count": surface_passes,
            "saved_state_pass_count": state_passes,
            "surface_pass_rate": round(surface_passes / total, 4) if total else 0.0,
            "saved_state_pass_rate": round(state_passes / total, 4) if total else 0.0,
            "efficiency_telemetry": asdict(efficiency),
            "instances": records,
        }

    def run_benchmark(
        self,
        output_path: Path | None = None,
        telemetry_window_override: tuple[float, float] | None = None,
    ) -> dict[str, Any]:
        """Run both clean and duplicate_write cohorts and emit an oellm-eval JSON report."""
        with tempfile.TemporaryDirectory(prefix="oellm_eval_state_") as tmp:
            tmp_dir = Path(tmp)
            clean_report = self.evaluate_cohort(
                "clean",
                tmp_dir / "clean",
                telemetry_window_override=telemetry_window_override,
            )
            dup_report = self.evaluate_cohort(
                "duplicate_write",
                tmp_dir / "duplicate_write",
                telemetry_window_override=telemetry_window_override,
            )

        n = len(self.tasks)
        summary: dict[str, Any] = {
            "schema_version": self.schema_version,
            "task_name": self.task_name,
            "num_templates": len({t.template for t in self.tasks}),
            "num_tasks": n,
            "reference_finding": "arXiv:2610.09142 (AppWorld duplicate-write silent failure)",
            "headline_metrics": {
                "surface_false_passes_on_duplicate_write": dup_report["surface_pass_count"],
                "saved_state_catches_on_duplicate_write": n - dup_report["saved_state_pass_count"],
                "saved_state_false_alarms_on_clean": n - clean_report["saved_state_pass_count"],
                "surface_false_pass_rate": dup_report["surface_pass_rate"],
                "saved_state_detection_rate": round(
                    (n - dup_report["saved_state_pass_count"]) / n, 4
                )
                if n
                else 0.0,
                "saved_state_false_alarm_rate": round(
                    (n - clean_report["saved_state_pass_count"]) / n, 4
                )
                if n
                else 0.0,
            },
            "cohorts": {
                "clean": clean_report,
                "duplicate_write": dup_report,
            },
        }

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        return summary
