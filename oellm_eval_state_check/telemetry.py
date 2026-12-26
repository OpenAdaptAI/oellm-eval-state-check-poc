"""Verified-efficiency telemetry separating wall-clock time, GPU-seconds, and kWh.

Explicitly models the JUPITER HPC 60-second out-of-band energy telemetry cadence
so compute time (GPU-seconds) is NEVER conflated with measured energy (kWh).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class EnergySample:
    """A single out-of-band power/energy telemetry sample (e.g., JUPITER 60s window)."""

    window_start_s: float
    window_end_s: float
    avg_power_watts: float

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.window_end_s - self.window_start_s)

    @property
    def energy_kwh(self) -> float:
        # Watts * seconds / 3_600_000 = kWh
        return (self.avg_power_watts * self.duration_seconds) / 3_600_000.0


class EnergyTelemetryHook(Protocol):
    """Pluggable energy telemetry provider cleanly decoupled from compute-time metrics."""

    provider_name: str
    sampling_interval_seconds: float | None

    def measure_energy_kwh(
        self,
        window_start_s: float,
        window_end_s: float,
    ) -> float | None:
        """Return measured energy in kWh over [window_start_s, window_end_s], or None if unavailable."""
        ...


@dataclass
class SimulatedHostTelemetryHook:
    """Default local workstation hook: records no fabricated HPC kWh."""

    provider_name: str = "local_host_no_hardware_energy_meter"
    sampling_interval_seconds: float | None = None

    def measure_energy_kwh(
        self,
        window_start_s: float,
        window_end_s: float,
    ) -> float | None:
        # Local laptops/CI hosts without calibrated rack-level telemetry must report None
        # rather than guessing kWh from wall-clock or GPU-seconds.
        return None


@dataclass
class JupiterEnergyHook:
    """Explicit hook for JUPITER's 60-second out-of-band energy telemetry sampling.

    Integrates overlapping 60-second power telemetry windows into exact kWh.
    Returns None if the benchmark window has not been covered by at least one
    60-second hardware meter sample (preventing sub-cadence extrapolation errors).
    """

    samples: list[EnergySample] = field(default_factory=list)
    provider_name: str = "jupiter_out_of_band_60s_energy_telemetry"
    sampling_interval_seconds: float = 60.0

    def measure_energy_kwh(
        self,
        window_start_s: float,
        window_end_s: float,
    ) -> float | None:
        if not self.samples or window_end_s <= window_start_s:
            return None

        total_kwh = 0.0
        covered_seconds = 0.0
        for sample in self.samples:
            overlap_start = max(window_start_s, sample.window_start_s)
            overlap_end = min(window_end_s, sample.window_end_s)
            if overlap_end > overlap_start:
                overlap_s = overlap_end - overlap_start
                covered_seconds += overlap_s
                total_kwh += (sample.avg_power_watts * overlap_s) / 3_600_000.0

        if covered_seconds <= 0.0:
            return None
        return round(total_kwh, 9)


@dataclass(frozen=True)
class EfficiencyMetrics:
    """Separated wall-clock, compute-time, and energy telemetry per evaluation cohort."""

    wall_clock_seconds_total: float
    gpu_seconds_total: float
    surface_passed_tasks: int
    verified_passed_tasks: int
    gpu_seconds_per_surface_pass: float | None
    gpu_seconds_per_verified_pass: float | None
    energy_provider: str
    energy_sampling_interval_seconds: float | None
    energy_kwh_total: float | None
    kwh_per_verified_task: float | None


def compute_efficiency_metrics(
    *,
    wall_clock_seconds_total: float,
    gpu_seconds_total: float,
    surface_passed_tasks: int,
    verified_passed_tasks: int,
    energy_hook: EnergyTelemetryHook,
    window_start_s: float,
    window_end_s: float,
) -> EfficiencyMetrics:
    """Compute efficiency metrics with strict separation of compute time and energy."""
    energy_kwh = energy_hook.measure_energy_kwh(window_start_s, window_end_s)
    kwh_per_verified = (
        round(energy_kwh / verified_passed_tasks, 9)
        if (energy_kwh is not None and verified_passed_tasks > 0)
        else None
    )
    gpu_per_surface = (
        round(gpu_seconds_total / surface_passed_tasks, 4)
        if surface_passed_tasks > 0
        else None
    )
    gpu_per_verified = (
        round(gpu_seconds_total / verified_passed_tasks, 4)
        if verified_passed_tasks > 0
        else None
    )
    return EfficiencyMetrics(
        wall_clock_seconds_total=round(wall_clock_seconds_total, 6),
        gpu_seconds_total=round(gpu_seconds_total, 4),
        surface_passed_tasks=surface_passed_tasks,
        verified_passed_tasks=verified_passed_tasks,
        gpu_seconds_per_surface_pass=gpu_per_surface,
        gpu_seconds_per_verified_pass=gpu_per_verified,
        energy_provider=energy_hook.provider_name,
        energy_sampling_interval_seconds=energy_hook.sampling_interval_seconds,
        energy_kwh_total=energy_kwh,
        kwh_per_verified_task=kwh_per_verified,
    )
