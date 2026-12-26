"""oellm-eval-compatible saved-state verifier and verified-efficiency telemetry PoC."""

from .harness import OellmEvalTaskWrapper
from .tasks import build_default_tasks, MutatingSQLiteTask
from .telemetry import (
    EfficiencyMetrics,
    EnergySample,
    JupiterEnergyHook,
    SimulatedHostTelemetryHook,
)
from .verifiers import SavedStateVerifier, SurfaceResponseVerifier, VerificationResult

__all__ = [
    "EfficiencyMetrics",
    "EnergySample",
    "JupiterEnergyHook",
    "MutatingSQLiteTask",
    "OellmEvalTaskWrapper",
    "SavedStateVerifier",
    "SimulatedHostTelemetryHook",
    "SurfaceResponseVerifier",
    "VerificationResult",
    "build_default_tasks",
]
