#!/usr/bin/env python3
"""Run the oellm-eval saved-state verifier PoC and save results/demo_summary.json."""

from __future__ import annotations

from pathlib import Path

from oellm_eval_state_check import OellmEvalTaskWrapper


def main() -> None:
    root = Path(__file__).resolve().parent
    out_path = root / "results" / "demo_summary.json"
    wrapper = OellmEvalTaskWrapper()
    summary = wrapper.run_benchmark(output_path=out_path)
    m = summary["headline_metrics"]
    print(f"oellm-eval task: {summary['task_name']} ({summary['num_tasks']} tasks)")
    print(
        f"  Duplicate-write cohort -> Surface verifier false passes: "
        f"{m['surface_false_passes_on_duplicate_write']}/{summary['num_tasks']}"
    )
    print(
        f"  Duplicate-write cohort -> Saved-state verifier catches:  "
        f"{m['saved_state_catches_on_duplicate_write']}/{summary['num_tasks']}"
    )
    print(
        f"  Clean cohort           -> Saved-state false alarms:      "
        f"{m['saved_state_false_alarms_on_clean']}/{summary['num_tasks']}"
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
