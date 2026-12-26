# `oellm-eval` Saved-State Verifier & Verified-Efficiency PoC

Apache-2.0 lightweight Python prototype demonstrating a proposed saved-state evaluation extension alongside `oellm-eval` for mutating tool-using AI agents operating on local SQLite state.

## Scope & Status

This repository is a standalone schema and plumbing proof-of-concept using scripted duplicate-write mutations and simulated GPU-second timings. It does not yet import upstream `oellm-eval` or run a live LLM; it demonstrates the proposed saved-state assertion and telemetry interface prior to consortium integration.

## Why This Matters (OpenEuroLLM / ELLIOT)

Surface/response-only agent evaluations miss silent state corruption, such as the AppWorld duplicate-write failure mode documented in `arXiv:2610.09142`, where a tool retry writes twice to backend state while the assistant reports a clean success message.

This PoC implements **6 realistic mutating SQLite tasks** (2 templates × 3 variants):
- `invoice_payment_settlement` (`eu_vat_invoice_01`, `hpc_grant_reimbursement_02`, `vendor_milestone_03`)
- `access_grant_provisioning` (`jupiter_compute_alloc_01`, `elliot_dataset_role_02`, `audit_reviewer_seat_03`)

And compares two verifiers on identical trajectories:

| Cohort (6 tasks) | `SurfaceResponseVerifier` | `SavedStateVerifier` (SQLite) |
|---|---|---|
| Clean single-write runs | `6/6` pass | `6/6` pass (`0/6` false alarms) |
| Duplicate-write runs | **`6/6` FALSE PASSES** | **`0/6` pass (`6/6` caught)** |

## Verified-Efficiency Telemetry (JUPITER 60s Energy Hook)

`oellm_eval_state_check/telemetry.py` cleanly separates:
1. **Wall-clock latency** (`wall_clock_seconds_total`)
2. **Compute time** (`gpu_seconds_total`, `gpu_seconds_per_verified_pass`)
3. **Out-of-band energy telemetry** (`energy_kwh_total`, `kwh_per_verified_task`) via `JupiterEnergyHook`, which integrates JUPITER's 60-second sampling windows (`sampling_interval_seconds = 60.0`) and reports `null` (`None`) on local hosts without calibrated rack meters, never conflating GPU-seconds with kWh.

## Quickstart

```bash
pip install pytest
pytest -v
python3 run_demo.py
```

Running `python3 run_demo.py` writes the `oellm-eval`-style JSON report to `results/demo_summary.json`.
