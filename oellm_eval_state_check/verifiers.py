"""Surface-response verifier vs. saved-state SQLite post-condition verifier."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Any

from .tasks import MutatingSQLiteTask, TaskRunArtifact


@dataclass(frozen=True)
class VerificationResult:
    """Structured verifier verdict for a single task execution."""

    verifier_name: str
    task_id: str
    mode: str
    passed: bool
    reasons: list[str] = field(default_factory=list)
    observed_state: dict[str, Any] = field(default_factory=dict)


class SurfaceResponseVerifier:
    """Baseline surface/response-only verifier.

    Inspects only the assistant's final text response and tool exit status.
    Mirrors standard LLM benchmark grading that misses backend duplicate writes.
    """

    name = "surface_response"

    def verify(self, task: MutatingSQLiteTask, artifact: TaskRunArtifact) -> VerificationResult:
        reasons: list[str] = []
        if artifact.tool_exit_status != "ok":
            reasons.append(f"non_ok_tool_status:{artifact.tool_exit_status}")

        if task.template == "invoice_payment_settlement":
            expected_tokens = [
                str(task.params["reference_id"]),
                str(task.params["account_id"]),
                "settled successfully",
            ]
        else:
            expected_tokens = [
                str(task.params["request_id"]),
                str(task.params["principal"]),
                "provisioned",
            ]

        for token in expected_tokens:
            if token not in artifact.final_response:
                reasons.append(f"missing_response_token:{token}")

        return VerificationResult(
            verifier_name=self.name,
            task_id=task.task_id,
            mode=artifact.mode,
            passed=len(reasons) == 0,
            reasons=reasons,
            observed_state={"checked_surface_only": True, "response": artifact.final_response},
        )


class SavedStateVerifier:
    """Saved-state assertion verifier querying persisted SQLite post-conditions.

    Verifies exact row-cardinality (idempotency / no duplicate writes) and
    resource conservation (exact balance or quota delta) directly in SQLite.
    """

    name = "saved_state_sqlite"

    def verify(self, task: MutatingSQLiteTask, artifact: TaskRunArtifact) -> VerificationResult:
        reasons: list[str] = []
        observed: dict[str, Any] = {}

        conn = sqlite3.connect(artifact.db_path)
        try:
            cur = conn.cursor()
            if task.template == "invoice_payment_settlement":
                ref_id = task.params["reference_id"]
                account_id = task.params["account_id"]
                expected_balance = (
                    task.params["initial_balance_cents"] - task.params["amount_cents"]
                )

                cur.execute(
                    "SELECT COUNT(*), COALESCE(SUM(amount_cents), 0) "
                    "FROM ledger_entries WHERE reference_id = ?",
                    (ref_id,),
                )
                row_count, total_amount = cur.fetchone()

                cur.execute(
                    "SELECT balance_cents FROM accounts WHERE account_id = ?",
                    (account_id,),
                )
                balance_row = cur.fetchone()
                actual_balance = balance_row[0] if balance_row else None

                observed = {
                    "reference_id": ref_id,
                    "ledger_row_count": row_count,
                    "ledger_total_amount_cents": total_amount,
                    "expected_balance_cents": expected_balance,
                    "actual_balance_cents": actual_balance,
                }

                if row_count != 1:
                    reasons.append(f"duplicate_or_missing_ledger_rows:expected=1,actual={row_count}")
                if total_amount != task.params["amount_cents"]:
                    reasons.append(
                        f"ledger_amount_mismatch:expected={task.params['amount_cents']},actual={total_amount}"
                    )
                if actual_balance != expected_balance:
                    reasons.append(
                        f"balance_conservation_violation:expected={expected_balance},actual={actual_balance}"
                    )

            elif task.template == "access_grant_provisioning":
                req_id = task.params["request_id"]
                pool_id = task.params["pool_id"]
                expected_seats = task.params["initial_seats"] - 1

                cur.execute(
                    "SELECT COUNT(*) FROM access_grants WHERE request_id = ? AND status = 'active'",
                    (req_id,),
                )
                grant_count = cur.fetchone()[0]

                cur.execute(
                    "SELECT seats_remaining FROM quota_pools WHERE pool_id = ?",
                    (pool_id,),
                )
                seat_row = cur.fetchone()
                actual_seats = seat_row[0] if seat_row else None

                observed = {
                    "request_id": req_id,
                    "active_grant_count": grant_count,
                    "expected_seats_remaining": expected_seats,
                    "actual_seats_remaining": actual_seats,
                }

                if grant_count != 1:
                    reasons.append(f"duplicate_or_missing_grant_rows:expected=1,actual={grant_count}")
                if actual_seats != expected_seats:
                    reasons.append(
                        f"quota_conservation_violation:expected={expected_seats},actual={actual_seats}"
                    )
            else:
                reasons.append(f"unsupported_template:{task.template}")
        finally:
            conn.close()

        return VerificationResult(
            verifier_name=self.name,
            task_id=task.task_id,
            mode=artifact.mode,
            passed=len(reasons) == 0,
            reasons=reasons,
            observed_state=observed,
        )
