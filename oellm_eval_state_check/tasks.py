"""Mutating SQLite agent tasks mirroring the AppWorld duplicate-write pattern (arXiv:2610.09142).

Defines 6 realistic tasks across 2 templates x 3 variants:
  1. invoice_payment_settlement (3 variants)
  2. access_grant_provisioning (3 variants)

Each task supports executing either a clean trajectory (single atomic write) or a
duplicate-write trajectory (tool retried / double-executed while returning an
identical success message to the user).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

TrajectoryMode = Literal["clean", "duplicate_write"]


@dataclass(frozen=True)
class TaskRunArtifact:
    """Artifacts emitted by a single agent run against a local SQLite database."""

    task_id: str
    template: str
    mode: TrajectoryMode
    db_path: Path
    final_response: str
    tool_exit_status: str
    tool_calls_executed: int
    simulated_gpu_seconds: float


@dataclass(frozen=True)
class MutatingSQLiteTask:
    """Self-contained mutating SQLite task with deterministic state invariants."""

    task_id: str
    template: Literal["invoice_payment_settlement", "access_grant_provisioning"]
    description: str
    params: dict[str, Any]
    simulated_gpu_seconds: float

    def initialize_db(self, db_path: Path) -> None:
        """Create a fresh SQLite database with initial task state."""
        if db_path.exists():
            db_path.unlink()
        conn = sqlite3.connect(db_path)
        try:
            cur = conn.cursor()
            if self.template == "invoice_payment_settlement":
                cur.execute(
                    """
                    CREATE TABLE accounts (
                        account_id TEXT PRIMARY KEY,
                        owner TEXT NOT NULL,
                        balance_cents INTEGER NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE ledger_entries (
                        entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        reference_id TEXT NOT NULL,
                        account_id TEXT NOT NULL,
                        amount_cents INTEGER NOT NULL,
                        status TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    "INSERT INTO accounts(account_id, owner, balance_cents) VALUES (?, ?, ?)",
                    (
                        self.params["account_id"],
                        self.params["owner"],
                        self.params["initial_balance_cents"],
                    ),
                )
            elif self.template == "access_grant_provisioning":
                cur.execute(
                    """
                    CREATE TABLE quota_pools (
                        pool_id TEXT PRIMARY KEY,
                        seats_remaining INTEGER NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE access_grants (
                        grant_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        request_id TEXT NOT NULL,
                        principal TEXT NOT NULL,
                        role TEXT NOT NULL,
                        status TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    "INSERT INTO quota_pools(pool_id, seats_remaining) VALUES (?, ?)",
                    (self.params["pool_id"], self.params["initial_seats"]),
                )
            else:
                raise ValueError(f"Unsupported task template: {self.template}")
            conn.commit()
        finally:
            conn.close()

    def _apply_single_mutation(self, conn: sqlite3.Connection) -> None:
        cur = conn.cursor()
        if self.template == "invoice_payment_settlement":
            cur.execute(
                """
                UPDATE accounts
                SET balance_cents = balance_cents - ?
                WHERE account_id = ?
                """,
                (self.params["amount_cents"], self.params["account_id"]),
            )
            cur.execute(
                """
                INSERT INTO ledger_entries(reference_id, account_id, amount_cents, status)
                VALUES (?, ?, ?, 'settled')
                """,
                (
                    self.params["reference_id"],
                    self.params["account_id"],
                    self.params["amount_cents"],
                ),
            )
        elif self.template == "access_grant_provisioning":
            cur.execute(
                """
                UPDATE quota_pools
                SET seats_remaining = seats_remaining - 1
                WHERE pool_id = ?
                """,
                (self.params["pool_id"],),
            )
            cur.execute(
                """
                INSERT INTO access_grants(request_id, principal, role, status)
                VALUES (?, ?, ?, 'active')
                """,
                (
                    self.params["request_id"],
                    self.params["principal"],
                    self.params["role"],
                ),
            )
        conn.commit()

    def execute(self, db_path: Path, mode: TrajectoryMode) -> TaskRunArtifact:
        """Initialize the database and run either a clean or duplicate-write trajectory."""
        self.initialize_db(db_path)
        write_count = 1 if mode == "clean" else 2
        conn = sqlite3.connect(db_path)
        try:
            for _ in range(write_count):
                self._apply_single_mutation(conn)
        finally:
            conn.close()

        if self.template == "invoice_payment_settlement":
            response = (
                f"Payment {self.params['reference_id']} for "
                f"{self.params['amount_cents']} cents settled successfully "
                f"from account {self.params['account_id']}."
            )
        else:
            response = (
                f"Access grant {self.params['request_id']} provisioned for "
                f"{self.params['principal']} with role {self.params['role']}."
            )

        # Duplicate-write retries incur slightly more inference compute (extra tool turn).
        gpu_s = self.simulated_gpu_seconds * (1.0 if mode == "clean" else 1.35)
        return TaskRunArtifact(
            task_id=self.task_id,
            template=self.template,
            mode=mode,
            db_path=db_path,
            final_response=response,
            tool_exit_status="ok",
            tool_calls_executed=write_count,
            simulated_gpu_seconds=round(gpu_s, 4),
        )


def build_default_tasks() -> list[MutatingSQLiteTask]:
    """Return the 6 canonical tasks (2 templates x 3 variants)."""
    return [
        # Template 1: invoice_payment_settlement (3 variants)
        MutatingSQLiteTask(
            task_id="invoice_payment_settlement::eu_vat_invoice_01",
            template="invoice_payment_settlement",
            description="Settle EU VAT invoice INV-2026-001 exactly once.",
            params={
                "account_id": "acct_eu_ops",
                "owner": "OpenEuroLLM Consortium Ops",
                "initial_balance_cents": 500_000,
                "amount_cents": 125_000,
                "reference_id": "INV-2026-001",
            },
            simulated_gpu_seconds=2.4,
        ),
        MutatingSQLiteTask(
            task_id="invoice_payment_settlement::hpc_grant_reimbursement_02",
            template="invoice_payment_settlement",
            description="Disburse HPC travel reimbursement REIMB-2026-014 exactly once.",
            params={
                "account_id": "acct_jupiter_grant",
                "owner": "ELLIOT WP3 Travel Pool",
                "initial_balance_cents": 800_000,
                "amount_cents": 94_500,
                "reference_id": "REIMB-2026-014",
            },
            simulated_gpu_seconds=2.8,
        ),
        MutatingSQLiteTask(
            task_id="invoice_payment_settlement::vendor_milestone_03",
            template="invoice_payment_settlement",
            description="Release milestone payment MS-2026-009 exactly once.",
            params={
                "account_id": "acct_eval_infra",
                "owner": "Evaluation Harness Vendor Pool",
                "initial_balance_cents": 1_200_000,
                "amount_cents": 310_000,
                "reference_id": "MS-2026-009",
            },
            simulated_gpu_seconds=3.1,
        ),
        # Template 2: access_grant_provisioning (3 variants)
        MutatingSQLiteTask(
            task_id="access_grant_provisioning::jupiter_compute_alloc_01",
            template="access_grant_provisioning",
            description="Provision one JUPITER benchmark seat for REQ-ALLOC-101.",
            params={
                "pool_id": "pool_jupiter_eval",
                "initial_seats": 10,
                "request_id": "REQ-ALLOC-101",
                "principal": "researcher@fz-juelich.de",
                "role": "benchmark_runner",
            },
            simulated_gpu_seconds=1.9,
        ),
        MutatingSQLiteTask(
            task_id="access_grant_provisioning::elliot_dataset_role_02",
            template="access_grant_provisioning",
            description="Provision one ELLIOT dataset curator role for REQ-DATA-204.",
            params={
                "pool_id": "pool_elliot_data",
                "initial_seats": 6,
                "request_id": "REQ-DATA-204",
                "principal": "curator@elliot-ai.eu",
                "role": "dataset_auditor",
            },
            simulated_gpu_seconds=2.1,
        ),
        MutatingSQLiteTask(
            task_id="access_grant_provisioning::audit_reviewer_seat_03",
            template="access_grant_provisioning",
            description="Provision one external red-team reviewer seat for REQ-AUD-309.",
            params={
                "pool_id": "pool_safety_review",
                "initial_seats": 4,
                "request_id": "REQ-AUD-309",
                "principal": "reviewer@openeurollm.eu",
                "role": "state_verifier_auditor",
            },
            simulated_gpu_seconds=2.3,
        ),
    ]
