"""Explicit action policy for maximum autonomy within safe boundaries."""

from __future__ import annotations

from dataclasses import dataclass


AUTONOMOUS_ACTIONS = frozenset({
    "search_public_research",
    "inspect_public_model_metadata",
    "download_approved_public_artifact",
    "write_project_workspace",
    "run_unit_tests",
    "run_bounded_benchmark",
    "read_project_files",
    "write_research_ledger",
    "schedule_bounded_experiment",
})

APPROVAL_REQUIRED_ACTIONS = frozenset({
    "install_system_package",
    "change_host_configuration",
    "access_secret",
    "change_network_policy",
    "publish_artifact",
    "spend_money",
    "modify_protected_branch",
    "merge_code",
    "deploy_service",
    "delete_persistent_data",
    "run_unbounded_workload",
})


@dataclass(frozen=True)
class Decision:
    allowed: bool
    requires_approval: bool
    reason: str


def evaluate_action(action: str) -> Decision:
    if action in AUTONOMOUS_ACTIONS:
        return Decision(True, False, "Allowed within configured workspace and resource budgets.")
    if action in APPROVAL_REQUIRED_ACTIONS:
        return Decision(False, True, "Explicit human approval is required.")
    return Decision(False, True, "Unknown actions are denied by default pending review.")
