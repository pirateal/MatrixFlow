"""Offline audit of controller/worker session lifecycle event ordering."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping


@dataclass
class LifecycleAudit:
    expected_workers: frozenset[str]
    authenticated: set[str] = field(default_factory=set)
    welcomed: set[str] = field(default_factory=set)
    overlay_links: set[str] = field(default_factory=set)
    ready_seen: bool = False
    errors: list[str] = field(default_factory=list)
    post_ready_sessions: list[str] = field(default_factory=list)

    def feed(self, event: Mapping[str, object]) -> None:
        if not isinstance(event, Mapping):
            raise TypeError("event must be a mapping")
        kind = event.get("event")
        worker = event.get("worker")
        if kind in {"worker_authenticated", "worker_welcome_sent", "overlay_link_up", "worker_session_error"}:
            if not isinstance(worker, str) or worker not in self.expected_workers:
                self.errors.append("unknown_or_missing_worker")
                return
        if kind == "worker_authenticated":
            if self.ready_seen:
                self.post_ready_sessions.append(worker)
            elif worker in self.authenticated:
                self.errors.append("duplicate_authentication_before_ready")
            else:
                self.authenticated.add(worker)
        elif kind == "controller_ready":
            if self.ready_seen:
                self.errors.append("duplicate_ready_transition")
            self.ready_seen = True
            if self.authenticated != set(self.expected_workers):
                self.errors.append("ready_before_all_workers_authenticated")
        elif kind == "worker_welcome_sent":
            if not self.ready_seen:
                self.errors.append("welcome_before_ready")
            self.welcomed.add(worker)
        elif kind == "overlay_link_up":
            if worker not in self.welcomed:
                self.errors.append("overlay_link_before_welcome")
            self.overlay_links.add(worker)
        elif kind == "worker_session_error":
            if self.ready_seen:
                self.post_ready_sessions.append(worker)
        elif kind in {"heartbeat", "controller_started", "rendezvous_published"}:
            return
        else:
            self.errors.append("unknown_event")

    def report(self) -> dict[str, object]:
        missing_auth = sorted(self.expected_workers - self.authenticated)
        missing_welcome = sorted(self.expected_workers - self.welcomed)
        missing_links = sorted(self.expected_workers - self.overlay_links)
        qualified = (
            self.ready_seen and not self.errors and
            not missing_auth and not missing_welcome and not missing_links and
            not self.post_ready_sessions
        )
        return {
            "schema": "mfnf-session-lifecycle-audit-v1",
            "qualified": qualified,
            "expected_workers": len(self.expected_workers),
            "authenticated_workers": len(self.authenticated),
            "welcomed_workers": len(self.welcomed),
            "overlay_links": len(self.overlay_links),
            "missing_authentication": missing_auth,
            "missing_welcome": missing_welcome,
            "missing_overlay_links": missing_links,
            "ordering_errors": sorted(set(self.errors)),
            "post_ready_session_events": sorted(set(self.post_ready_sessions)),
        }


def audit_events(events: Iterable[Mapping[str, object]], workers: Iterable[str]) -> dict[str, object]:
    expected = frozenset(workers)
    if not expected or any(not isinstance(w, str) or not w for w in expected):
        raise ValueError("workers must contain non-empty identities")
    audit = LifecycleAudit(expected)
    for event in events:
        audit.feed(event)
    return audit.report()
