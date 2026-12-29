#!/usr/bin/env python3
"""Deterministic tests for the MatrixFlow overlay generation fence."""
from overlay_generation import OverlayGenerationFence


def test_generation_formation_and_readiness():
    fence = OverlayGenerationFence(("worker-01", "worker-02"))
    first = fence.snapshot()
    assert first.generation == 1 and first.state == "FORMING"
    assert fence.admit("worker-01", first.generation, first.epoch)
    assert not fence.mark_ready(first.generation, first.epoch)
    assert fence.admit("worker-02", first.generation, first.epoch)
    assert fence.mark_ready(first.generation, first.epoch)
    assert fence.snapshot().state == "READY"


def test_rejects_stale_unknown_and_duplicate_sessions():
    fence = OverlayGenerationFence(("worker-01", "worker-02"))
    current = fence.snapshot()
    assert not fence.admit("worker-01", 0, current.epoch)
    assert not fence.admit("worker-01", current.generation, "00" * 16)
    assert not fence.admit("worker-99", current.generation, current.epoch)
    assert fence.admit("worker-01", current.generation, current.epoch)
    assert not fence.admit("worker-01", current.generation, current.epoch)


def test_failed_pre_ready_admission_can_be_released():
    fence = OverlayGenerationFence(("worker-01", "worker-02"))
    snap = fence.snapshot()
    assert fence.admit("worker-01", snap.generation, snap.epoch)
    assert fence.release("worker-01", snap.generation, snap.epoch)
    assert not fence.release("worker-01", snap.generation, snap.epoch)
    assert fence.admit("worker-01", snap.generation, snap.epoch)
    assert fence.admit("worker-02", snap.generation, snap.epoch)
    assert fence.mark_ready(snap.generation, snap.epoch)
    assert not fence.release("worker-01", snap.generation, snap.epoch)


def test_full_reformation_invalidates_old_epoch():
    values = iter(("01" * 16, "02" * 16))
    fence = OverlayGenerationFence(("worker-01",), epoch_factory=lambda: next(values))
    old = fence.snapshot()
    assert fence.admit("worker-01", old.generation, old.epoch)
    assert fence.mark_ready(old.generation, old.epoch)
    assert fence.degrade(old.generation, old.epoch, "worker transport lost")
    assert fence.begin_drain(old.generation, old.epoch)
    new = fence.reform()
    assert new.generation == old.generation + 1
    assert new.epoch != old.epoch
    assert new.state == "FORMING" and not new.admitted_workers
    assert not fence.admit("worker-01", old.generation, old.epoch)
    assert not fence.degrade(old.generation, old.epoch, "late old event")
    assert fence.admit("worker-01", new.generation, new.epoch)


def test_old_generation_cannot_degrade_new_generation():
    values = iter(("03" * 16, "04" * 16))
    fence = OverlayGenerationFence(("worker-01",), epoch_factory=lambda: next(values))
    old = fence.snapshot()
    fence.admit("worker-01", old.generation, old.epoch)
    fence.mark_ready(old.generation, old.epoch)
    fence.degrade(old.generation, old.epoch, "fault")
    fence.begin_drain(old.generation, old.epoch)
    new = fence.reform()
    fence.admit("worker-01", new.generation, new.epoch)
    fence.mark_ready(new.generation, new.epoch)
    assert not fence.degrade(old.generation, old.epoch, "delayed stale callback")
    assert fence.snapshot().state == "READY"


def test_invalid_transitions_fail_closed():
    fence = OverlayGenerationFence(("worker-01",))
    snap = fence.snapshot()
    assert not fence.degrade(snap.generation, snap.epoch, "not ready")
    try:
        fence.reform()
    except RuntimeError:
        pass
    else:
        raise AssertionError("reform must require DRAINING")


if __name__ == "__main__":
    for test in (
        test_generation_formation_and_readiness,
        test_rejects_stale_unknown_and_duplicate_sessions,
        test_failed_pre_ready_admission_can_be_released,
        test_full_reformation_invalidates_old_epoch,
        test_old_generation_cannot_degrade_new_generation,
        test_invalid_transitions_fail_closed,
    ):
        test()
        print(test.__name__ + ": PASS")
    print("OVERLAY_GENERATION_TESTS_PASS")
