import threading

from runner_lease import ControllerLeaseManager, InMemoryLeaseStore


def build(ttl=30):
    store = InMemoryLeaseStore()
    return store, ControllerLeaseManager(store, ttl_seconds=ttl)


def test_exclusive_live_lease():
    store, primary = build()
    standby = ControllerLeaseManager(store)
    lease = primary.acquire("primary", 100)
    assert lease is not None
    assert standby.acquire("standby", 101) is None


def test_takeover_increments_generation_and_fences_old_owner():
    store, primary = build(ttl=10)
    standby = ControllerLeaseManager(store, ttl_seconds=10)
    old = primary.acquire("primary", 100)
    new = standby.acquire("standby", 111)
    assert new.generation == old.generation + 1
    assert primary.renew("primary", old.generation, 112) is None
    assert not primary.is_current("primary", old.generation, 112)


def test_renewal_preserves_generation_and_extends_expiry():
    _, manager = build(ttl=20)
    lease = manager.acquire("primary", 100)
    renewed = manager.renew("primary", lease.generation, 115)
    assert renewed.expires_at == 135
    assert renewed.generation == lease.generation


def test_expired_lease_cannot_be_renewed():
    _, manager = build(ttl=10)
    lease = manager.acquire("primary", 100)
    assert manager.renew("primary", lease.generation, 110) is None


def test_release_allows_new_generation():
    store, primary = build()
    standby = ControllerLeaseManager(store)
    old = primary.acquire("primary", 10)
    assert primary.release("primary", old.generation, 11)
    new = standby.acquire("standby", 12)
    assert new.generation == old.generation + 1


def test_stale_owner_cannot_release_new_lease():
    store, primary = build(ttl=5)
    standby = ControllerLeaseManager(store, ttl_seconds=5)
    old = primary.acquire("primary", 10)
    new = standby.acquire("standby", 16)
    assert not primary.release("primary", old.generation, 17)
    assert standby.is_current("standby", new.generation, 17)


def test_concurrent_acquisition_has_one_winner():
    store = InMemoryLeaseStore()
    managers = [ControllerLeaseManager(store) for _ in range(12)]
    barrier = threading.Barrier(len(managers))
    results = []

    def contender(index):
        barrier.wait()
        results.append(managers[index].acquire(f"runner-{index}", 50))

    threads = [threading.Thread(target=contender, args=(i,)) for i in range(len(managers))]
    for thread in threads:
        thread.start()
    for thread in threads:
            thread.join()
    assert sum(result is not None for result in results) == 1
