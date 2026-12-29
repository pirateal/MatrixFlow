import tempfile
import time
import unittest
from pathlib import Path

from worker_pool import WorkerPool


class WorkerPoolTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pool = WorkerPool(str(Path(self.tmp.name) / "pool.sqlite3"), heartbeat_timeout=30)

    def tearDown(self):
        self.tmp.cleanup()

    def register(self, name, arch, llc, score, **extra):
        actor = {"kind": "agent", "name": name}
        profile = {
            "name": name, "architecture": arch, "llc_bytes": llc,
            "memory_bytes": 64 * 1024**3, "physical_cores": 32,
            "benchmark_score": score, "max_jobs": 2,
            "capabilities": {"matrixflow_fp4": True, "avx2": True},
        }
        profile.update(extra)
        return self.pool.register(actor, profile)

    def test_selects_highest_measured_score_after_hardware_filters(self):
        self.register("AMD-CACHE", "x86_64", 512 * 1024**2, 100)
        self.register("INTEL-BASE", "x86_64", 128 * 1024**2, 200)
        selected = self.pool.select("amd64", min_llc_bytes=256 * 1024**2)
        self.assertEqual(selected["name"], "AMD-CACHE")

    def test_cache_capacity_is_primary_selection_key(self):
        self.register("LARGE-CACHE", "x86_64", 768 * 1024**2, 40)
        self.register("FAST-SMALL", "x86_64", 128 * 1024**2, 900)
        self.assertEqual(self.pool.select("x86_64")["name"], "LARGE-CACHE")

    def test_architecture_aliases(self):
        self.register("ARM-01", "aarch64", 64 * 1024**2, 50)
        self.assertEqual(self.pool.select("arm64")["name"], "ARM-01")

    def test_capacity_and_heartbeat(self):
        actor = {"kind": "agent", "name": "NODE"}
        self.register("NODE", "x86_64", 64 * 1024**2, 10)
        self.pool.heartbeat(actor, active_jobs=2)
        self.assertIsNone(self.pool.select())

    def test_required_capability(self):
        self.register("CPU-01", "x86_64", 64 * 1024**2, 10)
        self.assertIsNone(self.pool.select(required_capabilities=["cuda"]))
        self.assertIsNotNone(self.pool.select(required_capabilities=["matrixflow_fp4"]))

    def test_false_capability_does_not_qualify(self):
        self.register("NO-CUDA", "x86_64", 64 * 1024**2, 10,
                      capabilities={"matrixflow_fp4": True, "cuda": False})
        self.assertIsNone(self.pool.select(required_capabilities=["cuda"]))

    def test_identity_mismatch_rejected(self):
        with self.assertRaises(PermissionError):
            self.pool.register({"kind": "agent", "name": "AGENT-A"}, {
                "name": "AGENT-B", "architecture": "x86_64"
            })

    def test_stale_worker_not_selected(self):
        self.register("STALE", "x86_64", 64 * 1024**2, 10)
        with self.pool._connect() as db:
            db.execute("UPDATE workers SET last_heartbeat=?", (time.time() - 100,))
        self.assertIsNone(self.pool.select())
        self.assertEqual(self.pool.list()[0]["state"], "offline")

    def test_atomic_reservation_enforces_capacity_and_release(self):
        actor = {"kind": "agent", "name": "LEASE-NODE"}
        self.register("LEASE-NODE", "x86_64", 128 * 1024**2, 100, max_jobs=1)
        admin = {"kind": "human", "role": "admin", "name": "ADMIN"}
        lease = self.pool.reserve(admin, "LEASE-NODE", "job-1")
        self.assertEqual(self.pool.get("LEASE-NODE")["active_jobs"], 1)
        with self.assertRaises(RuntimeError):
            self.pool.reserve(admin, "LEASE-NODE", "job-2")
        with self.assertRaises(PermissionError):
            self.pool.release({"kind": "agent", "name": "OTHER"}, lease["lease_id"], lease["lease_token"])
        self.pool.renew(actor, lease["lease_id"], lease["lease_token"])
        self.pool.release(actor, lease["lease_id"], lease["lease_token"])
        self.assertEqual(self.pool.get("LEASE-NODE")["active_jobs"], 0)

    def test_atomic_dispatch_selects_cache_tier_and_reserves_slot(self):
        self.register("BIG-LLC", "x86_64", 768 * 1024**2, 25, max_jobs=1)
        self.register("HIGH-SCORE", "x86_64", 128 * 1024**2, 999, max_jobs=1)
        admin = {"kind": "human", "role": "admin", "name": "ADMIN"}
        lease = self.pool.reserve_best(admin, "mandelbrot-01", architecture="amd64")
        self.assertEqual(lease["worker_name"], "BIG-LLC")
        self.assertEqual(self.pool.get("BIG-LLC")["active_jobs"], 1)
        self.assertIsNone(self.pool.reserve_best(admin, "mandelbrot-02",
                                                 architecture="amd64", min_llc_bytes=800*1024**2))

    def test_expired_reservation_returns_capacity(self):
        self.register("EXPIRY-NODE", "x86_64", 128 * 1024**2, 100, max_jobs=1)
        admin = {"kind": "human", "role": "admin", "name": "ADMIN"}
        lease = self.pool.reserve(admin, "EXPIRY-NODE", "job-expire")
        with self.pool._connect() as db:
            db.execute("UPDATE worker_leases SET expires_at=? WHERE lease_id=?",
                       (time.time()-1, lease["lease_id"]))
        replacement = self.pool.reserve(admin, "EXPIRY-NODE", "job-retry")
        self.assertNotEqual(replacement["lease_id"], lease["lease_id"])
        self.assertEqual(self.pool.get("EXPIRY-NODE")["active_jobs"], 1)

    def test_heartbeat_cannot_erase_active_lease_reservation(self):
        worker = {"kind": "agent", "name": "HEARTBEAT-NODE"}
        admin = {"kind": "human", "role": "admin", "name": "ADMIN"}
        self.register("HEARTBEAT-NODE", "x86_64", 128 * 1024**2, 100, max_jobs=1)
        self.pool.reserve(admin, "HEARTBEAT-NODE", "protected-job")
        reported = self.pool.heartbeat(worker, active_jobs=0)
        self.assertEqual(reported["active_jobs"], 1)
        with self.assertRaises(RuntimeError):
            self.pool.reserve(admin, "HEARTBEAT-NODE", "must-not-overbook")

    def test_stale_worker_recovers_after_authenticated_heartbeat(self):
        actor = {"kind": "agent", "name": "RECOVER-NODE"}
        self.register("RECOVER-NODE", "x86_64", 128 * 1024**2, 100)
        with self.pool._connect() as db:
            db.execute("UPDATE workers SET last_heartbeat=?", (time.time() - 100,))
        self.assertIsNone(self.pool.select("x86_64"))
        recovered = self.pool.heartbeat(actor)
        self.assertEqual(recovered["state"], "standby")
        self.assertEqual(self.pool.select("x86_64")["name"], "RECOVER-NODE")

    def test_invalid_architecture_rejected(self):
        with self.assertRaises(ValueError):
            self.register("BAD", "mips", 64 * 1024**2, 10)


    def test_concurrent_dispatch_never_exceeds_worker_capacity(self):
        from concurrent.futures import ThreadPoolExecutor

        self.register("RACE-NODE", "x86_64", 256 * 1024**2, 100, max_jobs=2)
        admin = {"kind": "human", "role": "admin", "name": "ADMIN"}

        def dispatch(index):
            return self.pool.reserve_best(
                admin, f"parallel-job-{index}", architecture="x86_64"
            )

        with ThreadPoolExecutor(max_workers=12) as executor:
            results = list(executor.map(dispatch, range(12)))

        acquired = [lease for lease in results if lease is not None]
        self.assertEqual(len(acquired), 2)
        self.assertEqual(self.pool.get("RACE-NODE")["active_jobs"], 2)
        self.assertEqual(
            len({lease["lease_id"] for lease in acquired}), 2
        )


if __name__ == "__main__":
    unittest.main()
