import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database import Base
from models import ControllerLease
from runner_lease import ControllerLeaseManager, Lease, SQLAlchemyLeaseStore
from runner_controller_agent import ControllerAgent


class SQLAlchemyRunnerLeaseTests(unittest.TestCase):
    def make_database(self, name):
        temporary = self.enterContext(__import__("tempfile").TemporaryDirectory())
        engine = create_engine(f"sqlite:///{temporary}/{name}.db")
        Base.metadata.create_all(engine)
        self.addCleanup(engine.dispose)
        return sessionmaker(bind=engine)

    def test_sql_store_persists_lease_between_manager_instances(self):
        sessions = self.make_database("lease")
        primary = ControllerLeaseManager(SQLAlchemyLeaseStore(sessions), ttl_seconds=15)
        standby = ControllerLeaseManager(SQLAlchemyLeaseStore(sessions), ttl_seconds=15)

        lease = primary.acquire("controller-primary", 100)
        self.assertIsNotNone(lease)
        self.assertIsNone(standby.acquire("controller-standby", 101))
        self.assertEqual(primary.renew("controller-primary", lease.generation, 105).expires_at, 120)

    def test_sql_store_takeover_increments_generation_and_fences_old_controller(self):
        sessions = self.make_database("takeover")
        primary = ControllerLeaseManager(SQLAlchemyLeaseStore(sessions), ttl_seconds=10)
        standby = ControllerLeaseManager(SQLAlchemyLeaseStore(sessions), ttl_seconds=10)

        old = primary.acquire("primary", 100)
        new = standby.acquire("standby", 111)
        self.assertEqual(new.generation, old.generation + 1)
        self.assertIsNone(primary.renew("primary", old.generation, 112))
        self.assertFalse(primary.is_current("primary", old.generation, 112))

    def test_sql_store_rejects_stale_compare_and_swap(self):
        sessions = self.make_database("cas")
        first = SQLAlchemyLeaseStore(sessions)
        second = SQLAlchemyLeaseStore(sessions)
        stale = first.read()
        winner = ControllerLeaseManager(first, ttl_seconds=10).acquire("winner", 10)
        self.assertFalse(second.compare_and_swap(stale, Lease("stale", 99, 999)))
        self.assertEqual(second.read(), winner)

    def test_sql_store_row_is_initialized_once(self):
        sessions = self.make_database("initial")
        one = SQLAlchemyLeaseStore(sessions)
        two = SQLAlchemyLeaseStore(sessions)
        with sessions() as session:
            self.assertEqual(session.query(ControllerLease).count(), 1)
        self.assertEqual(one.read(), two.read())

    def test_two_agents_elect_and_fence_using_shared_sql_store(self):
        sessions = self.make_database("agents")
        primary = ControllerAgent(
            ControllerLeaseManager(SQLAlchemyLeaseStore(sessions), ttl_seconds=30),
            "gha-primary", renew_seconds=10,
        )
        standby = ControllerAgent(
            ControllerLeaseManager(SQLAlchemyLeaseStore(sessions), ttl_seconds=30),
            "gha-standby", renew_seconds=10,
        )
        self.assertEqual(primary.tick(100), "active")
        self.assertEqual(standby.tick(101), "standby")
        self.assertEqual(primary.tick(110), "active")
        self.assertEqual(standby.tick(141), "active")
        self.assertEqual(standby.lease.generation, 2)
        self.assertEqual(primary.tick(142), "fenced")


if __name__ == "__main__":
    unittest.main()
