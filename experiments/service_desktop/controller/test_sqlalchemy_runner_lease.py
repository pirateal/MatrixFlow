import tempfile

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database import Base
from models import ControllerLease
from runner_lease import ControllerLeaseManager, Lease, SQLAlchemyLeaseStore


def test_sql_store_persists_lease_between_manager_instances(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'lease.db'}")
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    primary = ControllerLeaseManager(SQLAlchemyLeaseStore(sessions), ttl_seconds=15)
    standby = ControllerLeaseManager(SQLAlchemyLeaseStore(sessions), ttl_seconds=15)

    lease = primary.acquire("controller-primary", 100)
    assert lease is not None
    assert standby.acquire("controller-standby", 101) is None
    assert primary.renew("controller-primary", lease.generation, 105).expires_at == 120
    engine.dispose()


def test_sql_store_takeover_increments_generation_and_fences_old_controller(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'takeover.db'}")
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    primary = ControllerLeaseManager(SQLAlchemyLeaseStore(sessions), ttl_seconds=10)
    standby = ControllerLeaseManager(SQLAlchemyLeaseStore(sessions), ttl_seconds=10)

    old = primary.acquire("primary", 100)
    new = standby.acquire("standby", 111)
    assert new.generation == old.generation + 1
    assert primary.renew("primary", old.generation, 112) is None
    assert not primary.is_current("primary", old.generation, 112)
    engine.dispose()


def test_sql_store_rejects_stale_compare_and_swap(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'cas.db'}")
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    first = SQLAlchemyLeaseStore(sessions)
    second = SQLAlchemyLeaseStore(sessions)
    stale = first.read()
    winner = ControllerLeaseManager(first, ttl_seconds=10).acquire("winner", 10)
    assert not second.compare_and_swap(stale, Lease("stale", 99, 999))
    assert second.read() == winner
    engine.dispose()


def test_sql_store_row_is_initialized_once(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'initial.db'}")
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    one = SQLAlchemyLeaseStore(sessions)
    two = SQLAlchemyLeaseStore(sessions)
    with sessions() as session:
        assert session.query(ControllerLease).count() == 1
    assert one.read() == two.read()
    engine.dispose()
