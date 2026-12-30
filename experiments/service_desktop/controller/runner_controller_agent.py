"""Live active/standby controller agent for ephemeral GitHub-hosted runners."""
import argparse, json, os, signal, socket, sys, time
from datetime import datetime, timezone
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from runner_lease import ControllerLeaseManager, SQLAlchemyLeaseStore

class ControllerAgent:
    def __init__(self, manager, owner, *, renew_seconds=15.0):
        if renew_seconds <= 0 or renew_seconds >= manager.ttl_seconds:
            raise ValueError("renew interval must be positive and shorter than lease TTL")
        self.manager, self.owner = manager, owner
        self.renew_seconds = float(renew_seconds)
        self.lease, self.role = None, "standby"

    def tick(self, now):
        if self.lease is None:
            self.lease = self.manager.acquire(self.owner, now)
            self.role = "active" if self.lease else "standby"
            return self.role
        renewed = self.manager.renew(self.owner, self.lease.generation, now)
        if renewed is None:
            self.lease, self.role = None, "fenced"
            return self.role
        self.lease, self.role = renewed, "active"
        return self.role

    def shutdown(self, now):
        if self.lease is None:
            return False
        released = self.manager.release(self.owner, self.lease.generation, now)
        self.lease, self.role = None, "stopped"
        return released

def emit(event, **fields):
    print(json.dumps({"event": event, "timestamp": datetime.now(timezone.utc).isoformat(), **fields}, sort_keys=True), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-seconds", type=int, default=1800)
    parser.add_argument("--ttl-seconds", type=float, default=45.0)
    parser.add_argument("--renew-seconds", type=float, default=15.0)
    parser.add_argument("--standby-poll-seconds", type=float, default=5.0)
    args = parser.parse_args()
    database_url = os.getenv("DATABASE_URL", "")
    if not database_url:
        parser.error("DATABASE_URL must point to the shared MatrixFlow PostgreSQL database")
    if args.duration_seconds < 1 or args.ttl_seconds < 5:
        parser.error("duration must be positive and lease TTL at least five seconds")
    if args.renew_seconds <= 0 or args.renew_seconds >= args.ttl_seconds:
        parser.error("renew interval must be positive and shorter than TTL")
    run_id = os.getenv("GITHUB_RUN_ID", "local")
    attempt = os.getenv("GITHUB_RUN_ATTEMPT", "1")
    slot = os.getenv("MATRIXFLOW_SLOT", os.getenv("GITHUB_JOB", "controller"))
    runner = os.getenv("RUNNER_NAME", socket.gethostname())
    owner = f"gha-{run_id}-{attempt}-{slot}-{runner}"[:128]
    engine = create_engine(database_url, pool_pre_ping=True)
    sessions = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    try:
        manager = ControllerLeaseManager(SQLAlchemyLeaseStore(sessions), ttl_seconds=args.ttl_seconds)
        agent = ControllerAgent(manager, owner, renew_seconds=args.renew_seconds)
        stopped = False
        def request_stop(signum, _frame):
            nonlocal stopped
            stopped = True
            emit("shutdown_signal", signal=signum, owner=owner)
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        emit("agent_started", owner=owner, slot=slot, duration_seconds=args.duration_seconds, ttl_seconds=args.ttl_seconds)
        end_at = time.monotonic() + args.duration_seconds
        while not stopped and time.monotonic() < end_at:
            role = agent.tick(time.time())
            lease = agent.lease
            emit("lease_tick", owner=owner, slot=slot, role=role, generation=lease.generation if lease else None, expires_at=lease.expires_at if lease else None)
            delay = args.renew_seconds if role == "active" else args.standby_poll_seconds
            time.sleep(min(delay, max(0.0, end_at - time.monotonic())))
        released = agent.shutdown(time.time())
        emit("agent_stopped", owner=owner, released_lease=released)
        return 0
    except Exception as exc:
        emit("agent_error", owner=owner, error=f"{type(exc).__name__}: {exc}")
        return 2
    finally:
        engine.dispose()

if __name__ == "__main__":
    sys.exit(main())
