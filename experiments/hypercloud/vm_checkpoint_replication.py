#!/usr/bin/env python3
"""Replicate verified HyperCloud VM checkpoints across existing storage nodes."""
from __future__ import annotations
import json, re, sqlite3, time
from pathlib import Path

_HYPERCLOUD_PATH=str(Path(__file__).resolve().parent)
_STORAGE_PATH=str(Path(__file__).resolve().parents[1]/"distributed_storage")
import sys
for _path in (_HYPERCLOUD_PATH,_STORAGE_PATH):
    if _path not in sys.path: sys.path.insert(0,_path)
from vm_disk_checkpoint import CHECKPOINT_KIND
from storage_service import replicate_blob

SHA_RE=re.compile(r"^[0-9a-f]{64}$")

class VmCheckpointReplicationError(RuntimeError):
    pass

class VmCheckpointReplicator:
    """Idempotent replication receipts backed by the controller SQLite database.

    StorageClient instances must use the existing authenticated Mux storage streams.
    The source plus all requested replicas are verified before a receipt is committed.
    """
    def __init__(self,database,nodes,*,required_replicas=2):
        if not isinstance(nodes,dict) or len(nodes)<2:
            raise ValueError("at least two named storage clients are required")
        if type(required_replicas) is not int or not 1<=required_replicas<len(nodes):
            raise ValueError("required_replicas must fit the available storage nodes")
        self.database=str(database); self.nodes=dict(nodes); self.required_replicas=required_replicas
        Path(self.database).parent.mkdir(parents=True,exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS vm_checkpoint_replications(
              command_id TEXT PRIMARY KEY, blob_id TEXT NOT NULL, source_worker TEXT NOT NULL,
              replica_workers_json TEXT NOT NULL, sha256 TEXT NOT NULL, size_bytes INTEGER NOT NULL,
              guest_architecture TEXT NOT NULL, state TEXT NOT NULL, error TEXT, updated_at REAL NOT NULL)""")
    def _connect(self):
        db=sqlite3.connect(self.database,timeout=15,isolation_level=None)
        db.row_factory=sqlite3.Row; db.execute("PRAGMA busy_timeout=15000"); return db
    def get(self,command_id):
        with self._connect() as db: row=db.execute("SELECT * FROM vm_checkpoint_replications WHERE command_id=?",(command_id,)).fetchone()
        if row is None: return None
        result=dict(row); result["replica_workers"]=json.loads(result.pop("replica_workers_json")); return result
    def replicate(self,command_id,source_worker,blob_id,sha256,size_bytes,guest_architecture,replica_workers):
        if not isinstance(command_id,str) or not 1<=len(command_id)<=128: raise ValueError("invalid command_id")
        if source_worker not in self.nodes: raise VmCheckpointReplicationError("source storage node is unavailable")
        if not isinstance(blob_id,str) or not 1<=len(blob_id)<=128: raise ValueError("invalid blob_id")
        if not isinstance(sha256,str) or not SHA_RE.fullmatch(sha256): raise ValueError("invalid checkpoint SHA-256")
        if type(size_bytes) is not int or not 1024*1024<=size_bytes<=2*1024*1024*1024: raise ValueError("invalid checkpoint size")
        if guest_architecture not in {"x86_64","aarch64"}: raise ValueError("invalid guest architecture")
        if not isinstance(replica_workers,list) or len(replica_workers)!=self.required_replicas:
            raise ValueError("replica worker count does not match the replication policy")
        if any(not isinstance(x,str) or not x for x in replica_workers):
            raise ValueError("replica worker IDs must be non-empty strings")
        if source_worker in replica_workers or len(set(replica_workers))!=len(replica_workers) or any(x not in self.nodes for x in replica_workers):
            raise ValueError("replica workers must be distinct known nodes, excluding the source")
        previous=self.get(command_id)
        expected=(blob_id,source_worker,replica_workers,sha256,size_bytes,guest_architecture)
        if previous:
            actual=(previous["blob_id"],previous["source_worker"],previous["replica_workers"],previous["sha256"],previous["size_bytes"],previous["guest_architecture"])
            if actual!=expected: raise VmCheckpointReplicationError("command already has different checkpoint replication metadata")
            if previous["state"]=="complete": return previous
        now=time.time()
        with self._connect() as db:
            db.execute("""INSERT INTO vm_checkpoint_replications VALUES(?,?,?,?,?,?,?,'replicating',NULL,?)
              ON CONFLICT(command_id) DO UPDATE SET state='replicating',error=NULL,updated_at=excluded.updated_at""",
              (command_id,blob_id,source_worker,json.dumps(replica_workers,separators=(",",":")),sha256,size_bytes,guest_architecture,now))
        try:
            source=self.nodes[source_worker]
            manifest=source.manifest(blob_id)
            metadata=manifest.get("metadata") or {}
            if not manifest.get("complete") or metadata.get("kind")!=CHECKPOINT_KIND:
                raise VmCheckpointReplicationError("source blob is not a completed HyperCloud VM checkpoint")
            if (manifest.get("total_size")!=size_bytes or metadata.get("size_bytes")!=size_bytes
                or metadata.get("disk_sha256")!=sha256 or metadata.get("guest_architecture")!=guest_architecture):
                raise VmCheckpointReplicationError("checkpoint manifest metadata does not match command result")
            verified=source.verify(blob_id)
            if not verified.get("verified") or verified.get("sha256")!=sha256 or verified.get("size_bytes")!=size_bytes:
                raise VmCheckpointReplicationError("source checkpoint failed end-to-end verification")
            acknowledgements=[]
            for worker_id in replica_workers:
                ack=replicate_blob(source,self.nodes[worker_id],blob_id)
                if not ack.get("verified") or ack.get("sha256")!=sha256 or ack.get("size_bytes")!=size_bytes:
                    raise VmCheckpointReplicationError("replica acknowledgement failed verification")
                acknowledgements.append(ack)
            result={"command_id":command_id,"blob_id":blob_id,"source_worker":source_worker,
                    "replica_workers":replica_workers,"sha256":sha256,"size_bytes":size_bytes,
                    "guest_architecture":guest_architecture,"state":"complete",
                    "replica_acknowledgements":acknowledgements}
            with self._connect() as db:
                db.execute("UPDATE vm_checkpoint_replications SET state='complete',error=NULL,updated_at=? WHERE command_id=?",(time.time(),command_id))
            return result
        except Exception as exc:
            with self._connect() as db:
                db.execute("UPDATE vm_checkpoint_replications SET state='failed',error=?,updated_at=? WHERE command_id=?",(str(exc)[:512],time.time(),command_id))
            if isinstance(exc,VmCheckpointReplicationError): raise
            raise VmCheckpointReplicationError("checkpoint replication failed") from exc

if __name__=="__main__":
    raise SystemExit("Use VmCheckpointReplicator from the authenticated HyperCloud controller.")
