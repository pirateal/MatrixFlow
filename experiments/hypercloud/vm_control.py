#!/usr/bin/env python3
"""Durable typed VM command queue sharing the HardwarePool SQLite database."""
from __future__ import annotations
import json, re, secrets, sqlite3, time
from pathlib import Path

VM_ID_RE=re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$")
IMAGE_ID_RE=re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
ARCHES={"x86_64","aarch64"}
ACCELS={"tcg","kvm"}
SCHEMA="""
CREATE TABLE IF NOT EXISTS vm_commands(
 command_id TEXT PRIMARY KEY, request_id TEXT NOT NULL UNIQUE,
 operation TEXT NOT NULL, target_worker TEXT, guest_architecture TEXT,
 payload_json TEXT NOT NULL, state TEXT NOT NULL,
 lease_token TEXT, lease_until REAL, attempts INTEGER NOT NULL DEFAULT 0,
 result_json TEXT, error TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS vm_commands_ready ON vm_commands(state,created_at);
CREATE INDEX IF NOT EXISTS vm_commands_worker ON vm_commands(target_worker,state);
CREATE TABLE IF NOT EXISTS vm_command_events(
 event_id INTEGER PRIMARY KEY AUTOINCREMENT, command_id TEXT NOT NULL,
 at REAL NOT NULL, worker_id TEXT NOT NULL, event TEXT NOT NULL, detail_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vm_instances(
 vm_id TEXT PRIMARY KEY, worker_id TEXT NOT NULL, image_id TEXT NOT NULL,
 guest_architecture TEXT NOT NULL, vcpus INTEGER NOT NULL, memory_mb INTEGER NOT NULL,
 acceleration TEXT NOT NULL, state TEXT NOT NULL, disk_bytes INTEGER NOT NULL DEFAULT 0,
 created_at REAL NOT NULL, updated_at REAL NOT NULL, last_command_id TEXT NOT NULL,
 worker_seen_at REAL
);
CREATE INDEX IF NOT EXISTS vm_instances_worker_state ON vm_instances(worker_id,state);
CREATE TABLE IF NOT EXISTS vm_worker_execution_leases(
 worker_id TEXT PRIMARY KEY, epoch INTEGER NOT NULL, lease_id TEXT NOT NULL,
 sequence INTEGER NOT NULL, state TEXT NOT NULL, expires_at REAL NOT NULL,
 updated_at REAL NOT NULL
);

"""
class VmCommandError(RuntimeError): pass
class VmCommandQueue:
    def __init__(self,database,lease_seconds=45,max_attempts=3):
        if lease_seconds<=0 or max_attempts<1: raise ValueError("invalid lease policy")
        self.database=str(database); self.lease_seconds=lease_seconds; self.max_attempts=max_attempts
        Path(self.database).parent.mkdir(parents=True,exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)
            columns={row["name"] for row in db.execute("PRAGMA table_info(vm_instances)")}
            if "worker_seen_at" not in columns:
                db.execute("ALTER TABLE vm_instances ADD COLUMN worker_seen_at REAL")
    def _connect(self):
        db=sqlite3.connect(self.database,timeout=15,isolation_level=None)
        db.row_factory=sqlite3.Row; db.execute("PRAGMA busy_timeout=15000"); return db
    @staticmethod
    def _json(v): return json.dumps(v,sort_keys=True,separators=(",",":"))
    def _event(self,db,cid,wid,event,detail,now):
        db.execute("INSERT INTO vm_command_events(command_id,at,worker_id,event,detail_json) VALUES(?,?,?,?,?)",
                   (cid,now,wid,event,self._json(detail)))
    def acquire_execution_lease(self,worker_id,ttl_seconds=30):
        """Allocate a new durable worker execution epoch after any prior lease expires.

        This cooperative lease is defense in depth only; expiry does not prove
        that a partitioned worker or its QEMU guests have stopped.
        """
        if not isinstance(worker_id,str) or not 1<=len(worker_id)<=128:
            raise VmCommandError("invalid worker_id")
        if type(ttl_seconds) is not int or not 3<=ttl_seconds<=90:
            raise VmCommandError("execution lease TTL must be 3..90 seconds")
        now=time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT epoch,lease_id,sequence,state,expires_at FROM vm_worker_execution_leases WHERE worker_id=?",
                           (worker_id,)).fetchone()
            if row and row["state"]=="active" and row["expires_at"]>now:
                db.rollback()
                raise VmCommandError("worker already has an unexpired execution lease")
            epoch=(row["epoch"]+1) if row else 1
            lease_id=secrets.token_urlsafe(24)
            expires=now+ttl_seconds
            db.execute("""INSERT INTO vm_worker_execution_leases(worker_id,epoch,lease_id,sequence,state,expires_at,updated_at)
                VALUES(?,?,?,1,'active',?,?) ON CONFLICT(worker_id) DO UPDATE SET
                epoch=excluded.epoch,lease_id=excluded.lease_id,sequence=1,state='active',
                expires_at=excluded.expires_at,updated_at=excluded.updated_at""",
                (worker_id,epoch,lease_id,expires,now))
            db.commit()
        return {"version":1,"worker_id":worker_id,"epoch":epoch,"lease_id":lease_id,
                "sequence":1,"ttl_seconds":ttl_seconds}

    def renew_execution_lease(self,worker_id,epoch,lease_id,ttl_seconds=30):
        if not isinstance(worker_id,str) or not 1<=len(worker_id)<=128:
            raise VmCommandError("invalid worker_id")
        if type(epoch) is not int or epoch<1 or not isinstance(lease_id,str):
            raise VmCommandError("invalid execution lease identity")
        if type(ttl_seconds) is not int or not 3<=ttl_seconds<=90:
            raise VmCommandError("execution lease TTL must be 3..90 seconds")
        now=time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT epoch,lease_id,sequence,state,expires_at FROM vm_worker_execution_leases WHERE worker_id=?",
                           (worker_id,)).fetchone()
            if (not row or row["epoch"]!=epoch or row["lease_id"]!=lease_id
                or row["state"]!="active" or row["expires_at"]<=now):
                db.rollback()
                raise VmCommandError("execution lease is expired, revoked, or stale")
            sequence=row["sequence"]+1
            expires=now+ttl_seconds
            db.execute("UPDATE vm_worker_execution_leases SET sequence=?,expires_at=?,updated_at=? WHERE worker_id=?",
                       (sequence,expires,now,worker_id))
            db.commit()
        return {"version":1,"worker_id":worker_id,"epoch":epoch,"lease_id":lease_id,
                "sequence":sequence,"ttl_seconds":ttl_seconds}

    def revoke_execution_lease(self,worker_id,epoch,lease_id):
        now=time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT epoch,lease_id,state FROM vm_worker_execution_leases WHERE worker_id=?",
                           (worker_id,)).fetchone()
            if not row or row["epoch"]!=epoch or row["lease_id"]!=lease_id or row["state"]!="active":
                db.rollback()
                raise VmCommandError("execution lease revoke identity mismatch")
            db.execute("UPDATE vm_worker_execution_leases SET state='revoked',expires_at=?,updated_at=? WHERE worker_id=?",
                       (now,now,worker_id))
            db.commit()
        return {"revoked":True,"worker_id":worker_id,"epoch":epoch,"lease_id":lease_id}

    def enqueue_create(self,request_id,image_id,architecture,vcpus=1,memory_mb=256,acceleration="tcg",timeout_seconds=300,target_worker=None):
        if not isinstance(request_id,str) or not 1<=len(request_id)<=96: raise VmCommandError("invalid request_id")
        if not isinstance(image_id,str) or not IMAGE_ID_RE.fullmatch(image_id): raise VmCommandError("invalid image_id")
        if architecture not in ARCHES: raise VmCommandError("unsupported guest architecture")
        if type(vcpus) is not int or not 1<=vcpus<=2: raise VmCommandError("vcpus must be 1..2")
        if type(memory_mb) is not int or not 128<=memory_mb<=1024: raise VmCommandError("memory_mb must be 128..1024")
        if acceleration not in ACCELS: raise VmCommandError("invalid acceleration")
        if type(timeout_seconds) is not int or not 1<=timeout_seconds<=300: raise VmCommandError("timeout_seconds must be 1..300")
        if target_worker is not None and (not isinstance(target_worker,str) or not 1<=len(target_worker)<=128): raise VmCommandError("invalid target_worker")
        payload={"image_id":image_id,"architecture":architecture,"vcpus":vcpus,"memory_mb":memory_mb,
                 "acceleration":acceleration,"timeout_seconds":timeout_seconds}
        return self._enqueue(request_id,"create",target_worker,architecture,payload)
    def enqueue_checkpoint(self,request_id,vm_id,target_worker,chunk_size=4*1024*1024):
        if not isinstance(vm_id,str) or not VM_ID_RE.fullmatch(vm_id):
            raise VmCommandError("invalid vm_id")
        if not isinstance(target_worker,str) or not 1<=len(target_worker)<=128:
            raise VmCommandError("target_worker required")
        if type(chunk_size) is not int or not 64*1024<=chunk_size<=16*1024*1024:
            raise VmCommandError("checkpoint chunk_size must be 64 KiB..16 MiB")
        return self._enqueue(request_id,"checkpoint",target_worker,None,
                             {"vm_id":vm_id,"chunk_size":chunk_size})
    def enqueue_stop(self,request_id,vm_id,target_worker):
        if not isinstance(vm_id,str) or not VM_ID_RE.fullmatch(vm_id): raise VmCommandError("invalid vm_id")
        if not isinstance(target_worker,str) or not target_worker: raise VmCommandError("target_worker required")
        return self._enqueue(request_id,"stop",target_worker,None,{"vm_id":vm_id})
    def enqueue_restore(self,request_id,source_vm_id,blob_id,image_id,architecture,target_worker,
                        vcpus=1,memory_mb=256,acceleration="tcg",timeout_seconds=300):
        """Queue a replica restore only from a controller-recorded stopped VM.

        This deliberately does not treat a missing heartbeat as proof of fencing.
        Lost-worker failover requires a separate, authoritative source fence.
        """
        if not isinstance(request_id,str) or not 1<=len(request_id)<=96: raise VmCommandError("invalid request_id")
        if not isinstance(source_vm_id,str) or not VM_ID_RE.fullmatch(source_vm_id): raise VmCommandError("invalid source_vm_id")
        if not isinstance(blob_id,str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}",blob_id): raise VmCommandError("invalid checkpoint blob_id")
        if not isinstance(image_id,str) or not IMAGE_ID_RE.fullmatch(image_id): raise VmCommandError("invalid image_id")
        if architecture not in ARCHES: raise VmCommandError("unsupported guest architecture")
        if not isinstance(target_worker,str) or not 1<=len(target_worker)<=128: raise VmCommandError("target_worker required")
        if type(vcpus) is not int or not 1<=vcpus<=2: raise VmCommandError("vcpus must be 1..2")
        if type(memory_mb) is not int or not 128<=memory_mb<=1024: raise VmCommandError("memory_mb must be 128..1024")
        if acceleration not in ACCELS: raise VmCommandError("invalid acceleration")
        if type(timeout_seconds) is not int or not 1<=timeout_seconds<=300: raise VmCommandError("timeout_seconds must be 1..300")
        with self._connect() as db:
            owner=db.execute("SELECT worker_id,state,guest_architecture FROM vm_instances WHERE vm_id=?",(source_vm_id,)).fetchone()
        if not owner or owner["state"]!="stopped": raise VmCommandError("restore source must be a controller-recorded stopped VM")
        if owner["guest_architecture"]!=architecture: raise VmCommandError("restore architecture differs from source VM")
        if owner["worker_id"]==target_worker: raise VmCommandError("restore target must differ from source worker")
        payload={"source_vm_id":source_vm_id,"blob_id":blob_id,"image_id":image_id,
                 "architecture":architecture,"vcpus":vcpus,"memory_mb":memory_mb,
                 "acceleration":acceleration,"timeout_seconds":timeout_seconds}
        return self._enqueue(request_id,"restore",target_worker,architecture,payload)
    def _enqueue(self,request_id,operation,target,arch,payload):
        now=time.time(); cid="vmcmd-"+secrets.token_hex(12)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old=db.execute("SELECT * FROM vm_commands WHERE request_id=?",(request_id,)).fetchone()
            if old: db.commit(); return self._decode(old)
            db.execute("""INSERT INTO vm_commands(command_id,request_id,operation,target_worker,guest_architecture,
              payload_json,state,created_at,updated_at) VALUES(?,?,?,?,?,?,'queued',?,?)""",
              (cid,request_id,operation,target,arch,self._json(payload),now,now))
            self._event(db,cid,"controller","queued",{"operation":operation,"target_worker":target},now)
            row=db.execute("SELECT * FROM vm_commands WHERE command_id=?",(cid,)).fetchone()
            db.commit(); return self._decode(row)
    def claim(self,worker_id,architecture):
        if not isinstance(worker_id,str) or architecture not in ARCHES: raise VmCommandError("invalid worker identity/capability")
        now=time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            # VM commands can launch/stop QEMU or mutate disks. A worker may have
            # completed the side effect just before losing its connection, so blindly
            # replaying an expired lease can create duplicate guests or race disk state.
            # Quarantine the command until worker inventory/reconciliation proves outcome.
            db.execute("""UPDATE vm_commands SET state='uncertain',lease_token=NULL,lease_until=NULL,
              error='lease expired; side-effect outcome unknown; reconciliation required',updated_at=?
              WHERE state='leased' AND lease_until<?""",(now,now))
            row=db.execute("""SELECT * FROM vm_commands WHERE state='queued'
              AND (target_worker IS NULL OR target_worker=?)
              AND (guest_architecture IS NULL OR guest_architecture=?)
              ORDER BY created_at,command_id LIMIT 1""",(worker_id,architecture)).fetchone()
            if not row: db.commit(); return None
            token=secrets.token_urlsafe(24)
            db.execute("""UPDATE vm_commands SET state='leased',target_worker=COALESCE(target_worker,?),
              lease_token=?,lease_until=?,attempts=attempts+1,updated_at=? WHERE command_id=?""",
              (worker_id,token,now+self.lease_seconds,now,row["command_id"]))
            self._event(db,row["command_id"],worker_id,"leased",{"attempt":row["attempts"]+1},now)
            claimed=db.execute("SELECT * FROM vm_commands WHERE command_id=?",(row["command_id"],)).fetchone()
            db.commit(); return self._decode(claimed)
    def finish(self,command_id,worker_id,lease_token,result):
        return self._finish(command_id,worker_id,lease_token,"completed",result,None)
    def fail(self,command_id,worker_id,lease_token,error):
        return self._finish(command_id,worker_id,lease_token,"failed",None,str(error)[:512])
    def _finish(self,cid,wid,token,state,result,error):
        now=time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT * FROM vm_commands WHERE command_id=?",(cid,)).fetchone()
            if not row or row["state"]!="leased" or row["target_worker"]!=wid or not secrets.compare_digest(row["lease_token"] or "",str(token)):
                db.rollback(); raise VmCommandError("invalid or expired VM command lease")
            if result is not None and not isinstance(result,dict):
                db.rollback(); raise VmCommandError("VM command result must be an object")
            db.execute("""UPDATE vm_commands SET state=?,result_json=?,error=?,lease_token=NULL,
              lease_until=NULL,updated_at=? WHERE command_id=?""",
              (state,self._json(result) if result is not None else None,error,now,cid))
            if state=="completed" and row["operation"]=="create":
                payload=json.loads(row["payload_json"])
                vm_id=result.get("vm_id")
                if not isinstance(vm_id,str) or not VM_ID_RE.fullmatch(vm_id) or result.get("state")!="running":
                    db.rollback(); raise VmCommandError("create result lacks a valid running VM identity")
                db.execute("""INSERT INTO vm_instances(vm_id,worker_id,image_id,guest_architecture,vcpus,
                  memory_mb,acceleration,state,disk_bytes,created_at,updated_at,last_command_id,worker_seen_at)
                  VALUES(?,?,?,?,?,?,?,'running',?,?,?,?,?)
                  ON CONFLICT(vm_id) DO UPDATE SET worker_id=excluded.worker_id,state='running',
                  updated_at=excluded.updated_at,last_command_id=excluded.last_command_id""",
                  (vm_id,wid,payload["image_id"],payload["architecture"],payload["vcpus"],
                   payload["memory_mb"],payload["acceleration"],int(result.get("disk_bytes",0)),
                   now,now,cid,now))
            elif state=="completed" and row["operation"]=="stop":
                vm_id=json.loads(row["payload_json"])["vm_id"]
                db.execute("UPDATE vm_instances SET state='stopped',updated_at=?,last_command_id=?,worker_seen_at=? WHERE vm_id=? AND worker_id=?",
                           (now,cid,now,vm_id,wid))
            elif state=="completed" and row["operation"]=="restore":
                payload=json.loads(row["payload_json"])
                required={"vm_id","source_vm_id","blob_id","worker_architecture","guest_architecture",
                          "disk_bytes","sha256","verified","guest_boot_verified","state","network"}
                if set(result)!=required or result.get("source_vm_id")!=payload["source_vm_id"] or result.get("blob_id")!=payload["blob_id"]:
                    db.rollback(); raise VmCommandError("restore result failed schema validation")
                vm_id=result.get("vm_id")
                expected_vm_id="vm-"+cid.removeprefix("vmcmd-")
                if (not isinstance(vm_id,str) or not VM_ID_RE.fullmatch(vm_id) or vm_id!=expected_vm_id
                    or result.get("state")!="running"
                    or result.get("verified") is not True or result.get("guest_boot_verified") is not True
                    or result.get("network")!="none"
                    or result.get("worker_architecture")!=payload["architecture"]
                    or result.get("guest_architecture")!=payload["architecture"]
                    or not isinstance(result.get("sha256"),str) or not re.fullmatch(r"[0-9a-f]{64}",result["sha256"])
                    or type(result.get("disk_bytes")) is not int or not 1024*1024<=result["disk_bytes"]<=2*1024*1024*1024):
                    db.rollback(); raise VmCommandError("restore result metadata or deterministic identity is invalid")
                checkpoints=db.execute(
                    "SELECT payload_json,result_json FROM vm_commands WHERE operation='checkpoint' AND state='completed'"
                ).fetchall()
                matching=[]
                for checkpoint in checkpoints:
                    try:
                        cp_payload=json.loads(checkpoint["payload_json"])
                        cp_result=json.loads(checkpoint["result_json"] or "{}")
                    except (TypeError,json.JSONDecodeError):
                        continue
                    if (cp_payload.get("vm_id")==payload["source_vm_id"]
                        and cp_result.get("blob_id")==payload["blob_id"]
                        and cp_result.get("verified") is True
                        and cp_result.get("guest_architecture")==payload["architecture"]):
                        matching.append(cp_result)
                if not matching or any(
                    cp.get("sha256")!=result["sha256"] or cp.get("size_bytes")!=result["disk_bytes"]
                    for cp in matching
                ):
                    db.rollback(); raise VmCommandError("restore digest or size does not match a controller-recorded checkpoint")
                source=db.execute("SELECT state,guest_architecture,worker_id FROM vm_instances WHERE vm_id=?",
                                  (payload["source_vm_id"],)).fetchone()
                if (not source or source["state"]!="stopped" or source["guest_architecture"]!=payload["architecture"]
                    or source["worker_id"]==wid):
                    db.rollback(); raise VmCommandError("restore source is not stopped on a different worker")
                db.execute("""INSERT INTO vm_instances(vm_id,worker_id,image_id,guest_architecture,vcpus,
                  memory_mb,acceleration,state,disk_bytes,created_at,updated_at,last_command_id,worker_seen_at)
                  VALUES(?,?,?,?,?,?,?,'running',?,?,?,?,?)""",
                  (vm_id,wid,payload["image_id"],payload["architecture"],payload["vcpus"],
                   payload["memory_mb"],payload["acceleration"],result["disk_bytes"],now,now,cid,now))
            elif state=="completed" and row["operation"]=="checkpoint":
                payload=json.loads(row["payload_json"])
                required={"vm_id","blob_id","sha256","size_bytes","guest_architecture","verified"}
                if set(result)!=required or result.get("vm_id")!=payload["vm_id"] or result.get("verified") is not True:
                    db.rollback(); raise VmCommandError("checkpoint result failed schema validation")
                if (not isinstance(result.get("blob_id"),str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}",result["blob_id"])
                    or not isinstance(result.get("sha256"),str) or not re.fullmatch(r"[0-9a-f]{64}",result["sha256"])
                    or type(result.get("size_bytes")) is not int or not 1024*1024<=result["size_bytes"]<=2*1024*1024*1024
                    or result.get("guest_architecture") not in ARCHES):
                    db.rollback(); raise VmCommandError("checkpoint result metadata is invalid")
                owner=db.execute("SELECT worker_id,state FROM vm_instances WHERE vm_id=?",(payload["vm_id"],)).fetchone()
                if not owner or owner["worker_id"]!=wid or owner["state"]!="stopped":
                    db.rollback(); raise VmCommandError("checkpoint VM is not a stopped VM owned by this worker")
            self._event(db,cid,wid,state,{"error":error} if error else {},now)
            final=db.execute("SELECT * FROM vm_commands WHERE command_id=?",(cid,)).fetchone()
            db.commit(); return self._decode(final)
    def uncertain_for_worker(self,worker_id,limit=8):
        if not isinstance(worker_id,str) or not worker_id or len(worker_id)>128:
            raise VmCommandError("invalid reconciliation worker identity")
        if type(limit) is not int or not 1<=limit<=32:
            raise VmCommandError("reconciliation limit must be 1..32")
        with self._connect() as db:
            rows=db.execute("SELECT * FROM vm_commands WHERE state='uncertain' AND target_worker=? AND updated_at<? ORDER BY updated_at,command_id LIMIT ?",
                            (worker_id,time.time()-30,limit)).fetchall()
        return [self._decode(row) for row in rows]

    def resolve_uncertain(self,command_id,worker_id,evidence):
        """Resolve a quarantined command using evidence returned by its pinned worker.

        This method is intended only behind the authenticated worker control RPC.
        Ambiguous evidence never changes command state. Completed create and restore
        evidence must use the deterministic VM ID. Restore additionally binds the
        worker's disk digest and size to a controller-recorded completed checkpoint.
        Only create may be requeued after a worker proves both its manager record and
        deterministic disk are absent; restore absence remains ambiguous.
        """
        if not isinstance(worker_id,str) or not worker_id or len(worker_id)>128:
            raise VmCommandError("invalid reconciliation worker identity")
        if not isinstance(evidence,dict) or evidence.get("outcome") not in {"completed","not_executed","ambiguous"}:
            raise VmCommandError("invalid reconciliation evidence")
        now=time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT * FROM vm_commands WHERE command_id=?",(command_id,)).fetchone()
            if not row or row["state"]!="uncertain" or row["target_worker"]!=worker_id:
                db.rollback(); raise VmCommandError("uncertain command is not owned by this worker")
            operation=row["operation"]; payload=json.loads(row["payload_json"])
            if evidence["outcome"]=="ambiguous":
                self._event(db,command_id,worker_id,"reconciliation_ambiguous",
                            {"reason":str(evidence.get("reason",""))[:256]},now)
                db.execute("UPDATE vm_commands SET updated_at=? WHERE command_id=?",(now,command_id))
                db.commit(); return self.get(command_id)
            if operation not in {"create","restore"}:
                db.rollback(); raise VmCommandError("this VM operation does not yet support controller resolution")
            expected_vm_id="vm-"+command_id.removeprefix("vmcmd-")
            if evidence["outcome"]=="not_executed":
                if operation!="create":
                    db.rollback(); raise VmCommandError("restore absence is not sufficient proof for safe replay")
                if set(evidence)!={"outcome","reason"} or not isinstance(evidence.get("reason"),str):
                    db.rollback(); raise VmCommandError("not-executed evidence schema is invalid")
                db.execute("UPDATE vm_commands SET state='queued',error=NULL,lease_token=NULL,lease_until=NULL,updated_at=? WHERE command_id=?",
                           (now,command_id))
                self._event(db,command_id,worker_id,"reconciliation_not_executed",
                            {"reason":evidence["reason"][:256]},now)
                db.commit(); return self.get(command_id)
            result=evidence.get("result")
            if not isinstance(result,dict) or result.get("vm_id")!=expected_vm_id or result.get("state")!="running":
                db.rollback(); raise VmCommandError("completed evidence does not match deterministic VM identity")
            if operation=="restore":
                required={"vm_id","source_vm_id","blob_id","worker_architecture","guest_architecture",
                          "disk_bytes","sha256","verified","guest_boot_verified","state","network"}
                if set(evidence)!={"outcome","result"} or set(result)!=required:
                    db.rollback(); raise VmCommandError("restore reconciliation evidence schema is invalid")
                if (result.get("source_vm_id")!=payload["source_vm_id"]
                    or result.get("blob_id")!=payload["blob_id"]
                    or result.get("worker_architecture")!=payload["architecture"]
                    or result.get("guest_architecture")!=payload["architecture"]
                    or result.get("verified") is not True or result.get("guest_boot_verified") is not True
                    or result.get("network")!="none"
                    or not isinstance(result.get("sha256"),str)
                    or not re.fullmatch(r"[0-9a-f]{64}",result["sha256"])
                    or type(result.get("disk_bytes")) is not int
                    or not 1024*1024<=result["disk_bytes"]<=2*1024*1024*1024):
                    db.rollback(); raise VmCommandError("restore reconciliation metadata is invalid")
                checkpoints=db.execute(
                    "SELECT payload_json,result_json FROM vm_commands WHERE operation='checkpoint' AND state='completed'"
                ).fetchall()
                matching=[]
                for checkpoint in checkpoints:
                    try:
                        cp_payload=json.loads(checkpoint["payload_json"])
                        cp_result=json.loads(checkpoint["result_json"] or "{}")
                    except (TypeError,json.JSONDecodeError):
                        continue
                    if (cp_payload.get("vm_id")==payload["source_vm_id"]
                        and cp_result.get("blob_id")==payload["blob_id"]
                        and cp_result.get("verified") is True
                        and cp_result.get("guest_architecture")==payload["architecture"]):
                        matching.append(cp_result)
                if not matching or any(
                    cp.get("sha256")!=result["sha256"] or cp.get("size_bytes")!=result["disk_bytes"]
                    for cp in matching
                ):
                    db.rollback(); raise VmCommandError("restore digest or size does not match a controller-recorded checkpoint")
                source=db.execute("SELECT state,guest_architecture FROM vm_instances WHERE vm_id=?",
                                  (payload["source_vm_id"],)).fetchone()
                if not source or source["state"]!="stopped" or source["guest_architecture"]!=payload["architecture"]:
                    db.rollback(); raise VmCommandError("restore source is no longer recorded stopped")
            token=secrets.token_urlsafe(24)
            db.execute("UPDATE vm_commands SET state='leased',lease_token=?,lease_until=?,updated_at=? WHERE command_id=?",
                       (token,now+self.lease_seconds,now,command_id))
            self._event(db,command_id,worker_id,"reconciliation_completed",
                        {"vm_id":expected_vm_id},now)
            db.commit()
        return self.finish(command_id,worker_id,token,result)

    def report_worker_state(self,worker_id,instances):
        """Reconcile controller-owned VM records with a worker's local QEMU inventory."""
        if not isinstance(worker_id,str) or not worker_id or len(worker_id)>128:
            raise VmCommandError("invalid worker identity")
        if not isinstance(instances,list) or len(instances)>256:
            raise VmCommandError("VM heartbeat must contain at most 256 instances")
        normalized={}
        for item in instances:
            if not isinstance(item,dict) or set(item)!={"vm_id","state","disk_bytes"}:
                raise VmCommandError("invalid VM heartbeat entry")
            vm_id=item["vm_id"]; state=item["state"]; disk_bytes=item["disk_bytes"]
            if not isinstance(vm_id,str) or not VM_ID_RE.fullmatch(vm_id):
                raise VmCommandError("invalid VM heartbeat identity")
            if state not in {"running","stopped"}:
                raise VmCommandError("invalid VM heartbeat state")
            if type(disk_bytes) is not int or not 0<=disk_bytes<=2*1024*1024*1024:
                raise VmCommandError("invalid VM heartbeat disk size")
            if vm_id in normalized:
                raise VmCommandError("duplicate VM heartbeat identity")
            normalized[vm_id]=(state,disk_bytes)
        now=time.time(); updated=0; missing=0
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            known={row["vm_id"] for row in db.execute("SELECT vm_id FROM vm_instances WHERE worker_id=?",(worker_id,))}
            for vm_id,(state,disk_bytes) in normalized.items():
                if vm_id not in known: continue
                db.execute("UPDATE vm_instances SET state=?,disk_bytes=?,updated_at=?,worker_seen_at=? WHERE vm_id=? AND worker_id=?",
                           (state,disk_bytes,now,now,vm_id,worker_id))
                updated+=1
            for vm_id in known-set(normalized):
                db.execute("UPDATE vm_instances SET state='lost',updated_at=?,worker_seen_at=? WHERE vm_id=? AND worker_id=?",
                           (now,now,vm_id,worker_id))
                missing+=1
            db.commit()
        return {"worker_id":worker_id,"updated":updated,"missing":missing}

    def list_commands(self,limit=100):
        if type(limit) is not int or not 1<=limit<=500: raise ValueError("limit must be 1..500")
        with self._connect() as db:
            rows=db.execute("SELECT * FROM vm_commands ORDER BY created_at DESC LIMIT ?",(limit,)).fetchall()
        return [self._decode(row) for row in rows]
    def list_instances(self,limit=200):
        if type(limit) is not int or not 1<=limit<=1000: raise ValueError("limit must be 1..1000")
        with self._connect() as db:
            rows=db.execute("SELECT * FROM vm_instances ORDER BY created_at DESC LIMIT ?",(limit,)).fetchall()
        return [dict(row) for row in rows]
    def get(self,command_id):
        with self._connect() as db: row=db.execute("SELECT * FROM vm_commands WHERE command_id=?",(command_id,)).fetchone()
        if not row: raise KeyError(command_id)
        return self._decode(row)
    @staticmethod
    def _decode(row):
        d=dict(row); d["payload"]=json.loads(d.pop("payload_json"))
        if d.get("result_json"): d["result"]=json.loads(d.pop("result_json"))
        else: d.pop("result_json",None)
        return d
