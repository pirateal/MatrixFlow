#!/usr/bin/env python3
"""MatrixFlow content-addressed chunk store."""
from __future__ import annotations
import hashlib, json, os, re, sqlite3, tempfile, time, threading, shutil
from pathlib import Path

DEFAULT_CHUNK_SIZE=16*1024*1024
_SHA=re.compile(r"^[0-9a-f]{64}$")
_ID=re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
SCHEMA="""
PRAGMA journal_mode=WAL;
PRAGMA synchronous=FULL;
CREATE TABLE IF NOT EXISTS blobs(
 blob_id TEXT PRIMARY KEY,filename TEXT NOT NULL,total_size INTEGER NOT NULL,
 chunk_size INTEGER NOT NULL,total_chunks INTEGER NOT NULL,whole_sha256 TEXT,
 metadata_json TEXT NOT NULL,complete INTEGER NOT NULL DEFAULT 0,
 created_at REAL NOT NULL,verified_at REAL);
CREATE TABLE IF NOT EXISTS chunks(
 blob_id TEXT NOT NULL REFERENCES blobs(blob_id) ON DELETE CASCADE,
 chunk_index INTEGER NOT NULL,sha256 TEXT NOT NULL,size_bytes INTEGER NOT NULL,
 PRIMARY KEY(blob_id,chunk_index));
CREATE INDEX IF NOT EXISTS chunks_by_hash ON chunks(sha256);
"""
class BlobStoreError(RuntimeError): pass
class IncompleteBlobError(BlobStoreError): pass
class IntegrityError(BlobStoreError): pass
def sha256_bytes(data): return hashlib.sha256(data).hexdigest()

class BlobStore:
    """SQLite-indexed, content-addressed chunk storage with resume and replication."""
    def __init__(self,root,chunk_size=DEFAULT_CHUNK_SIZE):
        if chunk_size<1: raise ValueError("chunk_size must be positive")
        self.root=Path(root); self.chunk_size=int(chunk_size)
        self.chunk_root=self.root/"chunks"; self.db_path=self.root/"index.sqlite3"
        self._mutation_lock=threading.RLock()
        self.chunk_root.mkdir(parents=True,exist_ok=True)
        with self._db() as db: db.executescript(SCHEMA)
    def _db(self):
        db=sqlite3.connect(self.db_path,timeout=30,isolation_level=None)
        db.row_factory=sqlite3.Row; db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=30000"); return db
    def _check_id(self,bid):
        if not isinstance(bid,str) or not _ID.fullmatch(bid): raise ValueError("invalid blob_id")
    def _path(self,digest):
        if not _SHA.fullmatch(digest): raise ValueError("invalid SHA-256")
        return self.chunk_root/digest[:2]/digest
    def begin_blob(self,bid,filename,total_size,chunk_size=None,whole_sha256=None,metadata=None):
        self._check_id(bid)
        if not isinstance(filename,str) or not filename or len(filename)>1024: raise ValueError("invalid filename")
        if not isinstance(total_size,int) or total_size<=0: raise ValueError("total_size must be positive")
        size=int(chunk_size or self.chunk_size)
        if size<1: raise ValueError("chunk_size must be positive")
        if whole_sha256 is not None and not _SHA.fullmatch(whole_sha256): raise ValueError("invalid whole SHA-256")
        metadata={} if metadata is None else metadata
        if not isinstance(metadata,dict): raise ValueError("metadata must be an object")
        mj=json.dumps(metadata,sort_keys=True,separators=(",",":")); count=(total_size+size-1)//size
        with self._db() as db:
            row=db.execute("SELECT * FROM blobs WHERE blob_id=?",(bid,)).fetchone()
            if row:
                old=(row["filename"],row["total_size"],row["chunk_size"],row["whole_sha256"],row["metadata_json"])
                new=(filename,total_size,size,whole_sha256,mj)
                if old!=new: raise BlobStoreError("blob_id exists with different metadata")
            else:
                db.execute("""INSERT INTO blobs(blob_id,filename,total_size,chunk_size,total_chunks,
                whole_sha256,metadata_json,complete,created_at) VALUES(?,?,?,?,?,?,?,0,?)""",
                (bid,filename,total_size,size,count,whole_sha256,mj,time.time()))
        return self.manifest(bid)
    def _put_chunk_unlocked(self,bid,index,data,expected_sha256=None):
        if not isinstance(data,bytes): raise TypeError("chunk must be bytes")
        with self._db() as db: blob=db.execute("SELECT * FROM blobs WHERE blob_id=?",(bid,)).fetchone()
        if blob is None: raise KeyError(bid)
        if blob["complete"]: raise BlobStoreError("completed blobs are immutable")
        if not isinstance(index,int) or not 0<=index<blob["total_chunks"]: raise IndexError("invalid chunk index")
        expected=min(blob["chunk_size"],blob["total_size"]-index*blob["chunk_size"])
        if len(data)!=expected: raise ValueError(f"chunk must contain {expected} bytes")
        digest=sha256_bytes(data)
        if expected_sha256 is not None and digest!=expected_sha256: raise IntegrityError("chunk digest mismatch")
        dest=self._path(digest); dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if dest.stat().st_size!=len(data) or sha256_bytes(dest.read_bytes())!=digest:
                raise IntegrityError("existing content-addressed chunk is corrupt")
        else:
            fd,tmp=tempfile.mkstemp(prefix=".chunk-",dir=dest.parent)
            try:
                with os.fdopen(fd,"wb") as f: f.write(data); f.flush(); os.fsync(f.fileno())
                os.replace(tmp,dest)
            finally:
                if os.path.exists(tmp): os.unlink(tmp)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            state=db.execute("SELECT complete FROM blobs WHERE blob_id=?",(bid,)).fetchone()
            if state is None or state["complete"]:
                db.rollback(); raise BlobStoreError("blob finalized during chunk write")
            db.execute("""INSERT INTO chunks VALUES(?,?,?,?) ON CONFLICT(blob_id,chunk_index)
              DO UPDATE SET sha256=excluded.sha256,size_bytes=excluded.size_bytes""",
              (bid,index,digest,len(data))); db.commit()
        return {"blob_id":bid,"index":index,"sha256":digest,"size_bytes":len(data)}
    def put_chunk(self,bid,index,data,expected_sha256=None):
        # Serialize chunk publication against deletion/GC in this worker process.
        with self._mutation_lock:
            return self._put_chunk_unlocked(bid,index,data,expected_sha256)
    def delete_blob(self,bid):
        """Delete one blob's metadata and reclaim only chunks with zero remaining references.

        All mutations are serialized within the single storage-node process. The
        SQLite transaction removes the blob and its chunk references atomically;
        shared content-addressed chunks remain present for other blobs.
        """
        self._check_id(bid)
        with self._mutation_lock:
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                rows=db.execute("SELECT DISTINCT sha256,size_bytes FROM chunks WHERE blob_id=?",(bid,)).fetchall()
                blob=db.execute("SELECT complete FROM blobs WHERE blob_id=?",(bid,)).fetchone()
                if blob is None:
                    db.rollback()
                    raise KeyError(bid)
                db.execute("DELETE FROM blobs WHERE blob_id=?",(bid,))
                db.commit()
            reclaimed=0
            removed=[]
            for row in rows:
                digest=row["sha256"]
                with self._db() as db:
                    refs=db.execute("SELECT 1 FROM chunks WHERE sha256=? LIMIT 1",(digest,)).fetchone()
                if refs is not None:
                    continue
                path=self._path(digest)
                try:
                    size=path.stat().st_size
                    path.unlink()
                    reclaimed+=size
                    removed.append(digest)
                except FileNotFoundError:
                    pass
                try:
                    path.parent.rmdir()
                except OSError:
                    pass
            return {"blob_id":bid,"deleted":True,"was_complete":bool(blob["complete"]),
                    "chunks_reclaimed":len(removed),"bytes_reclaimed":reclaimed,
                    "shared_chunks_retained":len(rows)-len(removed)}
    def disk_usage(self):
        """Return measured filesystem capacity for the worker's storage root."""
        usage=shutil.disk_usage(self.root)
        return {"total_bytes":usage.total,"used_bytes":usage.used,
                "free_bytes":usage.free}
    def _rows(self,bid):
        with self._db() as db:
            blob=db.execute("SELECT * FROM blobs WHERE blob_id=?",(bid,)).fetchone()
            rows=db.execute("SELECT * FROM chunks WHERE blob_id=? ORDER BY chunk_index",(bid,)).fetchall()
        if blob is None: raise KeyError(bid)
        return blob,rows
    def read_chunk(self,bid,index):
        """Read one chunk using the indexed key, without loading its full manifest."""
        with self._db() as db:
            blob=db.execute(
                "SELECT total_size,chunk_size,total_chunks FROM blobs WHERE blob_id=?",
                (bid,),
            ).fetchone()
            if blob is None: raise KeyError(bid)
            if type(index) is not int or not 0<=index<blob["total_chunks"]:
                raise IndexError("invalid chunk index")
            row=db.execute(
                "SELECT sha256,size_bytes FROM chunks WHERE blob_id=? AND chunk_index=?",
                (bid,index),
            ).fetchone()
        if row is None: raise IncompleteBlobError(f"missing chunk {index}")
        path=self._path(row["sha256"])
        if not path.is_file(): raise IncompleteBlobError(f"chunk {index} absent")
        data=path.read_bytes()
        expected=min(blob["chunk_size"],blob["total_size"]-index*blob["chunk_size"])
        if len(data)!=expected or len(data)!=row["size_bytes"] or sha256_bytes(data)!=row["sha256"]:
            raise IntegrityError(f"chunk {index} corrupt")
        return data
    def manifest(self,bid):
        blob,rows=self._rows(bid)
        chunks=[{"index":r["chunk_index"],"sha256":r["sha256"],"size_bytes":r["size_bytes"]} for r in rows]
        have={c["index"] for c in chunks}
        return {"blob_id":bid,"filename":blob["filename"],"total_size":blob["total_size"],
          "chunk_size":blob["chunk_size"],"total_chunks":blob["total_chunks"],
          "whole_sha256":blob["whole_sha256"],"metadata":json.loads(blob["metadata_json"]),
          "complete":bool(blob["complete"]),"verified_at":blob["verified_at"],
          "present_chunks":len(have),"missing_chunks":[i for i in range(blob["total_chunks"]) if i not in have],
          "chunks":chunks}
    def _stream(self,bid,out,whole=None):
        blob,rows=self._rows(bid)
        if len(rows)!=blob["total_chunks"]: raise IncompleteBlobError("missing chunks")
        total=0
        for i,row in enumerate(rows):
            if row["chunk_index"]!=i: raise IncompleteBlobError(f"missing chunk {i}")
            path=self._path(row["sha256"])
            if not path.is_file(): raise IncompleteBlobError(f"chunk {i} absent")
            ch=hashlib.sha256(); size=0
            with path.open("rb") as f:
                while True:
                    part=f.read(1024*1024)
                    if not part: break
                    ch.update(part)
                    if whole is not None: whole.update(part)
                    out.write(part); size+=len(part)
            if size!=row["size_bytes"] or ch.hexdigest()!=row["sha256"]: raise IntegrityError(f"chunk {i} corrupt")
            total+=size
        if total!=blob["total_size"]: raise IntegrityError("assembled size mismatch")
        return total
    def _null(self):
        class Sink:
            def write(self,data): return len(data)
        return Sink()
    def finalize(self,bid):
        blob,_=self._rows(bid); whole=hashlib.sha256()
        self._stream(bid,self._null(),whole); digest=whole.hexdigest()
        if blob["whole_sha256"] and digest!=blob["whole_sha256"]: raise IntegrityError("whole-file digest mismatch")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE blobs SET whole_sha256=?,complete=1,verified_at=? WHERE blob_id=?",
                       (digest,time.time(),bid)); db.commit()
        return self.manifest(bid)
    def verify_blob(self,bid):
        blob,_=self._rows(bid)
        if not blob["complete"]: raise IncompleteBlobError("blob not finalized")
        whole=hashlib.sha256(); self._stream(bid,self._null(),whole)
        if whole.hexdigest()!=blob["whole_sha256"]: raise IntegrityError("whole-file verification failed")
        return {"blob_id":bid,"verified":True,"sha256":whole.hexdigest(),"size_bytes":blob["total_size"]}
    def assemble(self,bid,destination):
        self.verify_blob(bid); dest=Path(destination); dest.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(prefix=".assemble-",dir=dest.parent)
        try:
            with os.fdopen(fd,"wb") as out: self._stream(bid,out); out.flush(); os.fsync(out.fileno())
            os.replace(tmp,dest)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
        return dest
    def replicate_to(self,bid,target):
        m=self.manifest(bid)
        if not m["complete"]: raise IncompleteBlobError("only completed blobs replicate")
        self.verify_blob(bid)
        target.begin_blob(bid,m["filename"],m["total_size"],m["chunk_size"],m["whole_sha256"],m["metadata"])
        for chunk in m["chunks"]:
            target.put_chunk(bid,chunk["index"],self._path(chunk["sha256"]).read_bytes(),chunk["sha256"])
        target.finalize(bid); return target.verify_blob(bid)
