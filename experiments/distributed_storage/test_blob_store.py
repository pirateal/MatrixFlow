import hashlib,tempfile,unittest
from pathlib import Path
from blob_store import BlobStore,BlobStoreError,IncompleteBlobError,IntegrityError

class BlobStoreTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
  self.store=BlobStore(self.root/"primary",7)
  self.data=bytes((i*37)%256 for i in range(53)); self.digest=hashlib.sha256(self.data).hexdigest()
 def tearDown(self): self.tmp.cleanup()
 def begin(self,s=None):
  return (s or self.store).begin_blob("model-test-v1","model.gguf",len(self.data),7,self.digest,{"origin":"test"})
 def fill(self,s=None):
  s=s or self.store; self.begin(s)
  for i,start in enumerate(range(0,len(self.data),7)): s.put_chunk("model-test-v1",i,self.data[start:start+7])
  return s.finalize("model-test-v1")
 def test_resume_after_reopen(self):
  self.begin(); self.store.put_chunk("model-test-v1",0,self.data[:7]); self.store.put_chunk("model-test-v1",1,self.data[7:14])
  s=BlobStore(self.root/"primary",7)
  self.assertEqual(s.manifest("model-test-v1")["missing_chunks"],list(range(2,8)))
  for i,start in enumerate(range(14,len(self.data),7),2): s.put_chunk("model-test-v1",i,self.data[start:start+7])
  self.assertTrue(s.finalize("model-test-v1")["complete"])
 def test_missing_chunk_rejected(self):
  self.begin(); self.store.put_chunk("model-test-v1",0,self.data[:7])
  with self.assertRaises(IncompleteBlobError): self.store.finalize("model-test-v1")
 def test_bad_chunk_hash_rejected(self):
  self.begin()
  with self.assertRaises(IntegrityError): self.store.put_chunk("model-test-v1",0,self.data[:7],"0"*64)
 def test_bad_whole_hash_rejected(self):
  self.store.begin_blob("bad","bad.bin",7,7,"0"*64,{})
  self.store.put_chunk("bad",0,b"1234567")
  with self.assertRaises(IntegrityError): self.store.finalize("bad")
 def test_replication_and_restore(self):
  self.fill(); standby=BlobStore(self.root/"standby",7)
  self.assertTrue(self.store.replicate_to("model-test-v1",standby)["verified"])
  out=standby.assemble("model-test-v1",self.root/"restore"/"model.gguf")
  self.assertEqual(out.read_bytes(),self.data)
 def test_immutable_after_complete(self):
  self.fill()
  with self.assertRaises(BlobStoreError): self.store.put_chunk("model-test-v1",0,self.data[:7])
 def test_corruption_detected(self):
  self.fill(); item=self.store.manifest("model-test-v1")["chunks"][0]
  self.store._path(item["sha256"]).write_bytes(b"corrupt")
  with self.assertRaises(IntegrityError): self.store.verify_blob("model-test-v1")
 def test_read_chunk_uses_indexed_lookup_not_full_manifest(self):
  self.fill()
  expected=self.data[21:28]
  # Chunk serving must not materialize the entire blob's chunk-row list.
  self.store._rows=lambda bid: (_ for _ in ()).throw(AssertionError("full manifest lookup"))
  self.assertEqual(self.store.read_chunk("model-test-v1",3),expected)
if __name__=="__main__": unittest.main()
