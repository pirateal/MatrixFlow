import unittest
from runtime import DistributedAddressSpace,DistributedExecutor,PAGE_SIZE,benchmark

class MemoryTests(unittest.TestCase):
 def test_eight_node_global_address_space(self):
  m=DistributedAddressSpace(8); base=m.allocate(16*PAGE_SIZE)
  for p in range(16): m.write(p%8,base+p*PAGE_SIZE,bytes([p])*PAGE_SIZE)
  for node in range(8):
   for p in range(16): self.assertEqual(m.read(node,base+p*PAGE_SIZE,32),bytes([p])*32)
  self.assertEqual(m.report()["allocated_pages"],16)
  self.assertGreater(sum(x["remote_reads"] for x in m.report()["per_node"].values()),0)
 def test_write_invalidates_cached_peer_page(self):
  m=DistributedAddressSpace(8); a=m.allocate(PAGE_SIZE)
  m.write(0,a,b"old"); self.assertEqual(m.read(1,a,3),b"old")
  m.write(2,a,b"new"); self.assertEqual(m.read(1,a,3),b"new")
  r=m.report()["per_node"]
  self.assertGreater(r["2"]["invalidations_sent"],0)
  self.assertGreater(r["1"]["invalidations_received"],0)
  self.assertGreater(r["2"]["ownership_transfers"],0)
 def test_cross_page_and_bounds(self):
  m=DistributedAddressSpace(8); a=m.allocate(PAGE_SIZE*2)
  m.write(7,a+PAGE_SIZE-3,b"matrixflow")
  self.assertEqual(m.read(0,a+PAGE_SIZE-3,10),b"matrixflow")
  with self.assertRaises(ValueError):m.read(8,a,1)
  with self.assertRaises(ValueError):m.read(0,a+PAGE_SIZE*2-1,2)
 def test_benchmark(self):
  r=benchmark(8,16); self.assertEqual(r["memory"]["allocated_pages"],16)
  self.assertGreater(r["memory"]["per_node"]["7"]["bytes_written"],0)

class ExecutorTests(unittest.TestCase):
 def test_dispatch_across_eight_nodes(self):
  e=DistributedExecutor(8,2)
  try:
   self.assertEqual(e.map_round_robin(lambda x:x*x,range(64)),[x*x for x in range(64)])
   self.assertEqual(e.report()["configured_threads"],16)
   self.assertEqual(e.report()["tasks_per_node"],[8]*8)
  finally:e.close()
if __name__=="__main__":unittest.main(verbosity=2)
