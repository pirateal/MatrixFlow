import tempfile, threading, unittest
from pathlib import Path
from pool_manager import HardwarePool
from pool_fabric import rpc_loop, send_rpc, recv_rpc

class PoolFabricRpcTests(unittest.TestCase):
    def test_authenticated_source_identity_registers_and_claims(self):
        with tempfile.TemporaryDirectory() as directory:
            manager=HardwarePool(Path(directory)/"pool.db",active_capacity=1,standby_capacity=0)
            server,client=__import__("socket").socketpair()
            registered=threading.Event()
            thread=threading.Thread(target=rpc_loop,args=(server,"identity-from-mux",manager,registered,threading.Lock()),daemon=True)
            thread.start()
            inventory={"cpu":{"architecture":"x86_64","cache":[{"level":3,"size_bytes":1<<20}]}}
            send_rpc(client,{"op":"register","inventory":inventory,"capabilities":["fp4.vector_add"]})
            response=recv_rpc(client)
            self.assertTrue(response["ok"])
            self.assertEqual(response["data"]["worker_id"],"identity-from-mux")
            manager.submit("rpc-task","fp4.vector_add",{"a":[1],"b":[2]})
            send_rpc(client,{"op":"claim"})
            lease=recv_rpc(client)["data"]
            self.assertEqual(lease["task_id"],"rpc-task")
            send_rpc(client,{"op":"complete","task_id":"rpc-task","lease_token":lease["lease_token"],
                             "result":{"status":"success"}})
            completed=recv_rpc(client)
            self.assertTrue(completed["ok"])
            self.assertEqual(completed["data"]["status"],"completed")
            client.close()
            thread.join(timeout=2)

if __name__=="__main__": unittest.main()
