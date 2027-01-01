import tempfile, threading, unittest
from pathlib import Path
from pool_manager import HardwarePool
from pool_fabric import rpc_loop, send_rpc, recv_rpc
from vm_control import VmCommandQueue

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

    def test_vm_commands_are_claimed_and_completed_by_authenticated_mux_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            db=Path(directory)/"pool.db"
            manager=HardwarePool(db,active_capacity=1,standby_capacity=0)
            queue=VmCommandQueue(db)
            server,client=__import__("socket").socketpair()
            thread=threading.Thread(target=rpc_loop,args=(
                server,"authenticated-worker",manager,threading.Event(),threading.Lock(),queue),daemon=True)
            thread.start()
            inventory={"cpu":{"architecture":"x86_64","cache":[{"level":3,"size_bytes":1<<20}]}}
            send_rpc(client,{"op":"register","inventory":inventory,"capabilities":["fp4.vector_add"]})
            self.assertTrue(recv_rpc(client)["ok"])
            queued=queue.enqueue_create("remote-vm-001","ubuntu-minimal","x86_64")
            send_rpc(client,{"op":"vm_claim"})
            lease=recv_rpc(client)["data"]
            self.assertEqual(lease["command_id"],queued["command_id"])
            self.assertEqual(lease["target_worker"],"authenticated-worker")
            send_rpc(client,{"op":"vm_complete","command_id":lease["command_id"],
                "lease_token":lease["lease_token"],"result":{"vm_id":"vm-test","state":"running"}})
            completed=recv_rpc(client)["data"]
            self.assertEqual(completed["state"],"completed")
            self.assertEqual(completed["result"]["vm_id"],"vm-test")
            send_rpc(client,{"op":"vm_heartbeat","worker_id":"spoofed-worker",
                "instances":[{"vm_id":"vm-test","state":"stopped","disk_bytes":1048576}]})
            heartbeat=recv_rpc(client)
            self.assertTrue(heartbeat["ok"],heartbeat)
            self.assertEqual(heartbeat["data"]["worker_id"],"authenticated-worker")
            self.assertEqual(queue.list_instances()[0]["state"],"stopped")
            client.close(); thread.join(timeout=2)

if __name__=="__main__": unittest.main()
