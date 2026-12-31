import tempfile, threading, unittest
from pathlib import Path
from pool_manager import HardwarePool
from pool_fabric import rpc_loop, send_rpc, recv_rpc, heartbeat_pump, PoolBridgeController

class PoolFabricRpcTests(unittest.TestCase):
    def test_heartbeat_pump_runs_independently_and_updates_role(self):
        stop=threading.Event()
        lock=threading.Lock()
        state={"role":"standby"}
        errors=[]
        calls=[]
        def fake_rpc(sock,op):
            calls.append(op)
            return {"role":"active"}
        thread=threading.Thread(target=heartbeat_pump,
            args=(None,0.005,stop,state,lock,errors,fake_rpc),daemon=True)
        thread.start()
        __import__("time").sleep(0.03)
        stop.set()
        thread.join(timeout=1)
        self.assertFalse(thread.is_alive())
        self.assertGreaterEqual(len(calls),2)
        self.assertTrue(all(op=="heartbeat" for op in calls))
        self.assertEqual(state["role"],"active")
        self.assertEqual(errors,[])

    def test_heartbeat_failure_is_reported_to_worker_loop(self):
        stop=threading.Event()
        errors=[]
        def broken_rpc(sock,op):
            raise ConnectionError("test disconnect")
        thread=threading.Thread(target=heartbeat_pump,
            args=(None,0.001,stop,{},threading.Lock(),errors,broken_rpc),daemon=True)
        thread.start()
        thread.join(timeout=1)
        self.assertTrue(stop.is_set())
        self.assertIsInstance(errors[0],ConnectionError)

    def test_controller_accepts_separate_authenticated_heartbeat_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            manager=HardwarePool(Path(directory)/"pool.db",active_capacity=1,standby_capacity=0)
            manager.register("worker-a",{"cpu":{"architecture":"x86_64"}},["fp4.vector_add"])
            controller=object.__new__(PoolBridgeController)
            controller.workers={"worker-a"}
            controller.pool_manager=manager
            controller.registered_event=threading.Event()
            controller.registration_lock=threading.Lock()
            stream=controller.route_open("worker-a",{"kind":"pool-heartbeat"})
            try:
                send_rpc(stream,{"op":"heartbeat"})
                response=recv_rpc(stream)
                self.assertTrue(response["ok"])
                self.assertEqual(response["data"]["worker_id"],"worker-a")
                self.assertEqual(response["data"]["status"],"online")
            finally:
                stream.close()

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
