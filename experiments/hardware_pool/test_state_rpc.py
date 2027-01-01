import base64, socket, tempfile, threading, unittest
from pathlib import Path
from pool_manager import HardwarePool
from pool_fabric import rpc_loop, send_rpc, recv_rpc

class MemoryStateStore:
    def __init__(self): self.data={}
    def put(self,key,data):
        import hashlib
        self.data[key]=data
        return {"key":key,"sha256":hashlib.sha256(data).hexdigest(),"bytes":len(data),"replicas":2,"protected":True}
    def get(self,key): return self.data[key]
    def list(self,prefix=""): return sorted(k for k in self.data if k.startswith(prefix))
    def verify(self,key): return {"key":key,"replicas_match":key in self.data}

class StateRPCIntegrationTests(unittest.TestCase):
    def test_authenticated_pool_stream_can_put_get_list_and_verify(self):
        with tempfile.TemporaryDirectory() as directory:
            manager=HardwarePool(Path(directory)/"pool.db",active_capacity=1,standby_capacity=0)
            store=MemoryStateStore()
            server,client=socket.socketpair()
            worker_id="identity-from-authenticated-mux"
            thread=threading.Thread(target=rpc_loop,args=(server,worker_id,manager,threading.Event(),threading.Lock(),store),daemon=True)
            thread.start()
            payload=b'{"cluster":"matrixflow","workers":4}'
            send_rpc(client,{"op":"state_put","key":"cluster/runtime.json","payload_b64":base64.b64encode(payload).decode("ascii")})
            saved=recv_rpc(client)
            self.assertTrue(saved["ok"])
            self.assertTrue(saved["data"]["protected"])
            send_rpc(client,{"op":"state_get","key":"cluster/runtime.json"})
            loaded=recv_rpc(client)
            self.assertTrue(loaded["ok"])
            self.assertEqual(base64.b64decode(loaded["data"]["payload_b64"]),payload)
            send_rpc(client,{"op":"state_list","prefix":"cluster/"})
            self.assertEqual(recv_rpc(client)["data"]["keys"],["cluster/runtime.json"])
            send_rpc(client,{"op":"state_verify","key":"cluster/runtime.json"})
            self.assertTrue(recv_rpc(client)["data"]["replicas_match"])
            client.close()
            thread.join(timeout=2)

    def test_state_rpc_rejects_invalid_base64(self):
        with tempfile.TemporaryDirectory() as directory:
            manager=HardwarePool(Path(directory)/"pool.db",active_capacity=1,standby_capacity=0)
            server,client=socket.socketpair()
            thread=threading.Thread(target=rpc_loop,args=(server,"worker",manager,threading.Event(),threading.Lock(),MemoryStateStore()),daemon=True)
            thread.start()
            send_rpc(client,{"op":"state_put","key":"x.json","payload_b64":"not base64!"})
            response=recv_rpc(client)
            self.assertFalse(response["ok"])
            self.assertEqual(response["error"],"Error")
            client.close()
            thread.join(timeout=2)

if __name__ == "__main__": unittest.main()
