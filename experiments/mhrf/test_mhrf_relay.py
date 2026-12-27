#!/usr/bin/env python3
import json, threading, unittest
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from mhrf_relay import RelayStore, make_handler

class RelayTests(unittest.TestCase):
    def setUp(self):
        self.store=RelayStore("secret",max_payload=32,max_total=64,ttl=2)
        self.server=ThreadingHTTPServer(("127.0.0.1",0),make_handler(self.store))
        threading.Thread(target=self.server.serve_forever,daemon=True).start()
        self.base="http://127.0.0.1:"+str(self.server.server_port)
    def tearDown(self):
        self.server.shutdown(); self.server.server_close()
    def req(self,path,body=b"",method="POST",auth="Bearer secret",headers=None):
        h={"Authorization":auth}; h.update(headers or {})
        try:
            with urlopen(Request(self.base+path,data=(body if method=="POST" else None),headers=h,method=method),timeout=3) as r:
                return r.status,r.read()
        except HTTPError as e: return e.code,e.read()
    def meta(self,leg="forward"):
        return {"transfer_id":"a"*32,"nonce":"b"*32,"sender":"sender","receiver":"receiver","leg":leg}
    def test_authentication_required(self):
        self.assertEqual(self.req("/publish",b"x",auth="Bearer wrong")[0],403)
    def test_bidirectional_publish_receive_ack(self):
        m=self.meta()
        code,_=self.req("/publish",b"payload",headers={"X-MHRF-Meta":json.dumps(m)})
        self.assertEqual(code,201)
        q="/receive?transfer_id="+"a"*32+"&receiver=receiver&nonce="+"b"*32+"&leg=forward"
        code,obj=self.req(q,method="GET")
        self.assertEqual(code,200)
        self.assertEqual(json.loads(obj)["payload_hex"],b"payload".hex())
        self.assertEqual(self.req(q,method="GET")[0],410)
        ack=json.dumps({"transfer_id":"a"*32,"receiver":"receiver","nonce":"b"*32,"leg":"forward"}).encode()
        self.assertEqual(self.req("/ack",ack)[0],200)
    def test_wrong_receiver_rejected(self):
        self.store.publish("a"*32,"sender","receiver","b"*32,"forward",b"x")
        self.assertEqual(self.store.receive("a"*32,"intruder","b"*32,"forward")[0],403)

    def test_ack_requires_intended_receiver(self):
        self.store.publish("a"*32,"sender","receiver","b"*32,"forward",b"x")
        self.assertEqual(self.store.receive("a"*32,"receiver","b"*32,"forward")[0],200)
        self.assertEqual(self.store.ack("a"*32,"sender","b"*32,"forward")[0],403)
        self.assertEqual(self.store.ack("a"*32,"receiver","b"*32,"forward")[0],200)
    def test_payload_and_capacity_limits(self):
        limited=RelayStore("secret",max_payload=40,max_total=64)
        self.assertEqual(limited.publish("a"*32,"s","r","b"*32,"forward",b"x"*41)[0],413)
        self.assertEqual(limited.publish("a"*32,"s","r","b"*32,"forward",b"x"*32)[0],201)
        self.assertEqual(limited.publish("c"*32,"s","r","d"*32,"forward",b"y"*33)[0],429)
    def test_expiry(self):
        self.store.ttl=0
        self.store.publish("a"*32,"s","r","b"*32,"forward",b"x")
        self.assertEqual(self.store.receive("a"*32,"r","b"*32,"forward")[0],404)
    def test_invalid_id(self):
        self.assertEqual(self.store.publish("../bad","s","r","b"*32,"forward",b"x")[0],400)

if __name__=="__main__": unittest.main(verbosity=2)
