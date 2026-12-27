#!/usr/bin/env python3
import hashlib, json, threading, time, unittest
from http.server import ThreadingHTTPServer
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from mhrf_relay_v2 import Store, handler

class RelayV2Tests(unittest.TestCase):
    def setUp(self):
        self.store=Store("secret",max_payload=32,max_total=64,ttl=2)
        self.server=ThreadingHTTPServer(("127.0.0.1",0),handler(self.store))
        threading.Thread(target=self.server.serve_forever,daemon=True).start()
        self.base="http://127.0.0.1:"+str(self.server.server_port)
    def tearDown(self):
        self.server.shutdown(); self.server.server_close()
    def call(self,path,data=None,auth="Bearer secret",headers=None):
        h={"Authorization":auth}; h.update(headers or {})
        try:
            with urlopen(Request(self.base+path,data=data,headers=h),timeout=3) as r: return r.status,dict(r.headers.items()),r.read()
        except HTTPError as e: return e.code,dict(e.headers.items()),e.read()
    def test_binary_roundtrip_and_hash(self):
        data=b"bin\x00payload"*2
        meta={"id":"a"*32,"nonce":"b"*32,"sender":"sender","receiver":"receiver","leg":"forward"}
        code,_,_=self.call("/v2/publish",data,headers={"X-MHRF-Meta":json.dumps(meta)})
        self.assertEqual(code,201)
        q="/v2/receive?"+urlencode({"id":"a"*32,"leg":"forward","receiver":"receiver","nonce":"b"*32,"wait_ms":100})
        code,h,got=self.call(q)
        self.assertEqual(code,200); self.assertEqual(got,data)
        self.assertEqual(hashlib.sha256(got).hexdigest(),h["X-MHRF-SHA256"])
        ack=json.dumps({"id":"a"*32,"leg":"forward","receiver":"receiver","nonce":"b"*32}).encode()
        self.assertEqual(self.call("/v2/ack",ack)[0],200)
    def test_long_poll_wakes_on_publish(self):
        q="/v2/receive?"+urlencode({"id":"c"*32,"leg":"forward","receiver":"r","nonce":"d"*32,"wait_ms":1500})
        result=[]; t=threading.Thread(target=lambda:result.append(self.call(q)))
        t.start(); time.sleep(.05); self.store.publish("c"*32,"forward","s","r","d"*32,b"x")
        t.join(2); self.assertFalse(t.is_alive()); self.assertEqual(result[0][0],200)
    def test_auth_and_receiver_checks(self):
        self.assertEqual(self.call("/v2/receive?x=1",auth="Bearer bad")[0],403)
        self.store.publish("a"*32,"forward","s","r","b"*32,b"x")
        self.assertEqual(self.store.receive("a"*32,"forward","intruder","b"*32,0)[0],403)
    def test_payload_and_capacity_limits(self):
        self.assertEqual(self.store.publish("a"*32,"forward","s","r","b"*32,b"x"*33)[0],413)
        self.assertEqual(self.store.publish("a"*32,"forward","s","r","b"*32,b"x"*32)[0],201)
        self.assertEqual(self.store.publish("c"*32,"forward","s","r","d"*32,b"y"*32)[0],201)
        self.assertEqual(self.store.publish("e"*32,"forward","s","r","f"*32,b"z")[0],429)
    def test_expiry_returns_empty_poll(self):
        self.store.ttl=0; self.store.publish("a"*32,"forward","s","r","b"*32,b"x")
        self.assertEqual(self.store.receive("a"*32,"forward","r","b"*32,0)[0],204)

if __name__=="__main__": unittest.main(verbosity=2)
