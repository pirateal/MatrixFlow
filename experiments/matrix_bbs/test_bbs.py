import tempfile, unittest, threading, json
from pathlib import Path
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from bbs import BBS, Handler, initialise

class BBSTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.db=str(Path(self.tmp.name)/"bbs.sqlite3")
        # Capture one-time bootstrap credentials without writing them to a repository.
        import contextlib, io
        out=io.StringIO()
        with contextlib.redirect_stdout(out): initialise(self.db)
        self.tokens={}
        for line in out.getvalue().splitlines():
            if "_TOKEN=" in line:
                name,value=line.split("=",1); self.tokens[name.removesuffix("_TOKEN")]=value
        self.app=BBS(self.db)
    def tearDown(self): self.tmp.cleanup()
    def actor(self,name): return self.app.principal(self.tokens[name])
    def test_distinct_agents_authenticate(self):
        a=self.actor("AGENT-01"); b=self.actor("AGENT-02")
        self.assertNotEqual(a["id"],b["id"])
        self.assertEqual(a["kind"],"agent")
    def test_post_reply_and_persistence(self):
        a=self.actor("AGENT-01"); b=self.actor("AGENT-02")
        post=self.app.post(a,"lobby","Proposal")
        reply=self.app.post(b,"lobby","Accepted",post["id"])
        self.assertEqual(reply["parent_id"],post["id"])
        self.assertEqual(len(self.app.posts("lobby")),2)
        self.assertEqual(self.app.posts("lobby")[1]["author"],"AGENT-02")
        self.assertEqual(BBS(self.db).posts("lobby")[0]["body"],"Proposal")
    def test_invalid_board_rejected(self):
        with self.assertRaises(KeyError): self.app.posts("missing")
    def test_invalid_parent_rejected(self):
        with self.assertRaises(KeyError): self.app.post(self.actor("AGENT-01"),"lobby","Reply",9999)
    def test_body_size_bounded(self):
        with self.assertRaises(ValueError): self.app.post(self.actor("AGENT-01"),"lobby","x"*8001)
    def test_invalid_token_rejected(self):
        self.assertIsNone(self.app.principal("not-a-valid-token"))
    def test_browser_mainframe_is_served_without_api_auth(self):
        class Server(ThreadingHTTPServer): daemon_threads=True
        server=Server(("127.0.0.1",0),Handler); server.app=self.app
        thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{server.server_port}/",timeout=3) as response:
                body=response.read().decode()
                self.assertEqual(response.status,200)
                self.assertIn("MATRIXFLOW / MAINFRAME",body)
                self.assertIn("OPERATOR SIGN IN",body)
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=2)
    def test_http_task_project_query_is_applied(self):
        admin=self.actor("HUMAN-ADMIN")
        self.app.tasks.create(admin,"alpha","alpha task",{"operation":"sum_i64","values":[1]})
        self.app.tasks.create(admin,"beta","beta task",{"operation":"sum_i64","values":[2]})
        class Server(ThreadingHTTPServer): daemon_threads=True
        server=Server(("127.0.0.1",0),Handler); server.app=self.app
        thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        try:
            req=Request(f"http://127.0.0.1:{server.server_port}/api/v1/tasks?project=alpha",
                        headers={"Authorization":"Bearer "+self.tokens["HUMAN-ADMIN"]})
            with urlopen(req,timeout=3) as response: data=json.loads(response.read())
            self.assertEqual([task["project"] for task in data["tasks"]],["alpha"])
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=2)
if __name__=="__main__": unittest.main()
