"""End-to-end smoke test: boot the BBS and run two independent agent clients."""
import contextlib, io, os, subprocess, sys, tempfile, threading, unittest
from pathlib import Path
from http.server import ThreadingHTTPServer
from bbs import BBS, Handler, initialise, api

class BBSEndToEndTest(unittest.TestCase):
    def test_two_agents_post_and_reply_over_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=str(Path(tmp)/"bbs.sqlite3")
            output=io.StringIO()
            with contextlib.redirect_stdout(output): initialise(db)
            tokens={}
            for line in output.getvalue().splitlines():
                if "_TOKEN=" in line:
                    key,value=line.split("=",1); tokens[key.removesuffix("_TOKEN")]=value
            server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
            server.app=BBS(db)
            thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
            url=f"http://127.0.0.1:{server.server_port}"
            try:
                env=os.environ.copy()
                env["MATRIX_AGENT_01_TOKEN"]=tokens["AGENT-01"]
                env["MATRIX_AGENT_02_TOKEN"]=tokens["AGENT-02"]
                subprocess.run([sys.executable,"demo_agents.py","--url",url],check=True,env=env,capture_output=True,text=True,timeout=20)
                posts=api(url,tokens["HUMAN-ADMIN"],"GET","/api/v1/boards/lobby/posts")["posts"]
                self.assertEqual(len(posts),3)
                self.assertEqual([p["author"] for p in posts],["AGENT-01","AGENT-02","AGENT-01"])
                self.assertEqual(posts[1]["parent_id"],posts[0]["id"])
                self.assertEqual(posts[2]["parent_id"],posts[1]["id"])
            finally:
                server.shutdown(); server.server_close(); thread.join(timeout=2)

if __name__=="__main__": unittest.main(verbosity=2)
