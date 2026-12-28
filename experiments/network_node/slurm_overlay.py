#!/usr/bin/env python3
"""Disposable four-runner Slurm cluster over the MatrixFlow IPv4 TUN overlay."""
import http.server, json, pathlib, re, secrets, statistics, subprocess, time, urllib.request
IPS = {"worker-01":"10.239.0.11","worker-02":"10.239.0.12","worker-03":"10.239.0.13","worker-04":"10.239.0.14"}
KEY_URL = "http://10.239.0.11:18080/munge.key"
STATUS_URL = "http://10.239.0.11:18080/status"
class State:
    key = None
    status = "starting"
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/munge.key" and State.key:
            body, status = State.key, 200
        elif self.path == "/status":
            body, status = State.status.encode(), 200
        else:
            body, status = b"not ready", 503
        self.send_response(status); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *args): pass
def run(cmd, timeout=180, check=True):
    print("+", " ".join(map(str,cmd)), flush=True)
    r = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    if r.stdout: print(r.stdout[-10000:], flush=True)
    if check and r.returncode: raise RuntimeError("command failed: " + str(cmd))
    return r
def sudo(*args, timeout=180): return run(["sudo",*args], timeout)
def install():
    run(["sudo","apt-get","update","-qq"], 180)
    run(["sudo","apt-get","install","-y","-qq","munge","slurm-wlm","g++"], 240)
def config():
    lines = ["ClusterName=matrixflow","SlurmctldHost=worker-01(10.239.0.11)","AuthType=auth/munge","CryptoType=crypto/munge","SlurmUser=slurm","StateSaveLocation=/var/spool/slurmctld","SlurmdSpoolDir=/var/spool/slurmd","SwitchType=switch/none","MpiDefault=none","ProctrackType=proctrack/linuxproc","TaskPlugin=task/none","SelectType=select/cons_tres","SelectTypeParameters=CR_CPU","ReturnToService=2","SlurmctldPort=6817","SlurmdPort=6818","SrunPortRange=6820-6831"]
    for n,ip in IPS.items(): lines.append("NodeName=%s NodeAddr=%s CPUs=4 State=UNKNOWN" % (n,ip))
    lines.append("PartitionName=debug Nodes=worker-[01-04] Default=YES MaxTime=00:05:00 State=UP")
    return "\n".join(lines)+"\n"
def fetch_key():
    end=time.monotonic()+120
    while time.monotonic()<end:
        try:
            with urllib.request.urlopen(KEY_URL,timeout=5) as r:
                key=r.read()
                if len(key)>=128: return key
        except Exception: pass
        time.sleep(2)
    raise TimeoutError("worker-01 did not publish MUNGE key")
def wait_done():
    end=time.monotonic()+300
    while time.monotonic()<end:
        try:
            with urllib.request.urlopen(STATUS_URL,timeout=5) as r: s=r.read().decode()
            if s=="done": return
            if s.startswith("failed:"): raise RuntimeError(s)
        except RuntimeError: raise
        except Exception: pass
        time.sleep(2)
    raise TimeoutError("Slurm benchmark controller did not finish")
def parse(output):
    found={}
    for line in output.splitlines():
        m=re.search(r"RESULT\s+(\d+)\s+([0-9a-f]{16})",line)
        if m: found[int(m.group(1))]=m.group(2)
    if set(found)!={0,1,2,3}: raise AssertionError("missing benchmark segments: "+repr(found))
    return found
def timed(args):
    t=time.monotonic(); r=run(["srun",*args],180); return time.monotonic()-t,parse(r.stdout)
def benchmark():
    end=time.monotonic()+150
    while time.monotonic()<end:
        r=run(["sinfo","-N","-h","-o","%N %T"],10,False)
        idle={x.split()[0] for x in r.stdout.splitlines() if len(x.split())>1 and x.split()[1].lower()=="idle"}
        if set(IPS)<=idle: break
        time.sleep(3)
    else: raise TimeoutError("four Slurm nodes did not reach IDLE: "+r.stdout)
    run(["srun","-N4","-n4","hostname"],60)
    src=pathlib.Path(__file__).with_name("slurm_cpu_bench.cpp")
    run(["g++","-O3","-march=native","-std=c++17",str(src),"-o","/tmp/mf-slurm-bench"],60)
    binary="/tmp/mf-slurm-bench"
    serial, h0=timed(["-N1","-n1",binary,"4"])
    local=[]; distributed=[]; hl=None; hd=None
    for _ in range(3):
        t,h=timed(["-N1","-n4","--ntasks-per-node=4",binary,"4"]); local.append(t)
        if hl is not None and h!=hl: raise AssertionError("single-node checksum changed")
        hl=h
        t,h=timed(["-N4","-n4","--ntasks-per-node=1",binary,"4"]); distributed.append(t)
        if hd is not None and h!=hd: raise AssertionError("four-node checksum changed")
        hd=h
    if h0!=hl or hl!=hd: raise AssertionError("serial/local/distributed checksums differ")
    lm=statistics.median(local); dm=statistics.median(distributed)
    report={"nodes":list(IPS),"serial_one_task_seconds":round(serial,3),"one_node_four_tasks_median_seconds":round(lm,3),"four_nodes_four_tasks_median_seconds":round(dm,3),"four_node_vs_serial_speedup":round(serial/dm,3),"four_node_vs_one_node_four_tasks_speedup":round(lm/dm,3),"checksums":hd,"local_repeats_seconds":[round(x,3) for x in local],"distributed_repeats_seconds":[round(x,3) for x in distributed]}
    print("MATRIXFLOW_SLURM_BENCHMARK_PASS "+json.dumps(report,sort_keys=True),flush=True)
def run_worker(node):
    server=None
    if node=="worker-01":
        install()
        State.key=secrets.token_bytes(1024)
        server=http.server.ThreadingHTTPServer(("10.239.0.11",18080),Handler)
        import threading
        threading.Thread(target=server.serve_forever,daemon=True).start()
        key=State.key
    else:
        install(); key=fetch_key()
    try:
        run(["sudo","hostname",node])
        pathlib.Path("/tmp/mf-hosts").write_text("".join("%s %s\n"%(ip,n) for n,ip in IPS.items()))
        pathlib.Path("/tmp/mf-conf").write_text(config())
        pathlib.Path("/tmp/mf-key").write_bytes(key)
        run(["sudo","bash","-lc","cat /tmp/mf-hosts >> /etc/hosts"])
        run(["sudo","install","-o","root","-g","root","-m","0644","/tmp/mf-conf","/etc/slurm/slurm.conf"])
        run(["sudo","install","-o","munge","-g","munge","-m","0400","/tmp/mf-key","/etc/munge/munge.key"])
        for d in ["/var/log/slurm","/var/spool/slurmctld","/var/spool/slurmd"]:
            run(["sudo","mkdir","-p",d])
        run(["sudo","chown","-R","slurm:slurm","/var/log/slurm","/var/spool/slurmctld","/var/spool/slurmd"])
        bench=pathlib.Path(__file__).with_name("slurm_cpu_bench.cpp")
        run(["g++","-O3","-march=native","-std=c++17",str(bench),"-o","/tmp/mf-slurm-bench"],60)
        run(["sudo","systemctl","restart","munge"])
        run(["munge","-n"],10)
        run(["sudo","systemctl","restart","slurmd"])
        if node=="worker-01":
            run(["sudo","systemctl","restart","slurmctld"])
            try:
                benchmark(); State.status="done"
            except Exception as e:
                State.status="failed:"+str(e)[:250]; raise
            finally: server.shutdown()
        else: wait_done()
    except Exception as e:
        if node=="worker-01": State.status="failed:"+str(e)[:250]
        raise
    print("SLURM_OVERLAY_WORKER_PASS "+node,flush=True)
