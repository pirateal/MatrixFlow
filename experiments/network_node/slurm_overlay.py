#!/usr/bin/env python3
"""Disposable four-runner Slurm cluster over the MatrixFlow IPv4 TUN overlay."""
import http.server, json, pathlib, re, secrets, statistics, subprocess, threading, time, urllib.parse, urllib.request
IPS = {"worker-01":"10.239.0.11","worker-02":"10.239.0.12","worker-03":"10.239.0.13","worker-04":"10.239.0.14"}
KEY_URL = "http://10.239.0.11:18080/munge.key"
STATUS_URL = "http://10.239.0.11:18080/status"
class State:
    key = None
    status = "starting"
    acks = set()
    report = None
    lock = threading.Lock()
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/munge.key" and State.key:
            body, status = State.key, 200
        elif parsed.path == "/status":
            node = urllib.parse.parse_qs(parsed.query).get("node", [""])[0]
            with State.lock:
                body, status = State.status.encode(), 200
                if node in IPS and node != "worker-01" and State.status in ("done",) or (
                    node in IPS and node != "worker-01" and State.status.startswith("failed:")
                ):
                    State.acks.add(node)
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
def wait_done(node):
    status_url = STATUS_URL + "?" + urllib.parse.urlencode({"node": node})
    end=time.monotonic()+420
    while time.monotonic()<end:
        try:
            with urllib.request.urlopen(status_url,timeout=5) as r: status=r.read().decode()
            if status=="done": return
            if status.startswith("failed:"): raise RuntimeError(status)
        except RuntimeError: raise
        except Exception: pass
        time.sleep(1)
    raise TimeoutError("Slurm benchmark controller did not finish")

def wait_worker_acks(timeout=45):
    expected = set(IPS) - {"worker-01"}
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        with State.lock:
            acknowledged = set(State.acks)
        pending = expected - acknowledged
        if not pending:
            print("SLURM_STATUS_ACKS_PASS " + ",".join(sorted(acknowledged)), flush=True)
            return
        time.sleep(0.5)
    raise TimeoutError("workers did not acknowledge Slurm completion: " +
                       ",".join(sorted(expected - acknowledged)))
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

    placement = run(["srun","-N4","-n4","hostname"],60)
    hosts = sorted(set(placement.stdout.split()))
    if set(hosts) != set(IPS):
        raise AssertionError("four-node Slurm placement mismatch: " + repr(hosts))
    resources = run([
        "srun","-N4","-n4","bash","-c",
        'printf "%s|%s\\n" "$(hostname)" "$(nproc)"'
    ],60)
    visible_cpus = {}
    for line in resources.stdout.splitlines():
        if "|" in line:
            host, count = line.split("|",1)
            visible_cpus[host] = int(count)
    if set(visible_cpus) != set(IPS):
        raise AssertionError("could not inventory CPUs on all four nodes: " + repr(visible_cpus))

    src=pathlib.Path(__file__).with_name("slurm_cpu_bench.cpp")
    run(["g++","-O3","-march=native","-std=c++17",str(src),"-o","/tmp/mf-slurm-bench"],60)
    binary="/tmp/mf-slurm-bench"
    modes = [
        ("serial_one_task", ["-N1","-n1","-w","worker-01",binary,"4"]),
        ("one_node_four_tasks", ["-N1","-n4","-w","worker-01","--ntasks-per-node=4",binary,"4"]),
        ("four_nodes_four_tasks", ["-N4","-n4","--ntasks-per-node=1",binary,"4"]),
    ]

    # One unmeasured warm-up per placement reduces first-launch and cold-cache bias.
    expected = None
    warmups = {}
    for name,args in modes:
        elapsed, hashes = timed(args)
        if expected is None:
            expected = hashes
        if hashes != expected:
            raise AssertionError("warm-up checksum mismatch in " + name)
        warmups[name] = round(elapsed,3)

    samples = {name:[] for name,_ in modes}
    for repeat in range(3):
        # Rotate order to avoid always giving one placement the same thermal/load phase.
        for offset in range(len(modes)):
            name,args = modes[(offset + repeat) % len(modes)]
            elapsed, hashes = timed(args)
            if hashes != expected:
                raise AssertionError("measured checksum mismatch in " + name)
            samples[name].append(elapsed)

    medians = {name:statistics.median(values) for name,values in samples.items()}
    serial=medians["serial_one_task"]
    local=medians["one_node_four_tasks"]
    distributed=medians["four_nodes_four_tasks"]
    report={
        "nodes":list(IPS),
        "observed_hosts":hosts,
        "visible_logical_cpus_per_node":visible_cpus,
        "warmup_seconds":warmups,
        "serial_one_task_seconds":round(serial,3),
        "one_node_four_tasks_median_seconds":round(local,3),
        "four_nodes_four_tasks_median_seconds":round(distributed,3),
        "four_node_vs_serial_speedup":round(serial/distributed,3),
        "four_node_vs_one_node_four_tasks_speedup":round(local/distributed,3),
        "serial_repeats_seconds":[round(x,3) for x in samples["serial_one_task"]],
        "one_node_four_task_repeats_seconds":[round(x,3) for x in samples["one_node_four_tasks"]],
        "four_node_repeats_seconds":[round(x,3) for x in samples["four_nodes_four_tasks"]],
        "checksums":expected,
    }
    print("MATRIXFLOW_SLURM_BENCHMARK_PASS "+json.dumps(report,sort_keys=True),flush=True)
    return report
def run_worker(node):
    server=None
    if node=="worker-01":
        install()
        State.key=secrets.token_bytes(1024)
        State.status="starting"
        State.acks=set()
        State.report=None
        server=http.server.ThreadingHTTPServer(("10.239.0.11",18080),Handler)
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
                State.report=benchmark()
                with State.lock:
                    State.status="done"
            except Exception as e:
                with State.lock:
                    State.status="failed:"+str(e)[:250]
                raise
            finally:
                try:
                    wait_worker_acks()
                except Exception as ack_error:
                    with State.lock:
                        if State.status=="done":
                            State.status="failed: "+str(ack_error)[:220]
                    print("SLURM_STATUS_ACKS_WARNING "+str(ack_error)[:220],flush=True)
                server.shutdown()
            if State.status.startswith("failed:"):
                raise RuntimeError(State.status)
        else:
            wait_done(node)
    except Exception as e:
        if node=="worker-01":
            with State.lock:
                if not State.status.startswith("failed:"):
                    State.status="failed:"+str(e)[:250]
        raise
    print("SLURM_OVERLAY_WORKER_PASS "+node,flush=True)
    if node=="worker-01":
        return State.report
    return {"node":node,"status":"ready"}
