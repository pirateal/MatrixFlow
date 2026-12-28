#!/usr/bin/env python3
"""Disposable seven-node Slurm cluster over the MatrixFlow IPv4 TUN overlay."""
import http.server, json, pathlib, re, secrets, statistics, subprocess, threading, time, urllib.parse, urllib.request
IPS = {"worker-01":"10.239.0.11","worker-02":"10.239.0.12","worker-03":"10.239.0.13","worker-04":"10.239.0.14","worker-05":"10.239.0.15","worker-06":"10.239.0.16","worker-07":"10.239.0.17"}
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
    lines.append("PartitionName=debug Nodes=worker-[01-07] Default=YES MaxTime=00:05:00 State=UP")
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
    found = {}
    task_times_ns = {}
    for line in output.splitlines():
        match = re.search(r"RESULT\s+(\d+)\s+([0-9a-f]{16})", line)
        if match:
            index = int(match.group(1))
            if index in found:
                raise AssertionError("duplicate benchmark result segment " + str(index))
            found[index] = match.group(2)
            continue
        metric = re.search(r"TASK_TIME\s+(\d+)\s+(\d+)", line)
        if metric:
            rank = int(metric.group(1))
            if rank in task_times_ns:
                raise AssertionError("duplicate task timing for rank " + str(rank))
            task_times_ns[rank] = int(metric.group(2))
    if set(found) != set(range(len(IPS))):
        raise AssertionError("missing benchmark segments: " + repr(found))
    if not task_times_ns or any(value <= 0 for value in task_times_ns.values()):
        raise AssertionError("missing or invalid in-process task timings: " + repr(task_times_ns))
    return found, task_times_ns

def timed(args):
    start = time.monotonic()
    result = run(["srun", *args], 180)
    wall_seconds = time.monotonic() - start
    hashes, task_times_ns = parse(result.stdout)
    # Serial mode has one task doing all seven segments. Parallel modes report
    # one task duration per segment; the maximum is their critical path.
    critical_path_seconds = max(task_times_ns.values()) / 1_000_000_000
    return wall_seconds, hashes, task_times_ns, critical_path_seconds


def parse_mandelbrot(output, width, height):
    rows = {}
    for line in output.splitlines():
        match = re.search(r"(?:^|\s)ROW\s+(\d+)\s+([0-9a-f]+)\s*$", line)
        if not match:
            continue
        y, payload = int(match.group(1)), match.group(2)
        if y < 0 or y >= height or len(payload) != width * 6:
            raise AssertionError("invalid Mandelbrot row " + str(y))
        if y in rows:
            raise AssertionError("duplicate Mandelbrot row " + str(y))
        rows[y] = bytes.fromhex(payload)
    if set(rows) != set(range(height)):
        raise AssertionError("missing Mandelbrot rows: " + repr(sorted(set(range(height)) - set(rows))))
    image = pathlib.Path("/tmp/matrixflow_mandelbrot.ppm")
    with image.open("wb") as stream:
        stream.write(("P6\n%d %d\n255\n" % (width, height)).encode("ascii"))
        for y in range(height):
            stream.write(rows[y])
    return image

def mandelbrot_timed(args, width, height):
    start = time.monotonic()
    result = run(["srun", *args], 240)
    wall = time.monotonic() - start
    image = parse_mandelbrot(result.stdout, width, height)
    return wall, image

def mandelbrot_benchmark():
    width, height, max_iter = 512, 512, 700
    src = pathlib.Path(__file__).with_name("slurm_mandelbrot.cpp")
    binary = "/tmp/mf-slurm-mandelbrot"
    run(["g++","-O3","-march=native","-std=c++17","-Wall","-Wextra","-Werror",str(src),"-o",binary],60)
    modes = [
        ("serial_one_task", ["-N1","-n1","-w","worker-01",binary,str(width),str(height),str(max_iter)]),
        ("one_node_four_tasks", ["-N1","-n4","-w","worker-01","--ntasks-per-node=4",binary,str(width),str(height),str(max_iter)]),
        ("seven_nodes_eight_tasks", ["-N7","-n8","--ntasks-per-node=2",binary,str(width),str(height),str(max_iter)]),
    ]
    timings = {name: [] for name,_ in modes}
    placements = {}
    for name,args in modes:
        wall,image = mandelbrot_timed(args,width,height)
        timings[name].append(wall)
        if name == "seven_nodes_eight_tasks":
            p = run(["srun","-N7","-n8","--ntasks-per-node=2","hostname"],60)
            placements[name] = sorted(set(p.stdout.split()))
            if len(placements[name]) != 7:
                raise AssertionError("eight render tasks did not span all seven compute nodes: " + repr(placements[name]))
    for repeat in range(2):
        for offset in range(len(modes)):
            name,args = modes[(offset + repeat) % len(modes)]
            wall,image = mandelbrot_timed(args,width,height)
            timings[name].append(wall)
    medians = {name: statistics.median(values) for name,values in timings.items()}
    report = {
        "workload":"mandelbrot_escape_time",
        "image":str(image),
        "width":width,"height":height,"max_iterations":max_iter,
        "pixel_format":"PPM P6 RGB24",
        "task_layout":{
            "serial_one_task":"1 task on worker-01",
            "one_node_four_tasks":"4 tasks on worker-01",
            "seven_nodes_eight_tasks":"8 tasks across 7 Slurm nodes"
        },
        "distributed_hosts":placements.get("seven_nodes_eight_tasks",[]),
        "wall_seconds":{name:[round(v,4) for v in values] for name,values in timings.items()},
        "median_seconds":{name:round(v,4) for name,v in medians.items()},
        "eight_task_vs_four_task_speedup":round(medians["one_node_four_tasks"]/medians["seven_nodes_eight_tasks"],3),
        "serial_vs_eight_task_speedup":round(medians["serial_one_task"]/medians["seven_nodes_eight_tasks"],3),
        "render_validation":"all rows present exactly once; deterministic RGB payload"
    }
    print("MATRIXFLOW_MANDELBROT_PASS " + json.dumps(report,sort_keys=True),flush=True)
    return report

def slurm_launch_diagnostics():
    print("SLURM_DIAGNOSTIC_BEGIN", flush=True)
    run(["scontrol","ping"],15,False)
    run(["sudo","ss","-ltnp"],15,False)
    for node, ip in IPS.items():
        probe = (
            "import socket,sys; s=socket.socket(); s.settimeout(3); "
            "rc=s.connect_ex((sys.argv[1],6818)); print(sys.argv[1],6818,rc); s.close()"
        )
        run(["python","-c",probe,ip],8,False)
    results = {}
    for node in ("worker-01","worker-02"):
        cmd = ["srun","-N1","-n1","-w",node,"hostname"]
        print("+", " ".join(cmd), flush=True)
        try:
            result = subprocess.run(cmd,text=True,stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT,timeout=20)
            print("SLURM_SINGLE_NODE_PROBE",node,"returncode",result.returncode,
                  "output",result.stdout[-3000:],flush=True)
            results[node] = result.returncode == 0
        except subprocess.TimeoutExpired as exc:
            output = exc.stdout or b""
            if isinstance(output,bytes): output=output.decode(errors="replace")
            print("SLURM_SINGLE_NODE_PROBE",node,"TIMEOUT",output[-3000:],flush=True)
            results[node] = False
    if not all(results.values()):
        run(["sudo","journalctl","-u","slurmctld","-n","100","--no-pager"],15,False)
        run(["sudo","journalctl","-u","slurmd","-n","100","--no-pager"],15,False)
        run(["sudo","tail","-n","100","/var/log/slurm/slurmctld.log"],15,False)
        run(["sudo","tail","-n","100","/var/log/slurm/slurmd.log"],15,False)
        raise RuntimeError("Slurm single-node launch diagnostic failed: " + repr(results))
    print("SLURM_DIAGNOSTIC_PASS",flush=True)


def benchmark():
    iterations_per_segment = 8_000_000
    total_iterations = len(IPS) * iterations_per_segment
    end=time.monotonic()+150
    while time.monotonic()<end:
        r=run(["sinfo","-N","-h","-o","%N %T"],10,False)
        idle={x.split()[0] for x in r.stdout.splitlines() if len(x.split())>1 and x.split()[1].lower()=="idle"}
        if set(IPS)<=idle: break
        time.sleep(3)
    else: raise TimeoutError("seven Slurm nodes did not reach IDLE: "+r.stdout)

    slurm_launch_diagnostics()
    placement = run(["srun","-N7","-n7","hostname"],60)
    hosts = sorted(set(placement.stdout.split()))
    if set(hosts) != set(IPS):
        raise AssertionError("seven-node Slurm placement mismatch: " + repr(hosts))
    resources = run([
        "srun","-N7","-n7","--ntasks-per-node=1","bash","-c",
        'printf "%s|%s\\n" "$(hostname)" "$(nproc)"'
    ],60)
    visible_cpus = {}
    for line in resources.stdout.splitlines():
        if "|" in line:
            host, count = line.split("|",1)
            visible_cpus[host] = int(count)
    if set(visible_cpus) != set(IPS):
        raise AssertionError("could not inventory CPUs on all seven nodes: " + repr(visible_cpus))

    src=pathlib.Path(__file__).with_name("slurm_fp64_bench.cpp")
    run(["g++","-O3","-march=native","-std=c++17","-Wall","-Wextra","-Werror",str(src),"-o","/tmp/mf-slurm-fp64-bench"],60)
    binary="/tmp/mf-slurm-fp64-bench"
    modes = [
        ("serial_one_task", ["-N1","-n1","-w","worker-01",binary,str(len(IPS)),str(iterations_per_segment)]),
        ("one_node_four_tasks", ["-N1","-n4","-w","worker-01","--ntasks-per-node=4",binary,str(len(IPS)),str(iterations_per_segment)]),
        ("seven_nodes_seven_tasks", ["-N7","-n7","--ntasks-per-node=1",binary,str(len(IPS)),str(iterations_per_segment)]),
    ]

    expected = None
    warmups = {}
    for name,args in modes:
        wall, hashes, task_times, critical = timed(args)
        if expected is None:
            expected = hashes
        if hashes != expected:
            raise AssertionError("warm-up checksum mismatch in " + name)
        warmups[name] = {
            "srun_wall_seconds": round(wall,3),
            "compute_critical_path_seconds": round(critical,6),
            "task_times_seconds": {str(k): round(v/1_000_000_000,6)
                                   for k,v in sorted(task_times.items())},
        }

    wall_samples = {name:[] for name,_ in modes}
    compute_samples = {name:[] for name,_ in modes}
    task_samples = {name:[] for name,_ in modes}
    for repeat in range(3):
        for offset in range(len(modes)):
            name,args = modes[(offset + repeat) % len(modes)]
            wall, hashes, task_times, critical = timed(args)
            if hashes != expected:
                raise AssertionError("measured checksum mismatch in " + name)
            wall_samples[name].append(wall)
            compute_samples[name].append(critical)
            task_samples[name].append({
                str(k): round(v/1_000_000_000,6)
                for k,v in sorted(task_times.items())
            })

    wall_medians = {name:statistics.median(values)
                    for name,values in wall_samples.items()}
    compute_medians = {name:statistics.median(values)
                       for name,values in compute_samples.items()}
    serial_compute = compute_medians["serial_one_task"]
    local_compute = compute_medians["one_node_four_tasks"]
    distributed_compute = compute_medians["seven_nodes_seven_tasks"]
    report = {
        "nodes": list(IPS),
        "observed_hosts": hosts,
        "visible_logical_cpus_per_node": visible_cpus,
        "iterations_per_segment": iterations_per_segment,
        "total_segment_iterations": total_iterations,
        "workload": "deterministic_fp64_fma",
        "warmups": warmups,
        "srun_wall_medians_seconds": {
            name: round(value,3) for name,value in wall_medians.items()
        },
        "compute_critical_path_medians_seconds": {
            name: round(value,6) for name,value in compute_medians.items()
        },
        "estimated_srun_and_launch_overhead_medians_seconds": {
            name: round(max(0.0, wall_medians[name] - compute_medians[name]),3)
            for name,_ in modes
        },
        "compute_only_seven_node_vs_serial_speedup": round(
            serial_compute/distributed_compute,3
        ),
        "compute_only_seven_node_vs_one_node_four_tasks_speedup": round(
            local_compute/distributed_compute,3
        ),
        "srun_wall_repeats_seconds": {
            name: [round(value,3) for value in values]
            for name,values in wall_samples.items()
        },
        "compute_critical_path_repeats_seconds": {
            name: [round(value,6) for value in values]
            for name,values in compute_samples.items()
        },
        "per_task_compute_repeats_seconds": task_samples,
        "checksums": expected,
    }
    report["mandelbrot"] = mandelbrot_benchmark()
    print("MATRIXFLOW_SLURM_BENCHMARK_PASS " + json.dumps(report,sort_keys=True),flush=True)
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
        bench=pathlib.Path(__file__).with_name("slurm_fp64_bench.cpp")
        run(["g++","-O3","-march=native","-std=c++17","-Wall","-Wextra","-Werror",str(bench),"-o","/tmp/mf-slurm-fp64-bench"],60)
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
