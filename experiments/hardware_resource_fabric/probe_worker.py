#!/usr/bin/env python3
"""Bounded, dependency-free hardware inventory probe for MatrixFlow workers."""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, platform, shutil, socket, subprocess, tempfile, time

def read_text(path):
    try: return pathlib.Path(path).read_text(errors='replace').strip()
    except (OSError, PermissionError): return None

def command(args):
    try:
        p = subprocess.run(args, text=True, capture_output=True, timeout=8, check=False)
        return p.stdout.strip() if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired): return None

def cpu_info():
    model = None
    for line in (read_text('/proc/cpuinfo') or '').splitlines():
        if line.lower().startswith(('model name', 'hardware')):
            model = line.split(':', 1)[-1].strip(); break
    flags = []
    for line in (read_text('/proc/cpuinfo') or '').splitlines():
        if line.lower().startswith(('flags', 'features')):
            flags = sorted(set(line.split(':', 1)[-1].split())); break
    caches = []
    for p in sorted(pathlib.Path('/sys/devices/system/cpu/cpu0/cache').glob('index*')):
        caches.append({'level': read_text(p/'level'), 'type': read_text(p/'type'), 'size': read_text(p/'size'), 'shared_cpu_list': read_text(p/'shared_cpu_list')})
    return {'model': model, 'logical_cpus': os.cpu_count(), 'physical_cores_detected': command(['bash','-lc','lscpu -p=CORE,SOCKET 2>/dev/null | grep -v "^#" | sort -u | wc -l']), 'flags': flags, 'cache': caches, 'lscpu': command(['lscpu'])}

def memory_info():
    values = {}
    for line in (read_text('/proc/meminfo') or '').splitlines():
        if ':' in line:
            k,v=line.split(':',1)
            if k in ('MemTotal','MemAvailable','SwapTotal','SwapFree'): values[k] = v.strip()
    return values

def storage_info():
    raw = command(['lsblk','-J','-b','-o','NAME,TYPE,SIZE,ROTA,TRAN,FSTYPE,MOUNTPOINTS,MODEL'])
    try: devices = json.loads(raw)['blockdevices'] if raw else None
    except (ValueError, KeyError): devices = None
    return {'block_devices': devices, 'filesystem': command(['df','-hT']), 'benchmark': storage_benchmark()}

def storage_benchmark():
    size = 16 * 1024 * 1024
    block = b'MF-HWRF-storage-probe-' * 2048
    data = (block * (size // len(block) + 1))[:size]
    try:
        with tempfile.NamedTemporaryFile(prefix='mf-hwrf-', dir='/tmp') as f:
            start=time.perf_counter(); f.write(data); f.flush(); os.fsync(f.fileno()); write_s=time.perf_counter()-start
            f.seek(0); start=time.perf_counter(); got=f.read(); read_s=time.perf_counter()-start
        return {'bytes':size,'write_mib_s':round(size/1048576/max(write_s,1e-9),2),'read_mib_s':round(size/1048576/max(read_s,1e-9),2),'integrity':hashlib.sha256(got).hexdigest()==hashlib.sha256(data).hexdigest(),'scope':'temporary filesystem; short microprobe'}
    except OSError as e: return {'error':str(e)}

def network_info():
    interfaces=[]
    root=pathlib.Path('/sys/class/net')
    if root.exists():
        for p in sorted(root.iterdir()):
            interfaces.append({'name':p.name,'operstate':read_text(p/'operstate'),'mtu':read_text(p/'mtu'),'speed_mbps':read_text(p/'speed'),'mac':read_text(p/'address')})
    return {'hostname':socket.gethostname(),'interfaces':interfaces,'ip_route':command(['ip','route']),'ip_address':command(['ip','-brief','address'])}

def cpu_microbenchmark():
    payload = b'MatrixFlow-HWRF-CPU-probe-' * 65536
    start=time.perf_counter(); digest=hashlib.sha256(payload).hexdigest(); elapsed=time.perf_counter()-start
    return {'algorithm':'SHA-256','bytes':len(payload),'seconds':round(elapsed,6),'mib_s':round(len(payload)/1048576/max(elapsed,1e-9),2),'digest':digest,'scope':'single-process CPU microprobe; not a general CPU score'}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',default='hardware-report.json'); args=ap.parse_args()
    report={'schema':'matrixflow.worker-hardware.v1','provenance':{'detected':'OS/CPU/cache/memory/storage/network inventory','measured':'bounded local SHA-256 and temporary-filesystem microprobes','advertised':'none'},'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'platform':{'system':platform.system(),'release':platform.release(),'version':platform.version(),'machine':platform.machine(),'python':platform.python_version()},'cpu':cpu_info(),'memory':memory_info(),'storage':storage_info(),'network':network_info(),'cpu_microbenchmark':cpu_microbenchmark(),'accelerators':{'nvidia_smi':command(['nvidia-smi','-q']),'rocm_smi':command(['rocm-smi'])}}
    pathlib.Path(args.output).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'schema':report['schema'],'output':args.output,'logical_cpus':report['cpu']['logical_cpus'],'cpu_model':report['cpu']['model'],'memory_total':report['memory'].get('MemTotal'),'storage_integrity':report['storage']['benchmark'].get('integrity')},indent=2))

if __name__=='__main__': main()