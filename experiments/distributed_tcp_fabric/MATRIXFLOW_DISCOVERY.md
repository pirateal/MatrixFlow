# MatrixFlow hardware discovery hub

This is the first runnable discovery milestone. The hub displays its own hardware
and accepts registrations from remote MatrixFlow agents. Agents initiate
outbound HTTP connections, so runner machines do not need inbound firewall
ports. The hub must be reachable from the agents over loopback or a trusted VPN.

## Start on the Windows GPU computer

From the repository root in Windows Command Prompt:

```bat
set MF_DISCOVERY_TOKEN=PASTE_A_LONG_RANDOM_SECRET_HERE
set PYTHONPATH=experiments\distributed_tcp_fabric
python experiments\distributed_tcp_fabric\mf_discovery.py hub --host 0.0.0.0 --port 8780
```

Open `http://127.0.0.1:8780/` on that computer. The dashboard should show the
Windows CPU and any GPU detected by CUDA-enabled PyTorch or `nvidia-smi`.
The server prints `MF_DISCOVERY_LISTENING` when it is ready.

## Connect another Linux runner

On a runner that can reach the Windows computer over the same private VPN:

```bash
export MF_DISCOVERY_TOKEN='PASTE_THE_SAME_LONG_RANDOM_SECRET_HERE'
python experiments/distributed_tcp_fabric/mf_discovery.py agent --server WINDOWS_VPN_IP --port 8780
```

The runner reports its hardware every 15 seconds. It disappears from the dashboard
after 60 seconds without a heartbeat. The hub's `/api/nodes` endpoint requires
the same token in the `X-MF-Token` header; `/health` is a minimal status check.

## Security and current scope

- This first version is plain HTTP. Use loopback or a private VPN only; do not
  expose port 8780 to the public internet. The token is sent in the HTTP header
  and is not encrypted. TLS/reverse-proxy support is a required next step for
  untrusted networks.
- The dashboard is intended for the trusted private network. Do not forward
  the port publicly.
- GPU discovery is best-effort. CUDA-enabled PyTorch reports the usable CUDA
  device and VRAM. If PyTorch is unavailable, `nvidia-smi` can identify NVIDIA
  hardware but explicitly does not prove CUDA execution works.
- The dashboard discovers hardware; it does not yet schedule compute or expose
  the GPU as a transparent PCIe device.
- CI tests hardware-report construction and registration logic using synthetic
  data. They do not prove that a physical RTX 3060 has registered; that requires
  running the hub on the actual Windows PC.
