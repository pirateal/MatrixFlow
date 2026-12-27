# MatrixFlow AI Resource Machine

A single-machine CPU AI workstation launched from GitHub Actions. It inventories the actual runner, benchmarks CPU and memory, reads VM-visible CPU cache topology, automatically chooses an Ollama model from available RAM, and exposes the rolling browser chat through a tokenless Cloudflare Quick Tunnel.

## Launch

1. Open **Actions → MatrixFlow AI Resource Machine**.
2. Select **Run workflow**.
3. Leave **Runner label** as `ubuntu-24.04` for the standard public runner, or enter the exact label of a larger runner already configured for your organisation.
4. Leave **Model** as `auto` to select a model based on detected available RAM.
5. Open the live URL in the workflow run summary.

No GPU, username, password, GitHub secret, or Cloudflare account token is required for this temporary test. Anyone with the public URL can use the machine, so do not send private data.

## Resource strategy

The job is deliberately a single runner / single machine. It uses all visible logical CPUs for Ollama inference, one loaded model, one parallel request, and a context size scaled to available RAM. It does not split the model across runner VMs.

Automatic model policy (based on RAM available at inventory time):

| Available RAM | Model | Context |
|---:|---|---:|
| Under 24 GiB | `qwen3.5:4b` | 8K |
| 24–47 GiB | `qwen3.5:9b` | 16K |
| 48–79 GiB | `qwen3.5:27b` | 32K |
| 80–255 GiB | `qwen3.5:35b` | 32K |
| 256 GiB or more | `qwen3.5:122b` | 64K |

You can override `auto` with any Ollama model tag. The selected model is pulled and kept resident for the runner session.

## Hardware discovery

The workflow records:
- CPU model, architecture, logical CPUs, visible physical-core topology and instruction flags
- L1/L2/L3 cache sizes and sharing topology exposed by Linux sysfs
- Total and currently available RAM
- Visible NUMA nodes and NUMA topology
- Storage devices and their reported size/type
- GPU visibility
- CPU throughput and memory bandwidth via sysbench
- Best-effort hardware performance counters via perf

The inventory is uploaded as the `matrixflow-ai-runner-inventory` artifact and added to the Actions summary.

**Cache note:** L1/L2/L3 cache is hardware-managed and is not general-purpose memory that a process can reserve. The VM-visible cache report tells MatrixFlow how to arrange hot data, tiles, reuse and thread placement. Hypervisor isolation means the guest cannot claim exclusive access to a physical host's cache or hidden host resources.

## Larger runners

GitHub documents larger runner sizes up to 96 vCPUs, 384 GB RAM and 2 TB SSD. Larger runners require a supported GitHub organisation/Enterprise setup and must be configured there first. The workflow's `runner_label` input lets you target the exact label assigned to that larger runner; it cannot provision one by itself.

## Lifetime and security

GitHub-hosted runners are temporary. The chat ends when the job is stopped or reaches its 350-minute limit. The public Quick Tunnel URL is unauthenticated and temporary. This is a research/test machine, not a secure public service.
