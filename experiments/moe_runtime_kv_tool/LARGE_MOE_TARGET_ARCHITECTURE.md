# MatrixFlow Large MoE Inference Architecture — Qwen3-30B-A3B

**Status:** design and CPU reference prototype  
**Primary model target:** Qwen3-30B-A3B-Instruct-2507  
**Secondary comparison:** Mixtral 8x7B and existing OLMoE/TinyMoE work

## 1. Why this model

The Qwen3-30B-A3B-Instruct-2507 model card reports 30.5B total parameters,
3.3B activated parameters, 48 transformer layers, 32 query heads, 4 KV heads,
128 experts and 8 selected experts per token. Its model card describes improved
tool usage and 256K long-context understanding.

The public config identifies the architecture as Qwen3MoeForCausalLM and gives
hidden size 2048, head dimension 128, MoE intermediate size 768 and
max_position_embeddings 262144.

This is a useful target because it combines a large expert bank, sparse
per-token computation, native agent/tool-use training and a demanding KV
working set. Exact checkpoint revision/config must be pinned for every
reproducible experiment.

## 2. KV cache sizing

For standard FP16/BF16 K and V cache:

    bytes_per_token =
        layers * 2(K,V) * kv_heads * head_dim * bytes_per_element

For Qwen3-30B-A3B-Instruct-2507:

    48 * 2 * 4 * 128 * 2 = 98,304 bytes/token = 96 KiB/token

| Context | One sequence FP16 KV | Four sequences |
|---:|---:|---:|
| 32K | 3 GiB | 12 GiB |
| 128K | 12 GiB | 48 GiB |
| 256K | 24 GiB | 96 GiB |

Hypothetical lower-precision capacity at 256K:

| KV representation | Estimated one-sequence capacity |
|---|---:|
| FP16/BF16 | 24 GiB |
| INT8 | 12 GiB |
| Packed 4-bit | 6 GiB |

INT8 and 4-bit are capacity projections only. They require calibration,
per-layer error measurements and end-to-end quality validation before use.
Scale metadata, alignment and temporary buffers increase real allocation.

## 2A. Bounded KV payload prototype

The initial allocator remains a metadata/capacity model for large contexts. A separate bounded payload layer now stores actual page bytes:

- `KVPagePayloadStore` supports bounded in-memory pages or a local file-backed `mmap`.
- `PagedKVPayloadCache` wraps the metadata allocator and writes/reads actual per-token KV payloads, including prefix copies and reference-counted release.
- The Qwen3 two-token CPU path serializes its actual post-RoPE K and V tensors to BF16 bytes, appends each token to the page store, and checks byte-exact readback.
- The verified two-token run wrote/read 4,096 bytes total (2,048 bytes per token, one layer), in one 32 KiB page configured for 16 tokens. Internal fragmentation is reported explicitly.

This verifies bounded local payload storage and page accounting. The local file-backed mmap is not a physical NVMe benchmark. `CacheTier` still models placement/capacity only; host DRAM, NVMe, RDMA/remote transfers, eviction, quantization and hardware DMA are future work.

## 3. Inference datapath

Separate prompt prefill from autoregressive decode.

### Prefill

1. Token IDs and position metadata enter the embedding/position path.
2. Each layer performs Q/K/V projections and GQA attention.
3. K/V blocks are appended to the paged KV store.
4. The MoE router computes 128 expert scores.
5. Top-8 experts are selected and normalized.
6. Gate/up/down projections execute for selected experts.
7. Expert outputs are weighted and accumulated.
8. Residual and normalization stages advance to the next layer.

Prefill is a batched matrix-matrix workload. It should use larger tiles and
reuse weight/activation blocks.

### Decode

1. Consume the newest token state.
2. Execute attention against the existing paged KV blocks.
3. Route the token to the selected experts.
4. Execute the selected expert projections.
5. Produce vocabulary logits and select the next token.
6. Append new K/V values and feed the selected token back into the next step.

Decode is generally a low-batch, memory-sensitive workload. The design must
optimize weight movement, KV locality and expert residency, not only peak MACs.

## 4. MatrixFlow hardware-inspired compute fabric

The goal is not to copy an FPGA bitstream or require an FPGA board. Use
FPGA-style dataflow and configurable logic as the architectural reference,
then express the compute structures through MatrixFlow FP4/lattice primitives
and validate them on CPU runners before selecting a hardware implementation.

Proposed logical units:

- **Token sequencer:** deterministic layer/operation state machine and decode loop.
- **GQA attention unit:** query/key/value transforms, grouped attention and KV page lookup.
- **MoE router unit:** 128-way score evaluation, top-8 selection and dispatch descriptors.
- **Expert tile units:** packed low-bit weights, gate/up/SiLU/down execution and accumulation.
- **KV page-table unit:** sequence IDs, block tables, prefix sharing, copy-on-write and tier locations.
- **Weight/activation DMA:** asynchronous movement between local, host, NVMe and remote tiers.
- **Tool event controller:** recognizes a model-specific tool-call event and pauses generation safely.
- **Output/sampling unit:** logits processing, sampling and token feedback.

FP4 is a representation choice to test, not a claim that arbitrary BF16 model
weights can be converted to four bits without quality loss. Keep a BF16/FP16
reference and exact dense fallback until each candidate passes its error budget.

## 5. Tool-call boundary

The NPU should not execute arbitrary tools or shell commands.

1. The model emits a tool-call token sequence.
2. A model adapter parses the checkpoint's native format into a structured event.
3. The hardware controller enters TOOL_WAIT and emits the event plus call ID.
4. An external allowlisted tool broker validates name and arguments.
5. The broker returns a structured result.
6. The result is tokenized and supplied as tool output.
7. The controller resumes the same conversation/KV state.

This permits autonomous inference while keeping network, filesystem and other
side effects outside the neural compute fabric. The current Python demo
implements a strict allowlist and a deterministic calculator only. A Qwen3/Hermes
adapter parses one or more JSON objects inside tool_call tags, validates object
arguments, executes all calls through the allowlist, and returns tool_response
blocks in a user message before generation resumes. Qwen3's official template
supports parallel and multi-step tool calls.

## 6. Expert-parallel placement and distributed execution

A first placement planner maps the 128 Qwen experts across four workers and
estimates one hidden-state broadcast per token/worker plus one locally
aggregated partial output per token/worker. This is a traffic model, not a
network benchmark. The next test should compare round-robin placement with
router-frequency-aware placement using captured real expert routes.

## 7. Memory hierarchy and distributed execution

Target a tiered memory model:

- local accelerator/cache-resident working set for active tiles and hot KV pages;
- host DRAM for resident model weights and most KV pages;
- NVMe for cold KV pages, checkpoint staging and spill;
- MatrixFlow Hardware Resource Fabric for remote expert/weight/KV placement.

Do not move every token's full hidden state across nodes. Place experts by layer,
batch token dispatch to each expert owner, coalesce transfers, and return only
the expert output vectors and required metadata. The existing MHRF work on
binary batching, authenticated relay and cross-runner workers can provide the
transport experiments, but relay throughput must not be mistaken for RDMA.

A scheduler should account separately for:
- expert weight bytes fetched;
- KV page bytes read/written;
- activation bytes transferred;
- routing metadata;
- queueing and synchronization;
- local compute time.

## 7A. Real 17-token Qwen3 K/V page-boundary validation

The pinned Qwen3-30B-A3B-Instruct-2507 checkpoint has now been exercised with a tokenizer-verified prompt containing 16 text tokens plus BOS. The bounded CPU reference executes the real layer-0 input normalization, Q/K/V projections, Q/K head normalization, position-dependent RoPE, sequential causal GQA, attention output/residual, post-attention normalization and per-token top-8 router.

The test writes each post-RoPE K and V pair as BF16 to the file-backed payload cache as the sequence advances. It verifies one page after token 16 and a second page after token 17. The resulting page table contains 16 tokens in page 0 and one token in page 1. The 17 K/V payloads total 34,816 bytes and were recovered byte-exactly both token-by-token and as one contiguous sequence. Two 32 KiB pages allocate 65,536 physical bytes; the final 30,720 bytes are internal fragmentation.

The final causal attention probability tensor is [32, 17], with maximum per-head normalization error 2.38e-7. Router top-8 selection runs for all 17 positions and produces a 24-expert union. This page test does not fetch expert MLP banks; it is focused on sequential attention and cache-page correctness. The runner uses only 38.30 MB of selected checkpoint tensor payload and does not download the full embedding matrix or full model.

Verification: workflow run [52294835233](https://github.com/pirateal/MatrixFlow/actions/runs/52294835233); artifact [report](https://github.com/pirateal/MatrixFlow/actions/runs/52294835233/artifacts/18049992125).

Boundary: this is one transformer layer with supplied prompt tokens, not autoregressive generation or a multi-layer forward. File-backed mmap is local temporary-file storage and does not establish NVMe, host/remote tier transfer, DMA, CXL, RDMA or performance.

## 7B. HOST-memory / filesystem spill and fetch

A two-tier payload backend now connects page placement metadata to actual payload bytes:

- HOST pages reside in bounded bytearray storage in process memory.
- NVME-tier pages reside in fixed-slot regular files with explicit writes, reads and fsync.
- HOST-to-NVME spill writes and flushes the destination page before allocator placement is changed and the host page is released.
- NVME-to-HOST fetch copies the page into a host slot before changing placement and releasing the file slot.
- If HOST capacity is exhausted, the allocator may assign a newly created page directly to the file tier.
- Shared page references continue to resolve through one physical page when that page moves; bounded capacity failures leave the original page location and contents intact.

The Qwen3 17-token layer-0 integration spills its first full 32 KiB page while retaining a second 1-token page in host memory. It reads all 17 real K/V payloads while the first page is file-backed, then fetches the page back and verifies the complete sequence again. Both reads are byte-exact. The workflow records 32,768 bytes transferred in each direction, one filesystem fsync, 32,768 payload bytes written to the file, and 65,536 file bytes read (one sequence read plus the fetch read). Initial page zero-fill is accounted separately.

Verification: workflow run [52296610611](https://github.com/pirateal/MatrixFlow/actions/runs/52296610611); artifact [report](https://github.com/pirateal/MatrixFlow/actions/runs/52296610611/artifacts/18050487884).

**Important distinction:** HOST means process/host RAM in this CPU reference. The NVME tier is ordinary file I/O on the GitHub runner filesystem. GitHub's hosted environment does not prove which physical block device backs that path, so this is not an NVMe device benchmark. LOCAL/REMOTE payload transports, direct I/O, physical-device identification, performance measurements, DMA/CXL/RDMA, and production eviction/replacement remain future work.

## 7C. GitHub runner storage-device identification

The workflow now includes kv_storage_device_probe.py. It resolves the filesystem mount with findmnt, follows visible block devices with lsblk, and performs a 16 MiB buffered write/read/fsync round-trip with SHA-256 verification.

On workflow run 52297452795, the runner's temporary directory resolved to an ext4 filesystem on /dev/sda1, parent /dev/sda, which lsblk identified as a Virtual Disk with rotational=true and no NVMe transport. The script correctly reported physical_nvme_verified=false. The actual hypervisor backing device is not exposed, so no physical NVMe conclusion is possible.

The 16 MiB filesystem test read back the exact bytes. Reported short-run figures were approximately 1,069.7 MiB/s write, 1,180.8 MiB/s read and 5.2 ms for fsync. These are buffered filesystem observations; reads may come from page cache. They are not physical device benchmarks.

Workflow: [52297452795](https://github.com/pirateal/MatrixFlow/actions/runs/52297452795); artifact: [combined K/V and device-probe report](https://github.com/pirateal/MatrixFlow/actions/runs/52297452795/artifacts/18051910475).

## 8. GitHub Runner verification plan

GitHub-hosted Ubuntu CPU runners are the first reproducible test environment.
They validate software semantics and capacity models; they do not prove
physical CPU-free execution.

Stages:

1. Verify official model config and KV arithmetic.
2. Test paged allocation, prefix sharing, copy-on-write and tier spill.
3. Test top-k routing and expert-bank residency.
4. Test tool event, allowlist, result return and generation resume.
5. Load a bounded real checkpoint shard and validate expert tensor shapes.
6. Capture real model router IDs, weights and hidden-state traces.
7. Compare INT4/FP4/MatrixFlow representations against dense BF16/FP16 outputs.
8. Implement and validate real paged KV payload storage. Bounded memory pages, 17-token page crossing, HOST-to-filesystem spill and filesystem-to-HOST fetch are now verified. Next identify a known NVMe block device and benchmark it explicitly.
9. Define RTL/logic-cell interfaces only after reference semantics stabilize.

## 9. Acceptance criteria

- Exact model config and tensor-shape validation.
- Correct top-k expert selection and weighted aggregation.
- No KV page leaks after sequence release.
- Bounded host-memory and filesystem payload pages preserve exact token bytes across append, readback, prefix sharing, spill, fetch and release.
- Real 17-token Qwen3 prefill crosses a 16-token page boundary; page-table entries, exact K/V payload readback and internal fragmentation are reported and checked.
- Prefix sharing reduces physical pages and copy-on-write preserves isolation.
- Tier budgets never over-allocate.
- Tool calls cannot escape the registered allowlist.
- Model output error, perplexity and task/tool success are measured against the
  unmodified checkpoint.
- Every performance result separates prefill, decode, weight traffic, KV traffic,
  network transfer and tool wait time.

No speedup, model-quality preservation, tiered-storage transfer performance, or CPU-free hardware execution is
claimed by the current reference prototype.

## CPU token-speed measurement gate

Before claiming that the large MoE/KV architecture improves generation speed, establish a genuine autoregressive CPU baseline. The workflow now runs the full dense Qwen3-0.6B checkpoint on CPU, performs greedy token feedback with `past_key_values` reuse, and records prefill throughput, decode tokens/second, decode milliseconds/token, model-prefill time-to-first-token, end-to-end generated tokens/second, checkpoint download/load time and peak RSS.

This small dense checkpoint is intentionally a practical full-model reference for hosted CPU runners. It does not stand in for the 30B-A3B MoE target. The 30B-A3B path currently verifies selected layer-0 operations, expert routing and KV paging, not full-model autoregressive generation.

The next performance gate is a controlled A/B run on the same CPU host: baseline inference versus MatrixFlow's own execution path, identical checkpoint revision, prompt, output length, CPU thread count and KV settings. Distributed CPU inference must then be measured separately, including inter-worker transfer time and synchronization overhead; summed worker compute rates must not be presented as user-visible token throughput.

### Initial full-model CPU token-speed baseline (2026-12-28)

A complete dense Qwen3-0.6B CPU generation benchmark is now implemented and has produced a first result on a 4-logical-CPU GitHub-hosted Linux VM. With FP32 PyTorch, 4 threads, a 32-token prompt and 24 generated tokens, median prefill was 87.31 tok/s, autoregressive decode was 11.73 tok/s (85.27 ms/token), model-prefill TTFT was 366.51 ms, and end-to-end generated throughput was 10.31 tok/s. Peak process RSS was 4,886.6 MiB. Two repeats were consistent (11.761 and 11.694 decode tok/s).

This establishes a real end-to-end dense-model reference. It does not demonstrate MatrixFlow speedup or full 30B-A3B generation. The next valid comparison must use the same host, checkpoint, prompt, output length and thread count for PyTorch and MatrixFlow. The 30B-A3B route/expert/KV work must remain distinguished from this small dense full-model baseline.
