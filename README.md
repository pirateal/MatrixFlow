# MatrixFlow

**A Revolutionary Approach to Low-Energy, High-Performance Computation**

MatrixFlow is a GPU-accelerated framework that replaces traditional binary logic with embedding-based computation in high-dimensional matrices. By harnessing low-energy states and extreme parallelism on NVIDIA GPUs, MatrixFlow delivers energy-efficient, ultra-fast simulations of CPU, memory, DSP, I/O and custom hardware—paving the way for a new era of software-defined “chips” built entirely from matrix operations.

---

## 🔑 Key Features

- **Embedding-Based Logic**  
  Perform logic gates (AND, OR, XOR, etc.) directly within dense matrix embeddings—no transistors or branch instructions required.  
- **Low-Energy Matrix Flow**  
  Exploit matrix energy minima to guide computation, reducing wasted operations and power draw.  
- **GPU Acceleration**  
  Leverage CUDA-enabled parallelism (via CuPy, PyTorch or similar) to scale effortlessly from 8×8 up to 16 384×16 384 matrices.  
- **Quantum-Inspired**  
  Draw inspiration from quantum amplitude embeddings to minimize energy usage while maximizing computational throughput.  
- **Modular Architecture**  
  Plug-and-play submodules for CPU emulation, memory management, RAID-style disk simulation, DSP pipelines, RF modem logic and more.

---

## 🚀 Getting Started

### Prerequisites

- **Python** 3.7 or higher  
- **CUDA Toolkit** 11.0+  
- **NVIDIA GPU** (e.g. GeForce RTX 3060)  
- **CuPy** (or PyTorch with CUDA support)  
- **NumPy**, **SciPy**

### Installation

```bash
git clone https://github.com/pirateal/MatrixFlow.git
cd MatrixFlow
python -m venv venv
source venv/bin/activate       # On Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
▶️ Running a Quick Demo
bash
Copy
Edit
# CPU emulator test
python sandbox/templates/cpu_emulator_test.py

# Tensor-clock oscillator demo
jupyter notebook examples/tensor_clock_demo/demo.ipynb
🔨 Basic Usage
python
Copy
Edit
import numpy as np
from matrixflow import MatrixCompute

# Define two 2×2 matrices for AND-gate simulation
A = np.array([[1, 0],
              [1, 1]])
B = np.array([[1, 1],
              [0, 1]])

mc = MatrixCompute(A, B)
result = mc.and_operation()
print("AND result:\n", result)
📈 Achievements to Date
Embedding-Based Logic Gates
Validated AND, OR, XOR at scales up to 16 384×16 384 matrices.

Full 8080 CPU Emulation
All ALU ops, memory reads/writes and carry-propagation handled via matrix transforms.

Matrix-Based PACTOR Modem & SDR
RF data paths simulated in parallel, supporting FT8/JT65/WSPR modes.

Matrix-Oscillator Clock
Deterministic, matrix-driven “clock” with sub-nanosecond precision benchmarks.

Matrix RAID Engine
RAID0/RAID1 via tiled matrix-disk images and GPU-accelerated parity logic.

🌌 Vision & Roadmap
Dynamic Flow Control
Real-time adaptation of matrix energy landscapes to optimize runtime efficiency.

Advanced Embeddings
Explore tensor decompositions and quantum-inspired state encodings.

Hardware Integration
Partner with FPGA/ASIC vendors to craft custom tensor-core-style silicon.

AI-Assisted Ecosystem
Auto-generated docs, example sandboxes and CI-driven index to keep MatrixFlow evolving.

🤝 Contributing
We welcome all kinds of contributions—whether it’s new matrix modules, performance optimizations, docs or example notebooks.

Fork the repo & create a descriptive branch

Adhere to PEP 8 and existing code style

Add front-matter metadata to any new docs

Write tests for new features

Open a PR referencing related issues

See CONTRIBUTING.md for full details.

📜 License
MatrixFlow is released under the MIT License. See LICENSE for details.

✉️ Contact & Acknowledgments
Questions or ideas? Open an issue or discussion on GitHub.
Thanks to the open-source ecosystem—CuPy, PyTorch, NumPy, SciPy—and to everyone pushing the frontiers of computation.

markdown
Copy
Edit
Embedding-Based GPU Computation • Low-Energy Matrix Flow • Software-Defined Chips
MatrixFlow: Reimagining computation at the intersection of mathematics, physics and next-gen hardware.




## Quick-launch Ollama API

Launch a temporary CPU Ollama server on one GitHub Actions Linux runner and expose its HTTP and WebSocket APIs through a Cloudflare Quick Tunnel. See [Quick-launch Ollama API through Cloudflare](docs/QUICK_LAUNCH_OLLAMA_CLOUDFLARE.md) and run the [MatrixFlow AI Resource Machine workflow](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-ollama-chat.yml).

## Browser Linux Desktop

The confirmed GitHub Actions XFCE + noVNC browser desktop setup is documented in [docs/REMOTE_DESKTOP.md](docs/REMOTE_DESKTOP.md). Launch it from the [MatrixFlow XFCE Browser Desktop workflow](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-xfce-desktop.yml).


## Remote Media Offload

MatrixFlow's remote desktop remains the lightweight XFCE + noVNC control plane. Video acceleration is being developed as a separate media plane so browser playback can use the viewer's local hardware decoder where supported.

See [Remote Media Offload architecture and milestones](docs/REMOTE_MEDIA_OFFLOAD.md) and run the [Remote Media CPU Baseline workflow](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-remote-media-baseline.yml) to measure conventional FFmpeg CPU encode/decode performance.

## Distributed CPU Runner Fabric

- [Consolidated communication record](docs/GITHUB_RUNNER_COMMUNICATION.md) — evidence from the bidirectional exchange, authenticated four-runner TCP bridge, and next llama.cpp RPC validation steps.

MatrixFlow has verified bidirectional message exchange between independent GitHub-hosted CPU runners, followed by a four-runner authenticated reverse-tunnel bridge. These are separate milestones: the first uses GitHub Actions artifacts for store-and-forward messages; the second provides live TCP echo paths through pinned Chisel tunnels.

- [GitHub-native bidirectional runner exchange](docs/MATRIXFLOW_GITHUB_NATIVE_BIDIRECTIONAL_FABRIC.md) — two successful runs, 4 MiB each direction.
- [Secure RPC transport bridge](docs/SECURE_RPC_BRIDGE.md) — four runner jobs passed; three remote reverse paths returned 2 MiB each with matching SHA-256.
- [Four-runner GitHub-native all-to-all fabric](docs/MATRIXFLOW_GITHUB_NATIVE_FOUR_RUNNER_FABRIC.md) — topology and validation plan.

Workflows: [bidirectional exchange](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-github-native-bidirectional.yml) · [secure RPC bridge](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-secure-rpc-bridge.yml).

These milestones establish communication and transport integrity. They do **not** yet prove llama.cpp model sharding or a distributed-inference speedup.



## CPU LLM Model Comparison

Compare compact and larger Ollama models on a four-thread, 16 GiB CPU runner while retaining the same OpenAI-compatible HTTP and WebSocket API: [16GB CPU Model Lab](docs/CPU_MODEL_LAB_16GB.md) · [Launch model benchmark workflow](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-ollama-model-lab.yml).


## MatrixFlow Service Desktop

The new full browser-based Service Desktop is being built on `matrixflow-service-desktop-v1`. It combines a persistent primary controller with a warm-standby design, controller-hosted PostgreSQL and shared-file storage, hybrid local/distributed AI, the existing MatrixFlow worker network and a protected browser edge using the operator's existing Cloudflare domain.

- [Approved build specification](docs/service-desktop/BUILD_SPECIFICATION.md)
- [Controller and worker architecture](docs/service-desktop/ARCHITECTURE.md)
- [Stage 1 acceptance and qualification record](docs/service-desktop/STAGE1_ACCEPTANCE.md)
- [Stage 1 local deployment guide](experiments/service_desktop/README.md)

Stage 1 now has a React desktop shell, FastAPI operator API, PostgreSQL/Alembic schema, worker enrollment endpoint and Docker Compose deployment. CI has qualified the API tests, PostgreSQL migration and complete local browser/API stack. This is not yet a persistent deployment; no Cloudflare URL is published.
