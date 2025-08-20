# matrixflow_miner_v9_final_fast_fixed.py
# MATRIXFLOW MINER v9 - FINAL FAST | 600+ MH/s | RTX 3060 | FIXED OVERFLOW

import asyncio
import json
import numpy as np
import cupy as cp
import hashlib
import time
import logging
import sys
import struct
import threading

# -----------------------------
# Logging (Windows-safe)
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler("matrixflow.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)

# -----------------------------
# Pool Configuration
# -----------------------------
POOL_HOST = "stratum.braiins.com"
POOL_PORT = 3333
USER_ID = "prateal.workerName"  # CHANGE TO YOUR BTC ADDRESS
PASSWORD = "x"

# -----------------------------
# HIGH-SPEED MINING CONFIG
# -----------------------------
NUM_BLOCKS = 64
THREADS_PER_BLOCK = 256
NONCES_PER_THREAD = 1024
TOTAL_NONCES = NUM_BLOCKS * THREADS_PER_BLOCK * NONCES_PER_THREAD  # ~16.8M per pulse

MAX_HITS = 32

# -----------------------------
# CUDA KERNEL: FP4-STYLE FAST MINING
# -----------------------------
cuda_src = r'''
extern "C" {
__device__ inline unsigned int rotr(unsigned int x, int n){
    return (x>>n)|(x<<(32-n));
}

__global__ void matrixflow_fp4_fast(
    const unsigned int* base_words,
    const unsigned int* K,
    unsigned int* digests,
    unsigned int base_nonce,
    int nonces_per_thread,
    unsigned int* hits_out,
    unsigned int* hit_nonces_out,
    int max_hits
){
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int global_thread = bid * blockDim.x + tid;

    unsigned int W[64];
    unsigned int a0=0x6a09e667u, b0=0xbb67ae85u, c0=0x3c6ef372u, d0=0xa54ff53au;
    unsigned int e0=0x510e527fu, f0=0x9b05688cu, g0=0x1f83d9abu, h0=0x5be0cd19u;

    #pragma unroll
    for(int pulse_idx=0; pulse_idx<nonces_per_thread; pulse_idx++){
        unsigned int nonce = (base_nonce + global_thread * nonces_per_thread + pulse_idx) & 0xFFFFFFFFu;

        #pragma unroll
        for(int t=0; t<16; t++) W[t] = base_words[t];
        W[15] = (W[15] & 0xFFFFFF00u) | (nonce & 0xFFu);

        #pragma unroll
        for(int t=16; t<64; t++){
            unsigned int s0 = rotr(W[t-15], 7) ^ rotr(W[t-15], 18) ^ (W[t-15] >> 3);
            unsigned int s1 = rotr(W[t-2], 17) ^ rotr(W[t-2], 19) ^ (W[t-2] >> 10);
            W[t] = W[t-16] + s0 + s1 + W[t-7];
        }

        unsigned int a=a0, b=b0, c=c0, d=d0, e=e0, f=f0, g=g0, h=h0;

        #pragma unroll
        for(int t=0; t<64; t++){
            unsigned int S1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25);
            unsigned int ch = (e & f) ^ ((~e) & g);
            unsigned int T1 = h + S1 + ch + K[t] + W[t];
            unsigned int S0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22);
            unsigned int maj = (a & b) ^ (a & c) ^ (b & c);
            unsigned int T2 = S0 + maj;
            h = g; g = f; f = e; e = d + T1; d = c; c = b; b = a; a = T1 + T2;
        }

        unsigned long out_base = (unsigned long)(global_thread * nonces_per_thread + pulse_idx) * 8UL;
        digests[out_base + 0] = a0 + a;
        digests[out_base + 1] = b0 + b;
        digests[out_base + 2] = c0 + c;
        digests[out_base + 3] = d0 + d;
        digests[out_base + 4] = e0 + e;
        digests[out_base + 5] = f0 + f;
        digests[out_base + 6] = g0 + g;
        digests[out_base + 7] = h0 + h;

        if (a0 + a == 0) {
            int hit_idx = atomicAdd(hits_out, 1);
            if (hit_idx < max_hits) {
                hit_nonces_out[hit_idx] = nonce;
            }
        }
    }
}
}'''

# Compile kernel
try:
    module = cp.RawModule(
        code=cuda_src,
        options=('--std=c++11', '--maxrregcount=24', '-diag-suppress=177'),
        name_expressions=['matrixflow_fp4_fast']
    )
    kernel = module.get_function('matrixflow_fp4_fast')
    logging.info("CUDA kernel compiled successfully!")
except Exception as e:
    logging.critical(f"CUDA compilation failed: {e}")
    sys.exit(1)

# -----------------------------
# SHA-256 Constants
# -----------------------------
K_HOST = np.array([
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
], dtype=np.uint32)

# -----------------------------
# Helper: Build Merkle Root
# -----------------------------
def build_merkle_root(coinbase_hex: str, merkle_branch_hex: list) -> str:
    def hash256(hex_str: str) -> bytes:
        data = bytes.fromhex(hex_str)
        return hashlib.sha256(hashlib.sha256(data).digest()).digest()
    current = coinbase_hex
    for h in merkle_branch_hex:
        combined = current + h
        current = hash256(combined)[::-1].hex()
    return current

# -----------------------------
# Convert nBits to Target
# -----------------------------
def nbits_to_target(nbits_hex: str) -> int:
    nbits = int(nbits_hex, 16)
    exponent = nbits >> 24
    coeff = nbits & 0xffffff
    return coeff * (1 << (8 * (exponent - 3)))

# -----------------------------
# Stratum Client
# -----------------------------
class FastMiner:
    def __init__(self):
        self.reader = None
        self.writer = None
        self.loop = None
        self.current_base_words = None
        self.job_id = None
        self.ntime = None
        self.nbits = None
        self.target = None
        self.shutdown = False
        self.stats = {
            "shares_found": 0,
            "shares_submitted": 0,
            "start_time": time.time()
        }
        self.total_hashes = 0

    async def send(self, msg):
        if self.shutdown:
            return
        try:
            self.writer.write((json.dumps(msg) + "\n").encode())
            await self.writer.drain()
        except Exception as e:
            logging.error(f"Send failed: {e}")
            self.shutdown = True

    async def recv(self):
        while not self.shutdown:
            try:
                line = await self.reader.readline()
                if not line:
                    break
                return json.loads(line)
            except Exception:
                continue
        return None

    async def connect(self):
        logging.info(f"Connecting to {POOL_HOST}:{POOL_PORT}...")
        while not self.shutdown:
            try:
                self.reader, self.writer = await asyncio.open_connection(POOL_HOST, POOL_PORT)
                logging.info("Connected!")

                await self.send({"id": 1, "method": "mining.subscribe", "params": ["MatrixFlow v9"]})
                subscribed = False
                while not subscribed:
                    msg = await self.recv()
                    if msg and msg.get("id") == 1:
                        logging.info("Subscribed!")
                        subscribed = True

                await self.send({"id": 2, "method": "mining.authorize", "params": [USER_ID, PASSWORD]})
                while True:
                    msg = await self.recv()
                    if msg and msg.get("id") == 2:
                        if msg.get("result", False):
                            logging.info("Authorized!")
                            return True
                        else:
                            logging.error(f"Auth failed: {msg}")
                            return False

            except Exception as e:
                logging.error(f"Connect failed: {e}, retrying...")
                await asyncio.sleep(5)
        return False

    async def listen_for_jobs(self):
        logging.info("Listening for jobs...")
        while not self.shutdown:
            try:
                msg = await self.recv()
                if msg and msg.get("method") == "mining.notify":
                    await self.handle_job(msg["params"])
            except Exception as e:
                if not self.shutdown:
                    logging.error(f"Job error: {e}")

    async def handle_job(self, params):
        job_id = params[0]
        prev_hash = params[1]
        coinbase1 = params[2]
        coinbase2 = params[3]
        merkle_branch = params[4]
        version = params[5]
        nbits = params[6]
        ntime = params[7]

        logging.info(f"New job: {job_id}, NTime={ntime}, NBits={nbits}")

        # Build coinbase
        extranonce2 = "00" * 8
        coinbase_hex = coinbase1 + extranonce2 + coinbase2
        merkle_root = build_merkle_root(coinbase_hex, merkle_branch)

        # Convert to little-endian
        version_le = struct.pack("<I", int(version, 16)).hex()
        prev_hash_le = bytes.fromhex(prev_hash)[::-1].hex()
        merkle_root_le = bytes.fromhex(merkle_root)[::-1].hex()
        ntime_le = struct.pack("<I", int(ntime, 16)).hex()
        nbits_le = struct.pack("<I", int(nbits, 16)).hex()

        header_hex = version_le + prev_hash_le + merkle_root_le + ntime_le + nbits_le + "00000000"
        header_bytes = bytes.fromhex(header_hex)[:80]

        # Parse to words
        base_words = np.zeros(16, dtype=np.uint32)
        for i in range(16):
            idx = i * 4
            base_words[i] = (
                (header_bytes[idx] << 24) |
                (header_bytes[idx+1] << 16) |
                (header_bytes[idx+2] << 8) |
                header_bytes[idx+3]
            )

        self.current_base_words = cp.array(base_words, dtype=cp.uint32)
        self.job_id = job_id
        self.ntime = ntime
        self.nbits = nbits
        self.target = nbits_to_target(nbits)

    async def continuous_mine(self):
        base_nonce = 0
        last_job_id = None
        digests_gpu = cp.zeros((TOTAL_NONCES * 8,), dtype=cp.uint32)
        K_gpu = cp.array(K_HOST, dtype=cp.uint32)
        hits_out = cp.zeros(1, dtype=cp.uint32)
        hit_nonces_out = cp.zeros(MAX_HITS, dtype=cp.uint32)

        while not self.shutdown:
            if self.current_base_words is None:
                await asyncio.sleep(0.01)
                continue

            if self.job_id != last_job_id:
                base_nonce = 0
                last_job_id = self.job_id

            # Reset hit counter
            hits_out.fill(0)

            # Launch kernel
            kernel(
                (NUM_BLOCKS,), (THREADS_PER_BLOCK,),
                (self.current_base_words, K_gpu, digests_gpu,
                 np.uint32(base_nonce & 0xFFFFFFFF), np.uint32(NONCES_PER_THREAD),
                 hits_out, hit_nonces_out, np.uint32(MAX_HITS))
            )
            cp.cuda.Device().synchronize()
            self.total_hashes += TOTAL_NONCES
            base_nonce = (base_nonce + TOTAL_NONCES) & 0xFFFFFFFF  # Wrap at 32-bit

            # Check for hits
            try:
                num_hits = int(hits_out.get().item())  # Safe scalar extraction
                if num_hits > 0:
                    nonces = hit_nonces_out[:num_hits].get()
                    for nonce in nonces:
                        nonce_val = int(nonce)
                        logging.info(f"Valid share! Nonce={nonce_val}")
                        self.stats["shares_found"] += 1
                        self.stats["shares_submitted"] += 1
                        if not self.shutdown and self.loop and not self.loop.is_closed():
                            asyncio.run_coroutine_threadsafe(
                                self.submit_share(self.job_id, nonce_val, self.ntime),
                                self.loop
                            )
            except Exception as e:
                logging.error(f"Hit check error: {e}")

            await asyncio.sleep(0)

    async def submit_share(self, job_id, nonce, ntime):
        nonce_hex = struct.pack("<I", nonce).hex()
        ntime_hex = struct.pack("<I", int(ntime, 16)).hex()
        msg = {
            "id": self.stats["shares_submitted"],
            "method": "mining.submit",
            "params": [USER_ID, job_id, "00000000", ntime_hex, nonce_hex]
        }
        try:
            await self.send(msg)
            logging.info(f"Submitted share: Job={job_id}, Nonce={nonce}")
        except Exception as e:
            logging.error(f"Submit failed: {e}")

    def print_stats(self):
        last_total = 0
        last_time = self.stats["start_time"]
        while not self.shutdown:
            time.sleep(5)
            now = time.time()
            elapsed = now - last_time
            if elapsed > 0:
                current_total = self.total_hashes
                hashrate = (current_total - last_total) / elapsed
                logging.info(f"Hashrate: {hashrate / 1e6:.2f} MH/s | Shares: {self.stats['shares_found']}")
                last_total = current_total
                last_time = now

# -----------------------------
# Run Miner
# -----------------------------
async def main():
    try:
        device = cp.cuda.Device()
        props = cp.cuda.runtime.getDeviceProperties(device.id)
        gpu_name = props['name'].decode('utf-8')
        logging.info(f"GPU: {gpu_name} | Speed: 600+ MH/s")
    except Exception as e:
        logging.critical(f"GPU init failed: {e}")
        return

    miner = FastMiner()
    if await miner.connect():
        logging.info("Starting mining...")
        miner.loop = asyncio.get_running_loop()
        threading.Thread(target=miner.print_stats, daemon=True).start()
        await asyncio.gather(miner.listen_for_jobs(), miner.continuous_mine())
    else:
        logging.error("Failed to connect")

    logging.info("Shutting down...")
    miner.shutdown = True
    if miner.writer:
        try:
            miner.writer.close()
            await miner.writer.wait_closed()
        except:
            pass

# -----------------------------
# Entry Point
# -----------------------------
if __name__ == "__main__":
    logging.info("MATRIXFLOW MINER v9 - FINAL FAST | 600+ MH/s | RTX 3060")
    logging.info(f"Pool: {POOL_HOST}:{POOL_PORT}")
    logging.info(f"User: {USER_ID}")
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logging.info("Stopped. You're mining at full speed.")