# matrixflow_miner_safe.py
import cupy as cp
import numpy as np
import time

# -----------------------------
# CONFIG
# -----------------------------
NUM_BLOCKS = 64
THREADS_PER_BLOCK = 256
NONCES_PER_THREAD = 4096  # keep small enough for GPU registers
TOTAL_NONCES = NUM_BLOCKS * THREADS_PER_BLOCK * NONCES_PER_THREAD
DURATION = 20.0

# Base header (80 bytes)
BASE_HEADER_HEX = (
    "01000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "3ba3edfd7a7b12b27ac72c3e67768f617fc81bc3888a51323a9fb8aa4b1e587a"
    "29ab5f49"
    "ffff001d"
)
BASE_HEADER = bytes.fromhex(BASE_HEADER_HEX)

# SHA-256 constants
K_HOST = np.array([
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
], dtype=np.uint32)

# -----------------------------
# Convert header to 16 words
# -----------------------------
def header_to_words(header_bytes):
    arr = np.zeros(16, dtype=np.uint32)
    for i in range(16):
        idx = i*4
        arr[i] = (header_bytes[idx]<<24)|(header_bytes[idx+1]<<16)|(header_bytes[idx+2]<<8)|header_bytes[idx+3]
    return arr

# -----------------------------
# CUDA kernel
# -----------------------------
cuda_src = r'''
extern "C" {
__device__ inline unsigned int rotr(unsigned int x, int n){
    return (x>>n)|(x<<(32-n));
}

__global__ void sha256_fp4_safe(
    const unsigned int* base_words,
    const unsigned int* K,
    unsigned int* digests,
    unsigned int base_nonce,
    int nonces_per_thread,
    unsigned long total_out_size
){
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int global_thread = bid*blockDim.x + tid;

    unsigned int W[64];
    unsigned int a0=0x6a09e667u,b0=0xbb67ae85u,c0=0x3c6ef372u,d0=0xa54ff53au;
    unsigned int e0=0x510e527fu,f0=0x9b05688cu,g0=0x1f83d9abu,h0=0x5be0cd19u;

    #pragma unroll
    for(int pulse_idx=0;pulse_idx<nonces_per_thread;pulse_idx++){
        unsigned int nonce = (base_nonce + global_thread*nonces_per_thread + pulse_idx) & 0xFFFFFFFFu;

        #pragma unroll
        for(int t=0;t<16;t++) W[t]=base_words[t];
        W[15] = (W[15]&0xFFFFFF00u) | (nonce & 0xFFu);

        #pragma unroll
        for(int t=16;t<64;t++){
            unsigned int s0=rotr(W[t-15],7)^rotr(W[t-15],18)^(W[t-15]>>3);
            unsigned int s1=rotr(W[t-2],17)^rotr(W[t-2],19)^(W[t-2]>>10);
            W[t] = W[t-16]+s0+s1+W[t-7];
        }

        unsigned int a=a0,b=b0,c=c0,d=d0,e=e0,f=f0,g=g0,h=h0;

        #pragma unroll
        for(int t=0;t<64;t++){
            unsigned int S1=rotr(e,6)^rotr(e,11)^rotr(e,25);
            unsigned int ch=(e&f)^((~e)&g);
            unsigned int T1=h + S1 + ch + K[t] + W[t];
            unsigned int S0=rotr(a,2)^rotr(a,13)^rotr(a,22);
            unsigned int maj=(a&b)^(a&c)^(b&c);
            unsigned int T2=S0 + maj;
            unsigned int new_h=g; g=f; f=e; e=d+T1; d=c; c=b; b=a; a=T1+T2; h=new_h;
        }

        unsigned long out_base=(unsigned long)(global_thread*nonces_per_thread + pulse_idx)*8UL;
        if(out_base+7<total_out_size){
            digests[out_base+0]=a0+a; digests[out_base+1]=b0+b;
            digests[out_base+2]=c0+c; digests[out_base+3]=d0+d;
            digests[out_base+4]=e0+e; digests[out_base+5]=f0+f;
            digests[out_base+6]=g0+g; digests[out_base+7]=h0+h;
        }
    }
}}
'''

module = cp.RawModule(code=cuda_src, options=('--std=c++11',), name_expressions=['sha256_fp4_safe'])
kernel = module.get_function('sha256_fp4_safe')

# -----------------------------
# Host driver
# -----------------------------
def run_safe_gpu_miner(duration=DURATION):
    print("🎮 GPU Check:", cp.cuda.runtime.getDeviceCount(), "device(s) active")
    
    base_words_gpu = cp.array(header_to_words(BASE_HEADER), dtype=cp.uint32)
    K_gpu = cp.array(K_HOST, dtype=cp.uint32)
    digests_gpu = cp.zeros((TOTAL_NONCES*8,), dtype=cp.uint32)

    base_nonce = 0
    total_hashes = 0
    start_time = time.time()

    while time.time()-start_time < duration:
        kernel(
            (NUM_BLOCKS,), (THREADS_PER_BLOCK,),
            (base_words_gpu, K_gpu, digests_gpu, np.uint32(base_nonce & 0xFFFFFFFF),
             np.uint32(NONCES_PER_THREAD), np.uint64(digests_gpu.size))
        )
        cp.cuda.Device().synchronize()
        base_nonce += TOTAL_NONCES
        total_hashes += TOTAL_NONCES

        elapsed = time.time()-start_time
        speed = total_hashes / elapsed / 1e6
        print(f"⚡ Raw pulses/sec: {total_hashes/elapsed:,.0f}  •  Equivalent MH/s: {speed:.2f}")

    print("\n⏹️ Done")
    print(f"📊 Final MH/s: {total_hashes/elapsed/1e6:.2f}")

if __name__=="__main__":
    run_safe_gpu_miner()
