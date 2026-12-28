#include <cstddef>
#include <cstdint>
#include <algorithm>

// Portable C++17 int8 x int8 -> int32 tiled matrix multiplication.
extern "C" void mf_matmul_i8_i32(
    const int8_t* __restrict__ a, const int8_t* __restrict__ b,
    int32_t* __restrict__ c, int m, int n, int k, int tile
) {
    std::fill(c, c + static_cast<std::size_t>(m) * n, 0);
    for (int ii=0; ii<m; ii+=tile) for (int kk=0; kk<k; kk+=tile)
    for (int jj=0; jj<n; jj+=tile) {
        const int ie=std::min(ii+tile,m), ke=std::min(kk+tile,k), je=std::min(jj+tile,n);
        for (int i=ii; i<ie; ++i) for (int p=kk; p<ke; ++p) {
            const int32_t av=a[i*k+p]; const int8_t* bp=b+p*n; int32_t* cp=c+i*n;
            for (int j=jj; j<je; ++j) cp[j]+=av*static_cast<int32_t>(bp[j]);
        }
    }
}

// Signed two's-complement FP4 decoder: low nibble first, range -8..7.
static inline int32_t unpack_s4(const uint8_t* packed, int index) {
    const uint8_t byte=packed[index>>1];
    const int32_t nibble=(index&1)?(byte>>4):(byte&0x0f);
    return (nibble&0x08)?nibble-16:nibble;
}

// Packed row-major FP4 x FP4 -> int32; two values per byte.
extern "C" void mf_matmul_i4_packed_i32(
    const uint8_t* __restrict__ a, const uint8_t* __restrict__ b,
    int32_t* __restrict__ c, int m, int n, int k, int tile
) {
    const int as=(k+1)/2, bs=(n+1)/2;
    // Decode active A/B tiles into bounded scratch and reuse decoded values.
    int8_t a_tile[64*64];
    int8_t b_tile[64*64];
    std::fill(c,c+static_cast<std::size_t>(m)*n,0);
    for(int ii=0;ii<m;ii+=tile) {
        const int im=std::min(tile,m-ii);
        for(int kk=0;kk<k;kk+=tile) {
            const int km=std::min(tile,k-kk);
            for(int i=0;i<im;++i) {
                const uint8_t* ap=a+(ii+i)*as;
                for(int p=0;p<km;++p)
                    a_tile[i*tile+p]=static_cast<int8_t>(unpack_s4(ap,kk+p));
            }
            for(int jj=0;jj<n;jj+=tile) {
                const int jn=std::min(tile,n-jj);
                for(int p=0;p<km;++p) {
                    const uint8_t* bp=b+(kk+p)*bs;
                    for(int j=0;j<jn;++j)
                        b_tile[p*tile+j]=static_cast<int8_t>(unpack_s4(bp,jj+j));
                }
                for(int i=0;i<im;++i) {
                    int32_t* cp=c+(ii+i)*n+jj;
                    for(int p=0;p<km;++p) {
                        const int32_t av=a_tile[i*tile+p];
                        const int8_t* bp=b_tile+p*tile;
                        for(int j=0;j<jn;++j) cp[j]+=av*static_cast<int32_t>(bp[j]);
                    }
                }
            }
        }
    }
}


// Four-dimensional tiled FP4 layout:
// A blocks are [block_m, block_k, local_m, local_k].
// B blocks are [block_k, block_n, local_k, local_n].
// Each local tile is contiguous and stores two signed FP4 values per byte.
extern "C" void mf_matmul_i4_lattice4d_i32(
    const uint8_t* __restrict__ a,
    const uint8_t* __restrict__ b,
    int32_t* __restrict__ c,
    int m, int n, int k, int tile
) {
    const int num_m = m / tile;
    const int num_k = k / tile;
    const int num_n = n / tile;
    const int bytes_per_tile = (tile * tile) / 2;
    int8_t a_tile[64 * 64];
    int8_t b_tile[64 * 64];
    std::fill(c, c + static_cast<std::size_t>(m) * n, 0);

    for (int bm = 0; bm < num_m; ++bm) {
        for (int bk = 0; bk < num_k; ++bk) {
            const uint8_t* a_block = a + (bm * num_k + bk) * bytes_per_tile;
            for (int i = 0; i < tile; ++i) {
                for (int p = 0; p < tile; ++p) {
                    a_tile[i * tile + p] =
                        static_cast<int8_t>(unpack_s4(a_block, i * tile + p));
                }
            }
            for (int bn = 0; bn < num_n; ++bn) {
                const uint8_t* b_block = b + (bk * num_n + bn) * bytes_per_tile;
                for (int p = 0; p < tile; ++p) {
                    for (int j = 0; j < tile; ++j) {
                        b_tile[p * tile + j] =
                            static_cast<int8_t>(unpack_s4(b_block, p * tile + j));
                    }
                }
                for (int i = 0; i < tile; ++i) {
                    int32_t* out = c + (bm * tile + i) * n + bn * tile;
                    for (int p = 0; p < tile; ++p) {
                        const int32_t av = a_tile[i * tile + p];
                        const int8_t* bp = b_tile + p * tile;
                        for (int j = 0; j < tile; ++j) {
                            out[j] += av * static_cast<int32_t>(bp[j]);
                        }
                    }
                }
            }
        }
    }
}
