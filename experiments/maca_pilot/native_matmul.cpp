#include <cstdint>
#include <algorithm>

// Portable C++17 int8 x int8 -> int32 tiled matrix multiplication.
// The source is fixed and reviewed; only the bounded tile size is varied.
extern "C" void mf_matmul_i8_i32(
    const int8_t* __restrict__ a,
    const int8_t* __restrict__ b,
    int32_t* __restrict__ c,
    int m, int n, int k, int tile
) {
    std::fill(c, c + static_cast<size_t>(m) * n, 0);
    for (int ii = 0; ii < m; ii += tile) {
        const int i_end = std::min(ii + tile, m);
        for (int kk = 0; kk < k; kk += tile) {
            const int k_end = std::min(kk + tile, k);
            for (int jj = 0; jj < n; jj += tile) {
                const int j_end = std::min(jj + tile, n);
                for (int i = ii; i < i_end; ++i) {
                    for (int p = kk; p < k_end; ++p) {
                        const int32_t av = static_cast<int32_t>(a[i * k + p]);
                        const int8_t* bp = b + p * n;
                        int32_t* cp = c + i * n;
                        for (int j = jj; j < j_end; ++j) {
                            cp[j] += av * static_cast<int32_t>(bp[j]);
                        }
                    }
                }
            }
        }
    }
}
