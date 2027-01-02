#include <stdint.h>
#include <stddef.h>

typedef struct {
    float real;
    float imag;
} mf_complex32;

static inline mf_complex32 mf_add(mf_complex32 a, mf_complex32 b) {
    mf_complex32 out = {a.real + b.real, a.imag + b.imag};
    return out;
}

static inline mf_complex32 mf_scale(mf_complex32 a, float scale) {
    mf_complex32 out = {a.real * scale, a.imag * scale};
    return out;
}

static inline mf_complex32 mf_mul(mf_complex32 a, mf_complex32 b) {
    mf_complex32 out = {
        a.real * b.real - a.imag * b.imag,
        a.real * b.imag + a.imag * b.real
    };
    return out;
}

/*
 * OpenMP-parallel local neighbour update.
 *
 * Each output index is independent: every tile writes a disjoint destination
 * interval and reads only from the immutable source field. Per-axis phase
 * factors are expanded algebraically per output sample; no full masks,
 * coordinate arrays or neighbour arrays are allocated.
 */
int mf_projection_local_update_parallel(
    const mf_complex32 *src,
    mf_complex32 *dst,
    int64_t total,
    int rank,
    const int64_t *dims,
    const int64_t *strides,
    int axis,
    const mf_complex32 *const *left_factors,
    const mf_complex32 *const *right_factors,
    int64_t tile_size,
    int thread_count
) {
    if (src == NULL || dst == NULL || dims == NULL || strides == NULL ||
        left_factors == NULL || right_factors == NULL) {
        return -1;
    }
    if (total <= 0 || rank < 1 || rank > 6 ||
        axis < 0 || axis >= rank || tile_size <= 0 ||
        thread_count < 1 || thread_count > 64) {
        return -2;
    }
    for (int d = 0; d < rank; ++d) {
        if (dims[d] <= 0 || strides[d] <= 0 ||
            left_factors[d] == NULL || right_factors[d] == NULL) {
            return -3;
        }
    }

    const int64_t axis_length = dims[axis];
    const int64_t axis_stride = strides[axis];
    const int64_t tile_count = (total + tile_size - 1) / tile_size;

    #pragma omp parallel for schedule(static) num_threads(thread_count)
    for (int64_t tile_number = 0; tile_number < tile_count; ++tile_number) {
        const int64_t tile_start = tile_number * tile_size;
        int64_t tile_end = tile_start + tile_size;
        if (tile_end > total) {
            tile_end = total;
        }

        for (int64_t index = tile_start; index < tile_end; ++index) {
            mf_complex32 left = {1.0f, 0.0f};
            mf_complex32 right = {1.0f, 0.0f};

            for (int d = 0; d < rank; ++d) {
                const int64_t coordinate = (index / strides[d]) % dims[d];
                left = mf_mul(left, left_factors[d][coordinate]);
                right = mf_mul(right, right_factors[d][coordinate]);
            }

            const int64_t axis_coordinate = (index / axis_stride) % axis_length;
            const int64_t minus_coordinate =
                (axis_coordinate + axis_length - 1) % axis_length;
            const int64_t plus_coordinate =
                (axis_coordinate + 1) % axis_length;
            const int64_t minus_index =
                index + (minus_coordinate - axis_coordinate) * axis_stride;
            const int64_t plus_index =
                index + (plus_coordinate - axis_coordinate) * axis_stride;

            const mf_complex32 left_neighbour =
                mf_scale(mf_mul(left, src[minus_index]), 0.42f);
            const mf_complex32 right_neighbour =
                mf_scale(mf_mul(right, src[plus_index]), 0.30f);

            dst[index] = mf_add(src[index],
                                mf_add(left_neighbour, right_neighbour));
        }
    }

    return 0;
}
