#include <stdint.h>
#include <stddef.h>

#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define MFRC_HAS_TARGET_AVX2 1
#else
#define MFRC_HAS_TARGET_AVX2 0
#endif

/*
 * Portable MatrixFlow signed-INT8 matrix-vector kernel.
 *
 * A is row-major [rows, columns], x is [columns], and y is [rows].
 * Products are widened before multiplication and accumulated in int64_t.
 * This remains the fallback for non-AVX2 CPUs and non-x86 compilers.
 */
int mfrc_int8_matvec(
    const int8_t * restrict matrix,
    const int8_t * restrict vector,
    int32_t rows,
    int32_t columns,
    int64_t * restrict output
) {
    if (matrix == NULL || vector == NULL || output == NULL ||
        rows <= 0 || columns <= 0) {
        return 1;
    }

    for (int32_t row = 0; row < rows; ++row) {
        int64_t accumulator = 0;
        const size_t row_offset = (size_t)row * (size_t)columns;

        for (int32_t column = 0; column < columns; ++column) {
            const int32_t a = (int32_t)matrix[row_offset + (size_t)column];
            const int32_t x = (int32_t)vector[column];
            accumulator += (int64_t)a * (int64_t)x;
        }

        output[row] = accumulator;
    }

    return 0;
}

#if MFRC_HAS_TARGET_AVX2
/*
 * AVX2 implementation. Each 16-byte group is sign-extended to int16,
 * multiplied exactly in int16 (the largest product is 16384), then adjacent
 * products are widened and accumulated in int64 lanes. Scalar tail handling
 * preserves correctness for every column count, including odd dimensions.
 *
 * The per-function target attribute keeps the shared library portable: the
 * file is compiled without global -mavx2, and this path is called only after
 * runtime CPU feature detection.
 */
__attribute__((target("avx2")))
int mfrc_int8_matvec_avx2(
    const int8_t * restrict matrix,
    const int8_t * restrict vector,
    int32_t rows,
    int32_t columns,
    int64_t * restrict output
) {
    if (matrix == NULL || vector == NULL || output == NULL ||
        rows <= 0 || columns <= 0) {
        return 1;
    }

    const __m256i ones = _mm256_set1_epi16(1);

    for (int32_t row = 0; row < rows; ++row) {
        const int8_t *row_matrix =
            matrix + (size_t)row * (size_t)columns;
        int32_t column = 0;
        __m256i accumulator_low = _mm256_setzero_si256();
        __m256i accumulator_high = _mm256_setzero_si256();

        for (; column + 16 <= columns; column += 16) {
            const __m128i matrix_bytes = _mm_loadu_si128(
                (const __m128i *)(const void *)(row_matrix + column)
            );
            const __m128i vector_bytes = _mm_loadu_si128(
                (const __m128i *)(const void *)(vector + column)
            );
            const __m256i matrix_words = _mm256_cvtepi8_epi16(matrix_bytes);
            const __m256i vector_words = _mm256_cvtepi8_epi16(vector_bytes);
            const __m256i products =
                _mm256_mullo_epi16(matrix_words, vector_words);
            const __m256i pair_sums = _mm256_madd_epi16(products, ones);

            const __m128i low_pairs = _mm256_castsi256_si128(pair_sums);
            const __m128i high_pairs = _mm256_extracti128_si256(pair_sums, 1);
            accumulator_low = _mm256_add_epi64(
                accumulator_low, _mm256_cvtepi32_epi64(low_pairs)
            );
            accumulator_high = _mm256_add_epi64(
                accumulator_high, _mm256_cvtepi32_epi64(high_pairs)
            );
        }

        int64_t low_lanes[4];
        int64_t high_lanes[4];
        _mm256_storeu_si256((__m256i *)(void *)low_lanes, accumulator_low);
        _mm256_storeu_si256((__m256i *)(void *)high_lanes, accumulator_high);

        int64_t accumulator =
            low_lanes[0] + low_lanes[1] + low_lanes[2] + low_lanes[3] +
            high_lanes[0] + high_lanes[1] + high_lanes[2] + high_lanes[3];

        for (; column < columns; ++column) {
            accumulator +=
                (int64_t)row_matrix[column] * (int64_t)vector[column];
        }
        output[row] = accumulator;
    }

    return 0;
}
#endif

int mfrc_int8_matvec_avx2_available(void) {
#if MFRC_HAS_TARGET_AVX2
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") ? 1 : 0;
#else
    return 0;
#endif
}

/* Portable runtime-dispatched entry point used by MatrixFlow workers. */
int mfrc_int8_matvec_auto(
    const int8_t * restrict matrix,
    const int8_t * restrict vector,
    int32_t rows,
    int32_t columns,
    int64_t * restrict output
) {
#if MFRC_HAS_TARGET_AVX2
    if (mfrc_int8_matvec_avx2_available()) {
        return mfrc_int8_matvec_avx2(matrix, vector, rows, columns, output);
    }
#endif
    return mfrc_int8_matvec(matrix, vector, rows, columns, output);
}


/* Batched entry point: one shared matrix, many vectors, output [batch, rows]. */
int mfrc_int8_matvec_batch_auto(
    const int8_t * restrict matrix,
    const int8_t * restrict vectors,
    int32_t batch_size,
    int32_t rows,
    int32_t columns,
    int64_t * restrict outputs
) {
    if (matrix == NULL || vectors == NULL || outputs == NULL ||
        batch_size <= 0 || rows <= 0 || columns <= 0) {
        return 1;
    }
    for (int32_t batch = 0; batch < batch_size; ++batch) {
        int status = mfrc_int8_matvec_auto(
            matrix,
            vectors + (size_t)batch * (size_t)columns,
            rows,
            columns,
            outputs + (size_t)batch * (size_t)rows
        );
        if (status != 0) return status;
    }
    return 0;
}
