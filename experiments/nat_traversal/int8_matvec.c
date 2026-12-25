#include <stdint.h>
#include <stddef.h>

/*
 * MatrixFlow signed-INT8 matrix-vector kernel.
 *
 * A is row-major [rows, columns], x is [columns], and y is [rows].
 * Products are widened before multiplication and accumulated in int64_t.
 * The kernel is deliberately single-threaded: the eight independent
 * MatrixFlow worker processes provide the outer parallelism.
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
