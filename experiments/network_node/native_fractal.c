#include <stdint.h>
#include <stddef.h>

/*
 * Portable double-precision Mandelbrot tile kernel.
 * The build disables fast-math and FP contraction to preserve Python's
 * scalar binary64 evaluation order for exact byte-for-byte comparison.
 */
int mf_mandelbrot_tile(
    int x0, int y0, int width, int height,
    int image_width, int image_height, int max_iter,
    uint8_t *output, size_t output_capacity
) {
    if (output == NULL || width <= 0 || height <= 0 ||
        image_width <= 0 || image_height <= 0 ||
        max_iter < 1 || max_iter > 254 ||
        (size_t)width * (size_t)height > output_capacity ||
        x0 < 0 || y0 < 0 ||
        x0 + width > image_width || y0 + height > image_height) {
        return -1;
    }

    size_t index = 0;
    const int y_denominator = image_height > 1 ? image_height - 1 : 1;
    const int x_denominator = image_width > 1 ? image_width - 1 : 1;

    for (int local_y = 0; local_y < height; ++local_y) {
        const int y = y0 + local_y;
        const double cy = -1.25 +
            ((double)y / (double)y_denominator) * 2.5;

        for (int local_x = 0; local_x < width; ++local_x) {
            const int x = x0 + local_x;
            const double cx = -2.25 +
                ((double)x / (double)x_denominator) * 3.0;
            double zx = 0.0;
            double zy = 0.0;
            int iteration = 0;

            while (iteration < max_iter && zx * zx + zy * zy <= 4.0) {
                const double zx_new = zx * zx - zy * zy + cx;
                zy = 2.0 * zx * zy + cy;
                zx = zx_new;
                ++iteration;
            }

            output[index++] = (uint8_t)(iteration == max_iter ? 255 : iteration);
        }
    }
    return 0;
}

