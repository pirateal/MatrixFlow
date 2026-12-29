#include <stddef.h>
#include <stdint.h>

/*
 * MatrixFlow Mandelbrot v1.
 * Coordinate mapping and binary64 evaluation order match the previous
 * distributed 7680x4320 grayscale renderer.
 */
int mf_render_mandelbrot(
    uint8_t *output,
    size_t output_capacity,
    int width,
    int height,
    int max_iter
) {
    if (output == NULL || width < 1 || height < 1 ||
        width > 8192 || height > 8192 ||
        max_iter < 1 || max_iter > 254 ||
        (size_t)width * (size_t)height > output_capacity) {
        return -1;
    }

    size_t index = 0;
    const int x_denominator = width > 1 ? width - 1 : 1;
    const int y_denominator = height > 1 ? height - 1 : 1;

    for (int y = 0; y < height; ++y) {
        const double cy = -1.25 +
            ((double)y / (double)y_denominator) * 2.5;
        for (int x = 0; x < width; ++x) {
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
