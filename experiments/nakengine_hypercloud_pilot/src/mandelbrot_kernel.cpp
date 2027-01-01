#include <cstdint>

extern "C" int nakengine_mandelbrot_tile(
    int full_width, int full_height, int x0, int y0,
    int width, int height, int max_iter,
    std::uint8_t* pixels, std::uint64_t* pixel_iterations) {
    if (pixels == nullptr || pixel_iterations == nullptr ||
        full_width < 1 || full_width > 2048 ||
        full_height < 1 || full_height > 2048 ||
        x0 < 0 || y0 < 0 || width < 1 || width > 256 ||
        height < 1 || height > 256 || max_iter < 1 || max_iter > 1000 ||
        x0 + width > full_width || y0 + height > full_height) {
        return 1;
    }

    std::uint64_t total = 0;
    for (int y = y0; y < y0 + height; ++y) {
        const double cy =
            (static_cast<double>(y) - static_cast<double>(full_height) / 2.0) *
            3.0 / static_cast<double>(full_height);
        for (int x = x0; x < x0 + width; ++x) {
            const double cx =
                (static_cast<double>(x) - static_cast<double>(full_width) / 2.0) *
                3.5 / static_cast<double>(full_width);
            double zx = 0.0;
            double zy = 0.0;
            int k = 0;
            while (zx * zx + zy * zy <= 4.0 && k < max_iter) {
                const double old_zx = zx;
                zx = zx * zx - zy * zy + cx;
                zy = 2.0 * old_zx * zy + cy;
                ++k;
            }
            pixels[(y - y0) * width + (x - x0)] =
                static_cast<std::uint8_t>(k & 255);
            total += static_cast<std::uint64_t>(k);
        }
    }
    *pixel_iterations = total;
    return 0;
}
