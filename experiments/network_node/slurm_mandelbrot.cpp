#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static inline void pixel(int x, int y, int width, int height, int max_iter,
                         unsigned char &r, unsigned char &g, unsigned char &b) {
    const double cr = (static_cast<double>(x) / (width - 1)) * 3.5 - 2.5;
    const double ci = (static_cast<double>(y) / (height - 1)) * 2.0 - 1.0;
    double zr = 0.0, zi = 0.0;
    int iter = 0;
    while (zr*zr + zi*zi <= 4.0 && iter < max_iter) {
        const double next_r = zr*zr - zi*zi + cr;
        zi = 2.0*zr*zi + ci;
        zr = next_r;
        ++iter;
    }
    if (iter == max_iter) { r = g = b = 0; return; }
    const double t = static_cast<double>(iter) / max_iter;
    r = static_cast<unsigned char>(std::clamp(9.0*(1.0-t)*t*t*t*255.0, 0.0, 255.0));
    g = static_cast<unsigned char>(std::clamp(15.0*(1.0-t)*(1.0-t)*t*t*255.0, 0.0, 255.0));
    b = static_cast<unsigned char>(std::clamp(8.5*(1.0-t)*(1.0-t)*(1.0-t)*t*255.0, 0.0, 255.0));
}
int main(int argc, char **argv) {
    if (argc != 4) return 2;
    const int width = std::atoi(argv[1]);
    const int height = std::atoi(argv[2]);
    const int max_iter = std::atoi(argv[3]);
    const int tasks = std::getenv("SLURM_NTASKS") ? std::atoi(std::getenv("SLURM_NTASKS")) : 1;
    const int rank = std::getenv("SLURM_PROCID") ? std::atoi(std::getenv("SLURM_PROCID")) : 0;
    if (width < 16 || height < 16 || width > 2048 || height > 2048 ||
        max_iter < 16 || max_iter > 10000 || tasks < 1 || rank < 0 || rank >= tasks) return 3;
    for (int y = rank; y < height; y += tasks) {
        std::string hex;
        hex.reserve(static_cast<std::size_t>(width) * 6);
        static const char digits[] = "0123456789abcdef";
        for (int x = 0; x < width; ++x) {
            unsigned char r, g, b;
            pixel(x, y, width, height, max_iter, r, g, b);
            const unsigned char channels[3] = {r, g, b};
            for (unsigned char v : channels) {
                hex.push_back(digits[v >> 4]);
                hex.push_back(digits[v & 15]);
            }
        }
        std::printf("ROW %d %s\n", y, hex.c_str());
    }
    return 0;
}
