#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace matrixflow {
using FieldTable = std::array<std::array<std::uint8_t, 16>, 16>;
static std::uint8_t gf16_mul(std::uint8_t a, std::uint8_t b) {
    std::uint8_t out = 0;
    for (int i = 0; i < 4; ++i) {
        if (b & 1u) out ^= a;
        b >>= 1u;
        a = static_cast<std::uint8_t>(a << 1u);
        if (a & 0x10u) a ^= 0x13u;
    }
    return static_cast<std::uint8_t>(out & 0x0fu);
}
static FieldTable make_field_table() {
    FieldTable t{};
    for (int a = 0; a < 16; ++a)
        for (int b = 0; b < 16; ++b)
            t[a][b] = gf16_mul(static_cast<std::uint8_t>(a), static_cast<std::uint8_t>(b));
    return t;
}
static std::uint8_t sbox(std::uint8_t x, const FieldTable& mul) {
    std::uint8_t inverse = 0;
    if (x != 0) {
        for (std::uint8_t y = 1; y < 16; ++y)
            if (mul[x][y] == 1) { inverse = y; break; }
    }
    return static_cast<std::uint8_t>((((inverse << 1u) | (inverse >> 3u)) ^ 9u) & 15u);
}
static std::size_t index4(int a, int b, int c, int d, const std::array<int,4>& dims) {
    return ((static_cast<std::size_t>(a) * dims[1] + b) * dims[2] + c) * dims[3] + d;
}
static std::vector<std::uint8_t> step(const std::vector<std::uint8_t>& state,
                                      const std::vector<std::uint8_t>& input, int side,
                                      const FieldTable& mul) {
    const std::array<int,4> dims{2*side, 2*side, 4*side, 4*side};
    const std::size_t count = static_cast<std::size_t>(dims[0])*dims[1]*dims[2]*dims[3];
    if (state.size() != count || input.size() != count) throw std::invalid_argument("bad lattice size");
    std::vector<std::uint8_t> next(count);
    for (int a=0; a<dims[0]; ++a) for (int b=0; b<dims[1]; ++b)
    for (int c=0; c<dims[2]; ++c) for (int d=0; d<dims[3]; ++d) {
        const std::size_t here=index4(a,b,c,d,dims);
        const int tile[4]={a/2,b/2,c/4,d/4};
        const int neighbours[8][4]={{a-1,b,c,d},{a+1,b,c,d},{a,b-1,c,d},{a,b+1,c,d},
                                    {a,b,c-1,d},{a,b,c+1,d},{a,b,c,d-1},{a,b,c,d+1}};
        std::uint8_t value=static_cast<std::uint8_t>(state[here]^input[here]);
        for (int dir=0; dir<8; ++dir) {
            int p[4];
            for (int axis=0; axis<4; ++axis) p[axis]=(neighbours[dir][axis]+dims[axis])%dims[axis];
            const auto neighbour=state[index4(p[0],p[1],p[2],p[3],dims)];
            const int coefficient=1+((3*tile[0]+5*tile[1]+7*tile[2]+11*tile[3]+2*dir)%15);
            value ^= mul[coefficient][neighbour];
        }
        next[here]=sbox(value,mul);
    }
    return next;
}
static std::uint64_t fnv1a(const std::vector<std::uint8_t>& data) {
    std::uint64_t h=14695981039346656037ull;
    for (auto x:data) { h ^= x; h *= 1099511628211ull; }
    return h;
}
} // namespace matrixflow

int main() {
    constexpr int side=2;
    const std::array<int,4> dims{4,4,8,8};
    const std::size_t count=1024;
    std::uint32_t seed=0x4d463432u;
    std::vector<std::uint8_t> state(count), input(count);
    for (std::size_t i=0; i<count; ++i) {
        seed=seed*1664525u+1013904223u; state[i]=static_cast<std::uint8_t>((seed>>24u)&15u);
        seed=seed*1664525u+1013904223u; input[i]=static_cast<std::uint8_t>((seed>>24u)&15u);
    }
    const auto mul=matrixflow::make_field_table();
    for (int iteration=0; iteration<2; ++iteration) state=matrixflow::step(state,input,side,mul);
    const auto digest=matrixflow::fnv1a(state);
    std::cout << "weighted_4d_portable_v1 fnv1a=" << std::hex << digest << std::dec
              << " nodes=" << state.size() << " status="
              << (digest==0xace7a9de38afceacull ? "PASS" : "FAIL") << "\n";
    return digest==0xace7a9de38afceacull ? 0 : 1;
}