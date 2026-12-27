#pragma once
#include <cstdint>

// Shared 64-lane 4-bit ALU used by the circuit replication benchmark and the
// packed-FP4 bridge. Each uint64_t is one Boolean wire plane across 64 lanes.
namespace mf_bitplane {
inline void evaluate_alu_planes(const std::uint64_t a[4], const std::uint64_t b[4],
                                std::uint64_t op0, std::uint64_t op1,
                                std::uint64_t output[4], std::uint64_t* carry_out) {
    // Opcode: 00=ADD mod 16, 01=XOR, 10=AND, 11=OR.
    const std::uint64_t select_add = ~op0 & ~op1;
    const std::uint64_t select_xor =  op0 & ~op1;
    const std::uint64_t select_and = ~op0 &  op1;
    const std::uint64_t select_or  =  op0 &  op1;
    std::uint64_t carry = 0;
    for (unsigned bit = 0; bit < 4; ++bit) {
        const std::uint64_t propagate = a[bit] ^ b[bit];
        const std::uint64_t generate = a[bit] & b[bit];
        const std::uint64_t sum = propagate ^ carry;
        carry = generate | (propagate & carry);
        const std::uint64_t or_value = a[bit] | b[bit];
        output[bit] = (sum & select_add) | (propagate & select_xor) |
                      (generate & select_and) | (or_value & select_or);
    }
    if (carry_out != nullptr) *carry_out = carry & select_add;
}
inline void z16_add(const std::uint64_t a[4], const std::uint64_t b[4],
                    std::uint64_t output[4]) {
    std::uint64_t unused = 0;
    evaluate_alu_planes(a, b, 0, 0, output, &unused);
}
inline void gf2_xor(const std::uint64_t a[4], const std::uint64_t b[4],
                    std::uint64_t output[4]) {
    std::uint64_t unused = 0;
    evaluate_alu_planes(a, b, ~std::uint64_t{0}, 0, output, &unused);
}
} // namespace mf_bitplane
