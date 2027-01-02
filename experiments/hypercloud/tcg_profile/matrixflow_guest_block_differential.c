#define _POSIX_C_SOURCE 200809L
#define main matrixflow_adapter_standalone_main
#include "../../../emulator_overlay/matrixflow_tcg_fp4_adapter.c"
#undef main

static uint64_t next_value(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(2685821657736338717);
}

static void constant_word(uint64_t values[LANES], uint64_t value) {
    for (unsigned i = 0; i < LANES; ++i) values[i] = value;
}

static void apply(mf_opcode op, const mf_word64 *a, const mf_word64 *b,
                  unsigned imm, mf_word64 *out) {
    eval64(op, a, b, imm, out);
}

int main(int argc, char **argv) {
    unsigned iterations = 2000;
    if (argc == 3 && strcmp(argv[1], "--iterations") == 0)
        iterations = (unsigned)strtoul(argv[2], NULL, 10);
    else if (argc != 1) return 2;
    if (iterations == 0 || iterations > 100000) return 2;

    if (!check_luts() || !check_ops(1)) return 1;

    uint64_t seed = UINT64_C(0x91e10da5c79e7b1d);
    uint64_t in0[LANES], in2[LANES], inw0[LANES];
    uint64_t out0[LANES], out1[LANES], out3[LANES];
    uint64_t ref0[LANES], ref1[LANES], ref3[LANES];
    uint64_t mask8[LANES], seventeen[LANES];
    mf_word64 x0, x2, w0, mask, add17, t0, t1, t2, t3;
    constant_word(mask8, UINT64_C(0xff));
    constant_word(seventeen, UINT64_C(17));
    pack64(&mask, mask8);
    pack64(&add17, seventeen);

    for (unsigned iteration = 0; iteration < iterations; ++iteration) {
        for (unsigned lane = 0; lane < LANES; ++lane) {
            in0[lane] = next_value(&seed);
            in2[lane] = next_value(&seed);
            inw0[lane] = next_value(&seed);
            ref0[lane] = in0[lane];
            ref1[lane] = (uint32_t)inw0[lane] & UINT64_C(0xff);
            ref1[lane] = (ref1[lane] + 17u) & UINT64_C(0xff);
            ref0[lane] ^= ref0[lane] << 13;
            ref0[lane] ^= ref0[lane] >> 7;
            ref0[lane] ^= ref0[lane] << 17;
            ref3[lane] = ref0[lane] ^ in2[lane];
        }
        pack64(&x0, in0);
        pack64(&x2, in2);
        pack64(&w0, inw0);

        apply(MF_SHL, &x0, &x0, 13, &t0);
        apply(MF_XOR, &x0, &t0, 0, &t1);
        apply(MF_SHR, &t1, &t1, 7, &t0);
        apply(MF_XOR, &t1, &t0, 0, &t2);
        apply(MF_SHL, &t2, &t2, 17, &t0);
        apply(MF_XOR, &t2, &t0, 0, &x0);

        apply(MF_AND, &w0, &mask, 0, &t1);
        apply(MF_ADD, &t1, &add17, 0, &t2);
        apply(MF_AND, &t2, &mask, 0, &t1);
        apply(MF_XOR, &x0, &x2, 0, &t3);

        unpack64(&x0, out0);
        unpack64(&t1, out1);
        unpack64(&t3, out3);
        for (unsigned lane = 0; lane < LANES; ++lane) {
            if (out0[lane] != ref0[lane] || out1[lane] != ref1[lane] ||
                out3[lane] != ref3[lane]) {
                fprintf(stderr,
                    "DIFF_FAIL iteration=%u lane=%u x0=%016" PRIx64
                    "/%016" PRIx64 " x1=%016" PRIx64 "/%016" PRIx64
                    " x3=%016" PRIx64 "/%016" PRIx64 "\n",
                    iteration, lane, out0[lane], ref0[lane], out1[lane],
                    ref1[lane], out3[lane], ref3[lane]);
                return 1;
            }
        }
    }
    printf("{\"type\":\"matrixflow_guest_block_differential\","
           "\"guest_isa\":\"AArch64-and-x86-64-common-integer-semantics\","
           "\"block\":\"xorshift64-plus-index-mix-arithmetic-subgraph\","
           "\"operations\":[\"SHL13\",\"XOR\",\"SHR7\",\"AND255\","
           "\"ADD17\",\"SHL17\"],\"iterations\":%u,"
           "\"lanes_per_iteration\":64,\"architectural_outputs\":[\"x0\",\"x1\",\"x3\"],"
           "\"status\":\"PASS\",\"execution\":\"MatrixFlow FP4 LUT2 bit-sliced software\"}\n",
           iterations);
    return 0;
}
