#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define LANES 64u
#define CYCLES 257u

typedef struct { uint8_t truth; } lut2;
typedef struct { uint64_t q; uint8_t ce; uint8_t sync_reset; uint8_t reset_value; } dff64;

static inline uint64_t lut_eval(lut2 l, uint64_t a, uint64_t b) {
    uint64_t out = 0;
    for (unsigned k = 0; k < 4; ++k) {
        uint64_t term = ((k & 2u) ? a : ~a) & ((k & 1u) ? b : ~b);
        if ((l.truth >> k) & 1u) out |= term;
    }
    return out;
}
static inline void dff_tick(dff64 *r, uint64_t d) {
    if (r->sync_reset) r->q = r->reset_value ? UINT64_MAX : 0;
    else if (r->ce) r->q = d;
}
static int test_all_luts(void) {
    for (unsigned truth = 0; truth < 16; ++truth) {
        lut2 l = {(uint8_t)truth};
        for (unsigned a = 0; a < 2; ++a) for (unsigned b = 0; b < 2; ++b) {
            unsigned index = (a << 1) | b;
            unsigned got = (unsigned)(lut_eval(l, a ? UINT64_MAX : 0, b ? UINT64_MAX : 0) & 1u);
            if (got != ((truth >> index) & 1u)) return 0;
        }
    }
    return 1;
}
static int test_counter(void) {
    const lut2 NOT_A = {0x3}, XOR = {0x6}, AND = {0x8};
    dff64 r[4] = {{0,1,0,0},{0,1,0,0},{0,1,0,0},{0,1,0,0}};
    uint64_t ref[LANES] = {0};
    for (unsigned cycle = 0; cycle < CYCLES; ++cycle) {
        for (unsigned bit = 0; bit < 4; ++bit) {
            r[bit].sync_reset = (cycle == 73u);
            r[bit].ce = !(cycle >= 74u && cycle < 79u);
        }
        /* Combinational next-state is computed entirely from the old Q snapshot. */
        uint64_t q0 = r[0].q, q1 = r[1].q, q2 = r[2].q, q3 = r[3].q;
        uint64_t c2 = lut_eval(AND, q0, q1), c3 = lut_eval(AND, c2, q2);
        uint64_t d[4] = {
            lut_eval(NOT_A, q0, 0),
            lut_eval(XOR, q1, q0),
            lut_eval(XOR, q2, c2),
            lut_eval(XOR, q3, c3)
        };
        for (unsigned bit = 0; bit < 4; ++bit) dff_tick(&r[bit], d[bit]);
        for (unsigned lane = 0; lane < LANES; ++lane) {
            if (cycle == 73u) ref[lane] = 0;
            else if (cycle < 74u || cycle >= 79u) ref[lane] = (ref[lane] + 1u) & 15u;
        }
        for (unsigned lane = 0; lane < LANES; ++lane) {
            unsigned got = 0;
            for (unsigned bit = 0; bit < 4; ++bit)
                if ((r[bit].q >> lane) & 1u) got |= 1u << bit;
            if (got != ref[lane]) {
                fprintf(stderr, "counter mismatch cycle=%u lane=%u got=%u expected=%" PRIu64 "\n",
                        cycle, lane, got, ref[lane]);
                return 0;
            }
        }
    }
    return 1;
}
static int test_shift_and_lfsr(void) {
    const lut2 ID_A = {0xC}, XOR = {0x6};
    uint64_t shift[4] = {0}, lfsr[4] = {0};
    uint64_t shift_ref[LANES] = {0}, lfsr_ref[LANES] = {0};
    for (unsigned lane = 0; lane < LANES; ++lane) {
        shift_ref[lane] = lane & 15u;
        lfsr_ref[lane] = (lane + 1u) & 15u;
    }
    for (unsigned bit = 0; bit < 4; ++bit) for (unsigned lane = 0; lane < LANES; ++lane) {
        if ((shift_ref[lane] >> bit) & 1u) shift[bit] |= UINT64_C(1) << lane;
        if ((lfsr_ref[lane] >> bit) & 1u) lfsr[bit] |= UINT64_C(1) << lane;
    }
    for (unsigned cycle = 0; cycle < CYCLES; ++cycle) {
        uint64_t ns[4], nl[4];
        ns[0] = 0;
        ns[1] = lut_eval(ID_A, shift[0], 0);
        ns[2] = lut_eval(ID_A, shift[1], 0);
        ns[3] = lut_eval(ID_A, shift[2], 0);
        nl[0] = lut_eval(XOR, lfsr[3], lfsr[2]);
        nl[1] = lut_eval(ID_A, lfsr[0], 0);
        nl[2] = lut_eval(ID_A, lfsr[1], 0);
        nl[3] = lut_eval(ID_A, lfsr[2], 0);
        memcpy(shift, ns, sizeof shift);
        memcpy(lfsr, nl, sizeof lfsr);
        for (unsigned lane = 0; lane < LANES; ++lane) {
            unsigned s = shift_ref[lane], f = lfsr_ref[lane];
            shift_ref[lane] = (s << 1) & 15u;
            lfsr_ref[lane] = ((f << 1) & 15u) | (((f >> 3) ^ (f >> 2)) & 1u);
            unsigned gs = 0, gf = 0;
            for (unsigned bit = 0; bit < 4; ++bit) {
                if ((shift[bit] >> lane) & 1u) gs |= 1u << bit;
                if ((lfsr[bit] >> lane) & 1u) gf |= 1u << bit;
            }
            if (gs != shift_ref[lane] || gf != lfsr_ref[lane]) return 0;
        }
    }
    return 1;
}
int main(void) {
    if (!test_all_luts()) { puts("FAIL: LUT truth tables"); return 1; }
    if (!test_counter()) { puts("FAIL: 4-bit counter / CE / synchronous reset"); return 1; }
    if (!test_shift_and_lfsr()) { puts("FAIL: shift register / LFSR"); return 1; }
    puts("{\"status\":\"PASS\",\"lut_truth_tables\":16,\"register_lanes\":64,\"counter_cycles\":257,\"sequential_tests\":[\"4-bit counter\",\"clock enable\",\"synchronous reset\",\"shift register\",\"4-bit LFSR\"]}");
    return 0;
}