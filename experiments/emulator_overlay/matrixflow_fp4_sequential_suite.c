#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint8_t lut2(uint8_t truth, uint8_t a, uint8_t b) {
    return (uint8_t)((truth >> ((a & 1u) | ((b & 1u) << 1))) & 1u);
}

/* Edge-triggered bank: compute every D input before committing any Q. */
static void dff_bank(uint8_t *q, const uint8_t *d, const uint8_t *enable,
                     const uint8_t *reset_value, unsigned n, uint8_t reset) {
    uint8_t next[16];
    if (n > sizeof next) return;
    for (unsigned i = 0; i < n; ++i)
        next[i] = reset ? reset_value[i] : (enable[i] ? d[i] : q[i]);
    memcpy(q, next, n);
}

static int test_all_luts(void) {
    for (unsigned t = 0; t < 16; ++t)
        for (unsigned b = 0; b < 2; ++b)
            for (unsigned a = 0; a < 2; ++a)
                if (lut2((uint8_t)t, (uint8_t)a, (uint8_t)b) != ((t >> (a | (b << 1))) & 1u))
                    return 0;
    return 1;
}

static int test_shift_register(void) {
    uint8_t q[4] = {1, 0, 1, 1};
    const uint8_t enable[4] = {1, 1, 1, 1};
    const uint8_t reset_value[4] = {0, 0, 0, 0};
    for (unsigned edge = 0; edge < 4; ++edge) {
        uint8_t d[4] = {0, q[0], q[1], q[2]};
        dff_bank(q, d, enable, reset_value, 4, 0);
    }
    if (q[0] || q[1] || q[2] || q[3]) return 0;
    for (unsigned edge = 0; edge < 4; ++edge) {
        uint8_t d[4] = {(uint8_t)(edge == 0), q[0], q[1], q[2]};
        dff_bank(q, d, enable, reset_value, 4, 0);
    }
    return q[0] == 0 && q[1] == 0 && q[2] == 0 && q[3] == 1;
}

static int test_lfsr(void) {
    uint8_t state = 1;
    unsigned seen = 0;
    for (unsigned i = 0; i < 15; ++i) {
        if (state == 0 || (seen & (1u << state))) return 0;
        seen |= 1u << state;
        uint8_t feedback = lut2(0x6, (uint8_t)((state >> 3) & 1u), (uint8_t)((state >> 2) & 1u));
        state = (uint8_t)(((state << 1) & 15u) | feedback);
    }
    return state == 1 && seen == 0xfffeu;
}

/* Exhaustive 4-bit ALU using two-input LUTs for add/sub/XOR/AND/OR. */
static int test_alu(void) {
    for (unsigned a = 0; a < 16; ++a) for (unsigned b = 0; b < 16; ++b) {
        unsigned carry = 0, sum = 0;
        for (unsigned bit = 0; bit < 4; ++bit) {
            unsigned x = (a >> bit) & 1u, y = (b >> bit) & 1u;
            unsigned xy = lut2(0x6, (uint8_t)x, (uint8_t)y);
            unsigned s = lut2(0x6, (uint8_t)xy, (uint8_t)carry);
            unsigned c1 = lut2(0x8, (uint8_t)x, (uint8_t)y);
            unsigned c2 = lut2(0x8, (uint8_t)xy, (uint8_t)carry);
            carry = c1 | c2;
            sum |= s << bit;
        }
        if (sum != ((a + b) & 15u)) return 0;
        unsigned borrow_carry = 1, diff = 0;
        for (unsigned bit = 0; bit < 4; ++bit) {
            unsigned av = (a >> bit) & 1u, bv = (b >> bit) & 1u;
            unsigned not_b = lut2(0x5, (uint8_t)bv, 0);
            unsigned av_xor_notb = lut2(0x6, (uint8_t)av, (uint8_t)not_b);
            unsigned ds = lut2(0x6, (uint8_t)av_xor_notb, (uint8_t)borrow_carry);
            unsigned c1 = lut2(0x8, (uint8_t)av, (uint8_t)not_b);
            unsigned c2 = lut2(0x8, (uint8_t)av_xor_notb, (uint8_t)borrow_carry);
            borrow_carry = c1 | c2;
            diff |= ds << bit;
        }
        if (diff != ((a - b) & 15u)) return 0;
        unsigned x = 0, an = 0, o = 0;
        for (unsigned bit = 0; bit < 4; ++bit) {
            unsigned av = (a >> bit) & 1u, bv = (b >> bit) & 1u;
            x  |= lut2(0x6, (uint8_t)av, (uint8_t)bv) << bit;
            an |= lut2(0x8, (uint8_t)av, (uint8_t)bv) << bit;
            o  |= lut2(0xe, (uint8_t)av, (uint8_t)bv) << bit;
        }
        if (x != (a ^ b) || an != (a & b) || o != (a | b)) return 0;
    }
    return 1;
}

static int test_enable_and_reset(void) {
    uint8_t q[2] = {1, 0}, d[2] = {0, 1}, en[2] = {0, 1}, rv[2] = {1, 1};
    dff_bank(q, d, en, rv, 2, 0);
    if (q[0] != 1 || q[1] != 1) return 0;
    d[0] = d[1] = 0;
    dff_bank(q, d, en, rv, 2, 1);
    return q[0] == 1 && q[1] == 1;
}

int main(void) {
    int lut = test_all_luts(), shift = test_shift_register(), lfsr = test_lfsr();
    int alu = test_alu(), regs = test_enable_and_reset();
    printf("{\"test\":\"fp4_sequential_circuit_suite\",\"all_16_luts\":%s,\"shift_register\":%s,\"lfsr_15_state_cycle\":%s,\"alu_exhaustive_4bit\":%s,\"enable_and_sync_reset\":%s,\"status\":\"%s\"}\n",
           lut?"true":"false", shift?"true":"false", lfsr?"true":"false", alu?"true":"false", regs?"true":"false",
           (lut&&shift&&lfsr&&alu&&regs)?"PASS":"FAIL");
    return (lut&&shift&&lfsr&&alu&&regs)?0:1;
}
