#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MATRIXFLOW_FP4_ADAPTER_LIBRARY
#include "../../emulator_overlay/matrixflow_tcg_fp4_adapter.c"


typedef enum { MF_GUEST_X86_64=1, MF_GUEST_AARCH64=2 } mf_guest_isa;
typedef enum { MF_G_MOV=1, MF_G_MOVI, MF_G_ADD, MF_G_SUB, MF_G_XOR,
               MF_G_AND, MF_G_OR, MF_G_SHL, MF_G_LSR, MF_G_ASR,
               MF_G_EOR_LSL, MF_G_EOR_LSR, MF_G_EOR_ASR, MF_G_NOP } mf_guest_opcode;
typedef struct {
    uint64_t regs[32];
    uint64_t pc;
    uint64_t flags;
    mf_guest_isa isa;
    uint32_t register_count;
} mf_guest_state;
typedef struct {
    mf_guest_opcode opcode;
    uint8_t dst, src_a, src_b, width;
    uint64_t immediate;
    uint8_t immediate_operand;
} mf_guest_op;

#ifdef MATRIXFLOW_GUEST_DECODED_STREAM_TEST
#include "matrixflow_guest_decoded_stream.h"
#endif

static uint64_t width_mask(unsigned width) {
    return width == 32u ? UINT64_C(0xffffffff) : UINT64_MAX;
}
#ifdef MATRIXFLOW_GUEST_STATE_TEST
static uint64_t arithmetic_shift_right(uint64_t value, unsigned width,
                                       unsigned amount) {
    uint64_t mask = width_mask(width);
    uint64_t sign = UINT64_C(1) << (width - 1u);
    value &= mask;
    if (amount == 0) return value;
    if (value & sign) return (value >> amount) | (mask ^ (mask >> amount));
    return value >> amount;
}
static int op_allowed(mf_guest_isa isa, mf_guest_opcode op) {
    if (op == MF_G_MOV || op == MF_G_MOVI || op == MF_G_NOP) return 1;
    return isa == MF_GUEST_AARCH64 &&
        (op == MF_G_ADD || op == MF_G_SUB || op == MF_G_XOR ||
         op == MF_G_AND || op == MF_G_OR || op == MF_G_SHL ||
         op == MF_G_LSR || op == MF_G_ASR ||
         op == MF_G_EOR_LSL || op == MF_G_EOR_LSR ||
         op == MF_G_EOR_ASR);
}
static int execute_one(mf_guest_state *s, const mf_guest_op *op) {
    uint64_t a, b, value, mask;
    if (op->width != 32u && op->width != 64u) return 0;
    if (!op_allowed(s->isa, op->opcode)) return 0;
    if (op->opcode == MF_G_NOP) return 1;
    if (op->dst >= s->register_count) return 0;
    if (op->opcode == MF_G_MOVI) {
        s->regs[op->dst] = op->immediate & width_mask(op->width);
        return 1;
    }
    if (op->src_a >= s->register_count) return 0;
    a = s->regs[op->src_a] & width_mask(op->width);
    if (op->opcode == MF_G_MOV) {
        s->regs[op->dst] = a;
        return 1;
    }
    if (op->opcode == MF_G_SHL || op->opcode == MF_G_LSR || op->opcode == MF_G_ASR) {
        b = 0; /* Shift amount is carried in immediate. */
    } else if (op->immediate_operand) {
        b = op->immediate & width_mask(op->width);
    } else {
        if (op->src_b >= s->register_count) return 0;
        b = s->regs[op->src_b] & width_mask(op->width);
    }
    mask = width_mask(op->width);
    switch (op->opcode) {
    case MF_G_ADD: value = (a + b) & mask; break;
    case MF_G_SUB: value = (a - b) & mask; break;
    case MF_G_XOR: value = a ^ b; break;
    case MF_G_EOR_LSL:
        if (op->immediate >= op->width) return 0;
        value = a ^ ((b << op->immediate) & mask); break;
    case MF_G_EOR_LSR:
        if (op->immediate >= op->width) return 0;
        value = a ^ (b >> op->immediate); break;
    case MF_G_EOR_ASR:
        if (op->immediate >= op->width) return 0;
        value = a ^ arithmetic_shift_right(b, op->width,
                                           (unsigned)op->immediate); break;
    case MF_G_AND: value = a & b; break;
    case MF_G_OR: value = a | b; break;
    case MF_G_SHL: value = op->immediate < op->width ? (a << op->immediate) & mask : 0; break;
    case MF_G_LSR: value = op->immediate < op->width ? a >> op->immediate : 0; break;
    case MF_G_ASR:
        if (op->immediate >= op->width) return 0;
        value = arithmetic_shift_right(a, op->width,
                                       (unsigned)op->immediate); break;
    default: return 0;
    }
    s->regs[op->dst] = value & mask;
    return 1;
}

/* Execute a supported AArch64 operation stream across 64 states using the
 * existing FP4 bit-sliced adapter. Every lane is staged and committed together. */
#endif /* MATRIXFLOW_GUEST_STATE_TEST */

static int mf_guest_execute_fp4_batch(mf_guest_state states[LANES],
                                      const mf_guest_op *ops, size_t count,
                                      uint64_t next_pc) {
    mf_guest_state candidate[LANES];
    uint64_t av[LANES], bv[LANES], ov[LANES];
    mf_word64 pa, pb, po, shifted;
    if (states == NULL || (count != 0 && ops == NULL)) return 0;
    memcpy(candidate, states, sizeof(candidate));
    for (unsigned lane = 0; lane < LANES; ++lane) {
        if (candidate[lane].isa != MF_GUEST_AARCH64 ||
            candidate[lane].register_count == 0 ||
            candidate[lane].register_count > 32u) return 0;
    }
    for (size_t n = 0; n < count; ++n) {
        const mf_guest_op *op = &ops[n];
        mf_opcode fp4op;
        int shifted_eor = 0;
        uint64_t mask;
        if (op->width != 32u && op->width != 64u) return 0;
        if (op->opcode == MF_G_NOP) continue;
        switch (op->opcode) {
        case MF_G_MOV: fp4op = MF_MOV; break;
        case MF_G_MOVI:
            if (op->immediate > UINT32_MAX) return 0;
            fp4op = MF_MOVI; break;
        case MF_G_ADD: fp4op = MF_ADD; break;
        case MF_G_SUB: fp4op = MF_SUB; break;
        case MF_G_XOR: fp4op = MF_XOR; break;
        case MF_G_AND: fp4op = MF_AND; break;
        case MF_G_OR: fp4op = MF_OR; break;
        case MF_G_SHL: fp4op = MF_SHL; break;
        case MF_G_LSR: fp4op = MF_SHR; break;
        case MF_G_ASR: fp4op = MF_SAR; break;
        case MF_G_EOR_LSL: fp4op = MF_XOR; shifted_eor = 1; break;
        case MF_G_EOR_LSR: fp4op = MF_XOR; shifted_eor = 1; break;
        case MF_G_EOR_ASR: fp4op = MF_XOR; shifted_eor = 1; break;
        default: return 0;
        }
        if (op->immediate_operand &&
            op->opcode != MF_G_ADD && op->opcode != MF_G_SUB &&
            op->opcode != MF_G_XOR && op->opcode != MF_G_AND &&
            op->opcode != MF_G_OR) return 0;
        if (shifted_eor && op->immediate_operand) return 0;
        if ((op->opcode == MF_G_SHL || op->opcode == MF_G_LSR ||
             op->opcode == MF_G_ASR || shifted_eor) && op->immediate >= op->width) return 0;
        mask = width_mask(op->width);
        for (unsigned lane = 0; lane < LANES; ++lane) {
            mf_guest_state *s = &candidate[lane];
            if (op->dst >= s->register_count) return 0;
            if (op->opcode == MF_G_MOVI) {
                av[lane] = 0;
                bv[lane] = 0;
            } else {
                if (op->src_a >= s->register_count) return 0;
                av[lane] = s->regs[op->src_a] & mask;
                if (op->opcode == MF_G_ASR && op->width == 32u &&
                    (av[lane] & UINT64_C(0x80000000)))
                    av[lane] |= UINT64_C(0xffffffff00000000);
                if (op->opcode == MF_G_SHL || op->opcode == MF_G_LSR ||
                    op->opcode == MF_G_ASR) {
                    bv[lane] = 0;
                } else if (op->immediate_operand) {
                    bv[lane] = op->immediate & mask;
                } else {
                    if (op->src_b >= s->register_count) return 0;
                    bv[lane] = s->regs[op->src_b] & mask;
                    if (op->opcode == MF_G_EOR_ASR && op->width == 32u &&
                        (bv[lane] & UINT64_C(0x80000000)))
                        bv[lane] |= UINT64_C(0xffffffff00000000);
                }
            }
        }
        if (op->opcode == MF_G_MOVI) {
            eval64(MF_MOVI, &pa, &pb, (unsigned)op->immediate, &po);
            unpack64(&po, ov);
        } else {
            pack64(&pa, av);
            pack64(&pb, bv);
            if (shifted_eor) {
                mf_opcode shiftop = op->opcode == MF_G_EOR_LSL ? MF_SHL :
                                    op->opcode == MF_G_EOR_LSR ? MF_SHR : MF_SAR;
                eval64(shiftop, &pb, &pa, (unsigned)op->immediate, &shifted);
                eval64(MF_XOR, &pa, &shifted, 0, &po);
            } else {
                eval64(fp4op, &pa, &pb,
                       (unsigned)((op->opcode == MF_G_SHL ||
                                   op->opcode == MF_G_LSR ||
                                   op->opcode == MF_G_ASR) ? op->immediate : 0),
                       &po);
            }
            unpack64(&po, ov);
        }
        for (unsigned lane = 0; lane < LANES; ++lane)
            candidate[lane].regs[op->dst] = ov[lane] & mask;
    }
    for (unsigned lane = 0; lane < LANES; ++lane) candidate[lane].pc = next_pc;
    memcpy(states, candidate, sizeof(candidate));
    return 1;
}

/* Execute into a private copy; no guest-visible state changes on rejection. */
static int mf_guest_execute_transaction(mf_guest_state *state,
                                        const mf_guest_op *ops, size_t count,
                                        uint64_t next_pc) {
    mf_guest_state candidate;
    if (state == NULL || (count != 0 && ops == NULL)) return 0;
    if (state->register_count == 0 || state->register_count > 32u) return 0;
    if (state->isa != MF_GUEST_X86_64 && state->isa != MF_GUEST_AARCH64) return 0;
    candidate = *state;
    for (size_t i = 0; i < count; ++i)
        if (!execute_one(&candidate, &ops[i])) return 0;
    candidate.pc = next_pc;
    *state = candidate;
    return 1;
}

#ifdef MATRIXFLOW_GUEST_STATE_TEST
static uint64_t test_rng(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *state = x;
    return x * UINT64_C(2685821657736338717);
}
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line=%d: %s\n", __LINE__, #x); return 1; } } while (0)
int main(void) {
    mf_guest_state s = {0}, before;
    mf_guest_op good[] = {
        {MF_G_MOVI, 0, 0, 0, 64, 0x1234, 0},
        {MF_G_MOVI, 1, 0, 0, 64, 17, 0},
        {MF_G_ADD, 2, 0, 1, 64, 0, 0},
        {MF_G_XOR, 3, 2, 1, 64, 0, 0}
    };
    mf_guest_op bad[] = {
        {MF_G_MOVI, 4, 0, 0, 64, 99, 0},
        {(mf_guest_opcode)99, 5, 4, 1, 64, 0, 0}
    };
    s.isa = MF_GUEST_AARCH64; s.register_count = 31;
    s.pc = 0x1000; s.flags = UINT64_C(0xa0000000);
    CHECK(mf_guest_execute_transaction(&s, good, 4, 0x1010));
    CHECK(s.regs[0] == 0x1234 && s.regs[2] == 0x1245 && s.regs[3] == 0x1254);
    CHECK(s.pc == 0x1010 && s.flags == UINT64_C(0xa0000000));
    before = s;
    CHECK(!mf_guest_execute_transaction(&s, bad, 2, 0x1020)); /* x86-only? invalid src? */
    CHECK(memcmp(&s, &before, sizeof(s)) == 0);

    s.isa = MF_GUEST_X86_64; s.register_count = 16;
    mf_guest_op x86_ok[] = {{MF_G_MOVI, 0, 0, 0, 32, 0xffffffff, 0},
                            {MF_G_MOV, 1, 0, 0, 64, 0, 0}};
    CHECK(mf_guest_execute_transaction(&s, x86_ok, 2, 0x2008));
    CHECK(s.regs[0] == UINT64_C(0xffffffff) && s.regs[1] == UINT64_C(0xffffffff));
    before = s;
    mf_guest_op x86_arith = {MF_G_ADD, 2, 0, 1, 64, 0, 0};
    CHECK(!mf_guest_execute_transaction(&s, &x86_arith, 1, 0x2010));
    CHECK(memcmp(&s, &before, sizeof(s)) == 0);
    s.isa = MF_GUEST_AARCH64; s.register_count = 31;
    s.regs[0] = 100; s.regs[1] = UINT64_C(0xf0);
    mf_guest_op imm_ops[] = {
        {MF_G_ADD, 2, 0, 0, 64, 17, 1},
        {MF_G_OR, 3, 1, 0, 64, 0x0f, 1},
        {MF_G_SHL, 4, 2, 0, 64, 3, 0},
        {MF_G_ASR, 5, 4, 0, 64, 1, 0}
    };
    CHECK(mf_guest_execute_transaction(&s, imm_ops, 4, 0x3000));
    CHECK(s.regs[2] == 117 && s.regs[3] == 0xff && s.regs[4] == 936 && s.regs[5] == 468);
    before = s;
    s.register_count = 33;
    CHECK(!mf_guest_execute_transaction(&s, good, 4, 0x4000));
    s.register_count = 31;
    CHECK(s.pc == before.pc && s.regs[2] == before.regs[2]);
    {
        mf_guest_state lanes[LANES], reference[LANES], before_lanes[LANES];
        uint64_t seed = UINT64_C(0x7f4a7c159e3779b9);
        mf_guest_op stream[] = {
            {MF_G_MOVI, 0, 0, 0, 32, UINT64_C(0x80000005), 0},
            {MF_G_ADD, 1, 0, 0, 32, 17, 1},
            {MF_G_XOR, 2, 1, 0, 32, 0, 0},
            {MF_G_SUB, 3, 1, 0, 32, 5, 1},
            {MF_G_AND, 4, 3, 0, 32, 0xff, 1},
            {MF_G_OR, 5, 4, 0, 32, 0x100, 1},
            {MF_G_ASR, 6, 0, 0, 32, 1, 0},
            {MF_G_SHL, 7, 5, 0, 32, 3, 0},
            {MF_G_ADD, 10, 8, 9, 64, 0, 0},
            {MF_G_XOR, 11, 10, 8, 64, 0, 0}
        };
        for (unsigned lane = 0; lane < LANES; ++lane) {
            memset(&lanes[lane], 0, sizeof(lanes[lane]));
            lanes[lane].isa = MF_GUEST_AARCH64;
            lanes[lane].register_count = 31;
            lanes[lane].pc = UINT64_C(0x5000);
            lanes[lane].flags = test_rng(&seed);
            for (unsigned reg = 8; reg < 31; ++reg)
                lanes[lane].regs[reg] = test_rng(&seed);
        }
        memcpy(reference, lanes, sizeof(lanes));
        for (unsigned lane = 0; lane < LANES; ++lane)
            CHECK(mf_guest_execute_transaction(&reference[lane], stream,
                                                sizeof(stream)/sizeof(stream[0]),
                                                UINT64_C(0x5040)));
        CHECK(mf_guest_execute_fp4_batch(lanes, stream,
                                         sizeof(stream)/sizeof(stream[0]),
                                         UINT64_C(0x5040)));
        for (unsigned lane = 0; lane < LANES; ++lane)
            CHECK(memcmp(&lanes[lane], &reference[lane], sizeof(lanes[lane])) == 0);
        memcpy(before_lanes, lanes, sizeof(lanes));
        mf_guest_op rejected[] = {
            {MF_G_MOVI, 12, 0, 0, 64, 77, 0},
            {(mf_guest_opcode)99, 13, 0, 0, 64, 0, 0}
        };
        CHECK(!mf_guest_execute_fp4_batch(lanes, rejected, 2, UINT64_C(0x5080)));
        CHECK(memcmp(lanes, before_lanes, sizeof(lanes)) == 0);
    }
    {
        mf_guest_state guest_lanes[LANES], guest_reference[LANES];
        uint64_t seed = UINT64_C(0x4d465f4755455354);
        uint64_t hash = UINT64_C(1469598103934665603);
#ifdef MATRIXFLOW_GUEST_DECODED_STREAM_TEST
        const uint64_t guest_start_pc = MF_DECODED_GUEST_START_PC;
        const uint64_t guest_next_pc = MF_DECODED_GUEST_RESUME_PC ?
                                       MF_DECODED_GUEST_RESUME_PC : UINT64_C(0x6010);
        const mf_guest_op *guest_ops = mf_decoded_guest_ops;
        const size_t guest_ops_count = MF_DECODED_GUEST_OP_COUNT;
#else
        const uint64_t guest_start_pc = 0;
        const uint64_t guest_next_pc = UINT64_C(0x6010);
        mf_guest_op guest_ops[] = {
            {MF_G_ADD, 0, 0, 0, 64, 17, 1},
            {MF_G_XOR, 1, 0, 1, 64, 0, 0},
            {MF_G_SHL, 2, 1, 0, 64, 13, 0},
            {MF_G_ASR, 2, 2, 0, 64, 1, 0}
        };
        const size_t guest_ops_count = sizeof(guest_ops)/sizeof(guest_ops[0]);
#endif
        for (unsigned lane = 0; lane < LANES; ++lane) {
            memset(&guest_lanes[lane], 0, sizeof(guest_lanes[lane]));
            guest_lanes[lane].isa = MF_GUEST_AARCH64;
            guest_lanes[lane].register_count = 31;
            guest_lanes[lane].pc = UINT64_C(0x6000);
            guest_lanes[lane].regs[0] = test_rng(&seed);
            guest_lanes[lane].regs[1] = test_rng(&seed);
            guest_lanes[lane].regs[2] = test_rng(&seed);
        }
        memcpy(guest_reference, guest_lanes, sizeof(guest_lanes));
        for (unsigned lane = 0; lane < LANES; ++lane)
            CHECK(mf_guest_execute_transaction(&guest_reference[lane], guest_ops,
                                                guest_ops_count,
                                                guest_next_pc));
        CHECK(mf_guest_execute_fp4_batch(guest_lanes, guest_ops,
                                         guest_ops_count,
                                         guest_next_pc));
        for (unsigned lane = 0; lane < LANES; ++lane) {
            CHECK(memcmp(&guest_lanes[lane], &guest_reference[lane],
                         sizeof(guest_lanes[lane])) == 0);
            const unsigned out_regs[] = {0, 1, 3, 6};
            for (unsigned k = 0; k < 4; ++k) {
                hash ^= guest_lanes[lane].regs[out_regs[k]];
                hash *= UINT64_C(1099511628211);
            }
        }
        printf("MATRIXFLOW_GUEST_STATE_GUEST_HASH hash=%016" PRIx64
               " start_pc=%016" PRIx64 " resume_pc=%016" PRIx64 "\n",
               hash, guest_start_pc, guest_next_pc);
    }
    puts("MATRIXFLOW_GUEST_STATE_TXN_PASS commit=atomic reject=rollback flags=preserved immediate=checked");
    puts("MATRIXFLOW_GUEST_STATE_FP4_BATCH_PASS lanes=64 differential=scalar exact=state");
    return 0;
}
#endif
