#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef enum { MF_GUEST_X86_64=1, MF_GUEST_AARCH64=2 } mf_guest_isa;
typedef enum { MF_G_MOV=1, MF_G_MOVI, MF_G_ADD, MF_G_SUB, MF_G_XOR,
               MF_G_AND, MF_G_OR, MF_G_SHL, MF_G_LSR, MF_G_ASR, MF_G_NOP } mf_guest_opcode;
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

static uint64_t width_mask(unsigned width) {
    return width == 32u ? UINT64_C(0xffffffff) : UINT64_MAX;
}
static int op_allowed(mf_guest_isa isa, mf_guest_opcode op) {
    if (op == MF_G_MOV || op == MF_G_MOVI || op == MF_G_NOP) return 1;
    return isa == MF_GUEST_AARCH64 &&
        (op == MF_G_ADD || op == MF_G_SUB || op == MF_G_XOR ||
         op == MF_G_AND || op == MF_G_OR || op == MF_G_SHL ||
         op == MF_G_LSR || op == MF_G_ASR);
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
    case MF_G_AND: value = a & b; break;
    case MF_G_OR: value = a | b; break;
    case MF_G_SHL: value = op->immediate < op->width ? (a << op->immediate) & mask : 0; break;
    case MF_G_LSR: value = op->immediate < op->width ? a >> op->immediate : 0; break;
    case MF_G_ASR:
        if (op->immediate >= op->width) {
            value = (a & (UINT64_C(1) << (op->width - 1u))) ? mask : 0;
        } else if (op->immediate == 0) {
            value = a;
        } else {
            value = a >> op->immediate;
            if (a & (UINT64_C(1) << (op->width - 1u)))
                value |= mask ^ (mask >> op->immediate);
        }
        break;
    default: return 0;
    }
    s->regs[op->dst] = value & mask;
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
    puts("MATRIXFLOW_GUEST_STATE_TXN_PASS commit=atomic reject=rollback flags=preserved immediate=checked");
    return 0;
}
#endif
