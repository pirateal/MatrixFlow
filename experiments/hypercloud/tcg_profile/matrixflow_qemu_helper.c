#include "qemu/osdep.h"
#include "qemu/log.h"
#include "cpu.h"
#include "exec/helper-proto.h"
#include "matrixflow_qemu_dispatch_config.h"

#define MATRIXFLOW_GUEST_DECODED_STREAM_TEST
#include "../../../../experiments/hypercloud/tcg_profile/matrixflow_guest_state_txn.c"

void HELPER(matrixflow_a64_prefix)(CPUARMState *env)
{
    mf_guest_state lanes[LANES];
    bool ok;
    static bool logged;

    g_assert(MF_QEMU_MATRIXFLOW_START_PC == MF_DECODED_GUEST_START_PC);
    g_assert(MF_QEMU_MATRIXFLOW_RESUME_PC == MF_DECODED_GUEST_RESUME_PC);

    for (unsigned lane = 0; lane < LANES; ++lane) {
        memset(&lanes[lane], 0, sizeof(lanes[lane]));
        lanes[lane].isa = MF_GUEST_AARCH64;
        lanes[lane].register_count = 31;
        lanes[lane].pc = MF_DECODED_GUEST_START_PC;
        for (unsigned reg = 0; reg < 31; ++reg) {
            lanes[lane].regs[reg] = env->xregs[reg];
        }
    }

    ok = mf_guest_execute_fp4_batch(lanes, mf_decoded_guest_ops,
                                    MF_DECODED_GUEST_OP_COUNT,
                                    MF_DECODED_GUEST_RESUME_PC);
    if (!ok) {
        qemu_log_mask(LOG_GUEST_ERROR,
                      "MatrixFlow AArch64 prefix rejected after code-byte match\n");
        abort();
    }

    for (unsigned reg = 0; reg < 31; ++reg) {
        env->xregs[reg] = lanes[0].regs[reg];
    }
    env->pc = lanes[0].pc;
    if (!logged) {
        fprintf(stderr,
                "MATRIXFLOW_QEMU_FP4_DISPATCH start_pc=0x%" PRIx64
                " resume_pc=0x%" PRIx64 " ops=%zu lanes=%u\n",
                (uint64_t)MF_QEMU_MATRIXFLOW_START_PC,
                (uint64_t)MF_QEMU_MATRIXFLOW_RESUME_PC,
                (size_t)MF_DECODED_GUEST_OP_COUNT, (unsigned)LANES);
        logged = true;
    }
}
