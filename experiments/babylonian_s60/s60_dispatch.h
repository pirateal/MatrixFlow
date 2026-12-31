#ifndef MATRIXFLOW_BABYLONIAN_S60_DISPATCH_H
#define MATRIXFLOW_BABYLONIAN_S60_DISPATCH_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    S60_ARCH_UNKNOWN = 0,
    S60_ARCH_X86_64,
    S60_ARCH_ARM64
} S60Architecture;

typedef enum {
    S60_KERNEL_BINARY_FLAT = 0,
    S60_KERNEL_BINARY_CACHE_TILED,
    S60_KERNEL_ARM64_SIX_PLANE_CHAIN
} S60Kernel;

typedef struct {
    S60Architecture architecture;
    size_t working_set_bytes; /* bytes in each digit array */
    size_t chain_stages;
    size_t l1_bytes;
    size_t l2_bytes;
    size_t l3_bytes;
} S60Workload;

typedef struct {
    S60Kernel kernel;
    size_t tile_elements;
    const char *reason;
} S60ExecutionPlan;

/*
 * Conservative, evidence-gated policy:
 * - ARM64 six-plane is selected only for >=128-stage chains fitting in L2.
 * - x86 cache tiling is selected only for short chains with a working set
 *   between L2 and L3 and a sufficiently large L2 for a 4096-digit tile.
 * - All other/unknown cases use the portable flat binary baseline.
 *
 * This function selects a candidate plan; it does not itself execute a kernel.
 * Callers must verify the chosen kernel is available before dispatch.
 */
static inline S60ExecutionPlan s60_select_execution_plan(const S60Workload *w) {
    S60ExecutionPlan p = {S60_KERNEL_BINARY_FLAT, 0u, "portable fallback"};
    if (w == NULL || w->working_set_bytes == 0u || w->chain_stages == 0u)
        return p;

    if (w->architecture == S60_ARCH_ARM64 &&
        w->chain_stages >= 128u &&
        w->l2_bytes >= w->working_set_bytes &&
        w->l2_bytes >= (256u * 1024u)) {
        p.kernel = S60_KERNEL_ARM64_SIX_PLANE_CHAIN;
        p.reason = "validated ARM64 long-chain/L2-resident workload class";
        return p;
    }

    if (w->architecture == S60_ARCH_X86_64 &&
        w->chain_stages <= 8u &&
        w->l2_bytes >= (256u * 1024u) &&
        w->working_set_bytes >= w->l2_bytes &&
        w->l3_bytes >= w->working_set_bytes &&
        w->l3_bytes > w->l2_bytes) {
        p.kernel = S60_KERNEL_BINARY_CACHE_TILED;
        p.tile_elements = 4096u;
        p.reason = "x86 short-chain cache-resident tiled workload candidate";
        return p;
    }
    return p;
}

#endif
