#include <assert.h>
#include <stdio.h>
#include "s60_dispatch.h"

static void expect(S60Workload w, S60Kernel kernel, size_t tile) {
    S60ExecutionPlan p = s60_select_execution_plan(&w);
    assert(p.kernel == kernel);
    assert(p.tile_elements == tile);
    assert(p.reason != NULL);
}

int main(void) {
    S60Workload w = {S60_ARCH_ARM64, 256u<<10, 128u, 64u<<10, 1u<<20, 128u<<20};
    expect(w, S60_KERNEL_ARM64_SIX_PLANE_CHAIN, 0u);
    w.working_set_bytes = 1u<<20; w.chain_stages = 512u;
    expect(w, S60_KERNEL_ARM64_SIX_PLANE_CHAIN, 0u);
    w.chain_stages = 64u;
    expect(w, S60_KERNEL_BINARY_FLAT, 0u);
    w.chain_stages = 128u; w.working_set_bytes = 2u<<20;
    expect(w, S60_KERNEL_BINARY_FLAT, 0u); /* exceeds L2 */

    w.architecture = S60_ARCH_X86_64;
    w.working_set_bytes = 1u<<20; w.chain_stages = 2u;
    w.l1_bytes = 48u<<10; w.l2_bytes = 1u<<20; w.l3_bytes = 32u<<20;
    expect(w, S60_KERNEL_BINARY_CACHE_TILED, 4096u);
    w.chain_stages = 32u;
    expect(w, S60_KERNEL_BINARY_FLAT, 0u);
    w.chain_stages = 8u; w.working_set_bytes = 64u<<20;
    expect(w, S60_KERNEL_BINARY_FLAT, 0u); /* beyond measured L3 */
    w.working_set_bytes = 256u<<10;
    expect(w, S60_KERNEL_BINARY_FLAT, 0u); /* smaller than L2 */

    w.architecture = S60_ARCH_UNKNOWN;
    expect(w, S60_KERNEL_BINARY_FLAT, 0u);
    w.architecture = S60_ARCH_ARM64; w.working_set_bytes = 256u<<10;
    w.chain_stages = 127u;
    expect(w, S60_KERNEL_BINARY_FLAT, 0u); /* conservative stage boundary */

    puts("S60 dispatch policy: 11 cases passed");
    return 0;
}
