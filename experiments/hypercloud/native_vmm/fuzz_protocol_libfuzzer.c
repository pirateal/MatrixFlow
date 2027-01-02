#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "mf_vmm_abi.h"

/* libFuzzer entry point: mutation coverage over protocol headers, fixed frame
 * sizes, command IDs, memory-slot fields and arithmetic boundaries. */
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    static const uint64_t pages[] = {1, 4096, 16384, 65536, UINT64_C(1) << 30};
    if (data == NULL || size == 0) return 0;

    if (size >= sizeof(struct mf_vmm_abi_header)) {
        struct mf_vmm_abi_header header;
        memcpy(&header, data, sizeof(header));
        uint32_t expected = (header.command == MF_VMM_ABI_CMD_MEMORY_SLOT_SET ||
                             header.command == MF_VMM_ABI_CMD_MEMORY_SLOT_REMOVE) ?
                            (uint32_t)sizeof(struct mf_vmm_abi_memory_slot) :
                            (uint32_t)sizeof(struct mf_vmm_abi_request);
        (void)mf_vmm_abi_header_valid(&header, header.command, expected);
        (void)mf_vmm_abi_header_valid(&header, MF_VMM_ABI_CMD_QUERY,
                                      sizeof(struct mf_vmm_abi_request));
    }

    if (size >= sizeof(struct mf_vmm_abi_memory_slot)) {
        struct mf_vmm_abi_memory_slot slot;
        memcpy(&slot, data, sizeof(slot));
        for (size_t i = 0; i < sizeof(pages) / sizeof(pages[0]); ++i)
            (void)mf_vmm_abi_memory_slot_valid(&slot, pages[i]);
    }
    return 0;
}
