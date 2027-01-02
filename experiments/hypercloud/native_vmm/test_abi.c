#include <stdio.h>
#include <string.h>
#include "mf_vmm_abi.h"

static int expect_invalid(struct mf_vmm_abi_header header) {
    return !mf_vmm_abi_header_valid(&header, MF_VMM_ABI_CMD_MEMORY_SLOT_SET,
                                    sizeof(struct mf_vmm_abi_memory_slot));
}

int main(void) {
    struct mf_vmm_abi_memory_slot slot;
    memset(&slot, 0, sizeof(slot));
    mf_vmm_abi_header_init(&slot.header, MF_VMM_ABI_CMD_MEMORY_SLOT_SET,
                           sizeof(slot));
    slot.vm_id = 7;
    slot.slot = 1;
    slot.guest_phys_addr = 8192;
    slot.memory_size = 4096;
    slot.backing_token = UINT64_C(0x1122334455667788);

    if (!mf_vmm_abi_header_valid(&slot.header, MF_VMM_ABI_CMD_MEMORY_SLOT_SET,
                                 sizeof(slot))) {
        fputs("VMM ABI rejected a valid memory-slot message\n", stderr);
        return 1;
    }

    if (!mf_vmm_abi_memory_slot_valid(&slot, 4096u)) return 1;
    struct mf_vmm_abi_memory_slot bad_slot = slot;
    bad_slot.slot = MF_VMM_ABI_MAX_MEMORY_SLOTS;
    if (mf_vmm_abi_memory_slot_valid(&bad_slot, 4096u)) return 1;
    bad_slot = slot;
    bad_slot.guest_phys_addr = 1;
    if (mf_vmm_abi_memory_slot_valid(&bad_slot, 4096u)) return 1;
    bad_slot = slot;
    bad_slot.memory_size = 0;
    if (mf_vmm_abi_memory_slot_valid(&bad_slot, 4096u)) return 1;
    bad_slot = slot;
    bad_slot.memory_size = 4097;
    if (mf_vmm_abi_memory_slot_valid(&bad_slot, 4096u)) return 1;
    bad_slot = slot;
    bad_slot.guest_phys_addr = UINT64_MAX - 4095u;
    if (mf_vmm_abi_memory_slot_valid(&bad_slot, 4096u)) return 1;
    bad_slot = slot;
    bad_slot.vm_id = 0;
    if (mf_vmm_abi_memory_slot_valid(&bad_slot, 4096u)) return 1;
    bad_slot = slot;
    bad_slot.backing_token = 0;
    if (mf_vmm_abi_memory_slot_valid(&bad_slot, 4096u)) return 1;
    bad_slot = slot;
    bad_slot.slot_flags = 1u;
    if (mf_vmm_abi_memory_slot_valid(&bad_slot, 4096u)) return 1;
    if (mf_vmm_abi_memory_slot_valid(&slot, 0u) ||
        mf_vmm_abi_memory_slot_valid(&slot, 3000u)) return 1;

    struct mf_vmm_abi_header bad = slot.header;
    bad.magic ^= 1u;
    if (!expect_invalid(bad)) return 1;
    bad = slot.header;
    bad.version++;
    if (!expect_invalid(bad)) return 1;
    bad = slot.header;
    bad.header_size--;
    if (!expect_invalid(bad)) return 1;
    bad = slot.header;
    bad.struct_size--;
    if (!expect_invalid(bad)) return 1;
    bad = slot.header;
    bad.command = MF_VMM_ABI_CMD_VM_CREATE;
    if (!expect_invalid(bad)) return 1;
    bad = slot.header;
    bad.flags = 1u;
    if (!expect_invalid(bad)) return 1;
    bad = slot.header;
    bad.reserved = 1u;
    if (!expect_invalid(bad)) return 1;

    if (mf_vmm_abi_header_valid(NULL, MF_VMM_ABI_CMD_MEMORY_SLOT_SET,
                                sizeof(slot))) return 1;

    puts("MATRIXFLOW_NATIVE_VMM_ABI_PASS version=2 fixed_width=1 pointer_free=1 malformed_headers=rejected invalid_memory_slots=rejected");
    return 0;
}
