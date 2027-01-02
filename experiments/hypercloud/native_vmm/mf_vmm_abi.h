#ifndef MATRIXFLOW_NATIVE_VMM_ABI_H
#define MATRIXFLOW_NATIVE_VMM_ABI_H

#include <stddef.h>
#include <stdint.h>

#define MF_VMM_ABI_MAGIC 0x4d46564du
#define MF_VMM_ABI_VERSION 2u
#define MF_VMM_ABI_MAX_MEMORY_SLOTS 32u
#define MF_VMM_ABI_MAX_BACKINGS 32u
#define MF_VMM_ABI_MAX_GUEST_RAM_PER_VM (UINT64_C(256) * 1024u * 1024u)

enum mf_vmm_abi_command {
    MF_VMM_ABI_CMD_HELLO = 1,
    MF_VMM_ABI_CMD_VM_CREATE = 2,
    MF_VMM_ABI_CMD_VM_DESTROY = 3,
    MF_VMM_ABI_CMD_MEMORY_SLOT_SET = 4,
    MF_VMM_ABI_CMD_MEMORY_SLOT_REMOVE = 5,
    MF_VMM_ABI_CMD_VCPU_CREATE = 6,
    MF_VMM_ABI_CMD_VCPU_RUN = 7,
    MF_VMM_ABI_CMD_VCPU_STOP = 8,
    MF_VMM_ABI_CMD_QUERY = 9,
    MF_VMM_ABI_CMD_RAM_ALLOC = 10,
    MF_VMM_ABI_CMD_RAM_FREE = 11,
    MF_VMM_ABI_CMD_VM_RUN_DEMO = 12,
    MF_VMM_ABI_CMD_RAM_WRITE = 13
};

enum mf_vmm_abi_capability {
    MF_VMM_ABI_CAP_KVM = UINT64_C(1) << 0,
    MF_VMM_ABI_CAP_X86_64 = UINT64_C(1) << 1,
    MF_VMM_ABI_CAP_ARM64 = UINT64_C(1) << 2,
    MF_VMM_ABI_CAP_MEMORY_SLOTS = UINT64_C(1) << 3,
    MF_VMM_ABI_CAP_PIO = UINT64_C(1) << 4,
    MF_VMM_ABI_CAP_MMIO = UINT64_C(1) << 5,
    MF_VMM_ABI_CAP_MANAGED_VCPU = UINT64_C(1) << 6
};

/* Fixed-width, pointer-free header for the local VMM control transport. */
struct mf_vmm_abi_header {
    uint32_t magic;
    uint16_t version;
    uint16_t header_size;
    uint32_t struct_size;
    uint32_t command;
    uint32_t flags;
    uint32_t reserved;
};

/* Generic command arguments; object_id is an opaque VMM-assigned handle. */
struct mf_vmm_abi_request {
    struct mf_vmm_abi_header header;
    uint64_t object_id;
    uint64_t arg0;
    uint64_t arg1;
};

/* backing_token is an opaque handle, never a process pointer. */
struct mf_vmm_abi_memory_slot {
    struct mf_vmm_abi_header header;
    uint64_t vm_id;
    uint32_t slot;
    uint32_t slot_flags;
    uint64_t guest_phys_addr;
    uint64_t memory_size;
    uint64_t backing_token;
};

/* Bounded chunk transfer into VMM-owned guest RAM; no host pointers cross ABI. */
#define MF_VMM_ABI_MAX_RAM_WRITE 4096u
struct mf_vmm_abi_ram_write {
    struct mf_vmm_abi_header header;
    uint64_t vm_id;
    uint64_t backing_token;
    uint64_t offset;
    uint32_t data_size;
    uint32_t reserved;
    uint8_t data[MF_VMM_ABI_MAX_RAM_WRITE];
};

struct mf_vmm_abi_vcpu {
    struct mf_vmm_abi_header header;
    uint32_t vcpu_id;
    uint32_t state;
    uint32_t exit_reason;
    uint32_t reserved;
    uint64_t guest_pc;
    uint64_t exit_value;
};

struct mf_vmm_abi_result {
    struct mf_vmm_abi_header header;
    int32_t status;
    uint32_t reserved;
    uint64_t value0;
    uint64_t value1;
};

static inline int mf_vmm_abi_header_valid(const struct mf_vmm_abi_header *header,
                                          uint32_t expected_command,
                                          uint32_t expected_size) {
    if (header == NULL) {
        return 0;
    }
    return header->magic == MF_VMM_ABI_MAGIC &&
           header->version == MF_VMM_ABI_VERSION &&
           header->header_size == sizeof(struct mf_vmm_abi_header) &&
           header->struct_size == expected_size &&
           header->struct_size >= header->header_size &&
           header->command == expected_command &&
           header->flags == 0 &&
           header->reserved == 0;
}

static inline void mf_vmm_abi_header_init(struct mf_vmm_abi_header *header,
                                          uint32_t command,
                                          uint32_t struct_size) {
    header->magic = MF_VMM_ABI_MAGIC;
    header->version = MF_VMM_ABI_VERSION;
    header->header_size = (uint16_t)sizeof(*header);
    header->struct_size = struct_size;
    header->command = command;
    header->flags = 0;
    header->reserved = 0;
}

static inline int mf_vmm_abi_memory_slot_valid(
    const struct mf_vmm_abi_memory_slot *slot, uint64_t page_size) {
    if (slot == NULL || page_size == 0 ||
        (page_size & (page_size - 1u)) != 0) {
        return 0;
    }
    if (!mf_vmm_abi_header_valid(&slot->header, MF_VMM_ABI_CMD_MEMORY_SLOT_SET,
                                 sizeof(*slot))) {
        return 0;
    }
    if (slot->vm_id == 0 || slot->slot >= MF_VMM_ABI_MAX_MEMORY_SLOTS || slot->slot_flags != 0 ||
        slot->backing_token == 0 || slot->memory_size == 0) {
        return 0;
    }
    if ((slot->guest_phys_addr % page_size) != 0 ||
        (slot->memory_size % page_size) != 0) {
        return 0;
    }
    return slot->guest_phys_addr <= UINT64_MAX - slot->memory_size;
}

_Static_assert(sizeof(struct mf_vmm_abi_header) == 24, "VMM ABI header layout changed");
_Static_assert(sizeof(struct mf_vmm_abi_request) == 48, "VMM ABI request layout changed");
_Static_assert(sizeof(struct mf_vmm_abi_memory_slot) == 64, "VMM ABI memory-slot layout changed");
_Static_assert(sizeof(struct mf_vmm_abi_ram_write) == 4160, "VMM ABI RAM-write layout changed");
_Static_assert(offsetof(struct mf_vmm_abi_ram_write, data) == 64,
               "VMM ABI RAM-write payload offset changed");
_Static_assert(sizeof(struct mf_vmm_abi_vcpu) == 56, "VMM ABI vCPU layout changed");
_Static_assert(sizeof(struct mf_vmm_abi_result) == 48, "VMM ABI result layout changed");
_Static_assert(offsetof(struct mf_vmm_abi_memory_slot, guest_phys_addr) == 40,
               "VMM ABI memory-slot GPA offset changed");
_Static_assert(offsetof(struct mf_vmm_abi_vcpu, guest_pc) == 40,
               "VMM ABI vCPU PC offset changed");

#endif
