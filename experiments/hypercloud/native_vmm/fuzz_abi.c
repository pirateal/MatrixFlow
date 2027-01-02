#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "mf_vmm_abi.h"

static uint64_t rng_state = UINT64_C(0x6d6174726978666c);
static uint64_t next_random(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static int accepted_header_is_valid(const struct mf_vmm_abi_header *h,
                                    uint32_t command, uint32_t size) {
    return h->magic == MF_VMM_ABI_MAGIC &&
           h->version == MF_VMM_ABI_VERSION &&
           h->header_size == sizeof(*h) && h->struct_size == size &&
           h->struct_size >= h->header_size && h->command == command &&
           h->flags == 0 && h->reserved == 0;
}

static int accepted_slot_is_valid(const struct mf_vmm_abi_memory_slot *s,
                                  uint64_t page) {
    return page != 0 && (page & (page - 1u)) == 0 &&
           s->vm_id != 0 && s->slot < MF_VMM_ABI_MAX_MEMORY_SLOTS &&
           s->slot_flags == 0 && s->backing_token != 0 &&
           s->memory_size != 0 && s->guest_phys_addr % page == 0 &&
           s->memory_size % page == 0 &&
           s->guest_phys_addr <= UINT64_MAX - s->memory_size;
}

int main(void) {
    struct mf_vmm_abi_header h;
    struct mf_vmm_abi_memory_slot s;
    uint64_t accepted_headers = 0, accepted_slots = 0;
    const uint64_t pages[] = {0, 1, 2, 4096, 65536, UINT64_C(1) << 63,
                              UINT64_MAX};

    mf_vmm_abi_header_init(&h, MF_VMM_ABI_CMD_QUERY, sizeof(struct mf_vmm_abi_request));
    if (mf_vmm_abi_header_valid(NULL, MF_VMM_ABI_CMD_QUERY,
                                sizeof(struct mf_vmm_abi_request))) return 1;
    if (!mf_vmm_abi_header_valid(&h, MF_VMM_ABI_CMD_QUERY,
                                 sizeof(struct mf_vmm_abi_request))) return 1;

    memset(&s, 0, sizeof(s));
    mf_vmm_abi_header_init(&s.header, MF_VMM_ABI_CMD_MEMORY_SLOT_SET, sizeof(s));
    s.vm_id = 1;
    s.slot = 0;
    s.guest_phys_addr = 0;
    s.memory_size = 4096;
    s.backing_token = 1;
    if (!mf_vmm_abi_memory_slot_valid(&s, 4096)) return 1;

    for (uint64_t i = 0; i < UINT64_C(1000000); ++i) {
        struct mf_vmm_abi_header candidate_h;
        struct mf_vmm_abi_memory_slot candidate_s;
        memcpy(&candidate_h, &h, sizeof(candidate_h));
        memcpy(&candidate_s, &s, sizeof(candidate_s));

        unsigned int mutations = (unsigned int)(next_random() % 9u);
        for (unsigned int j = 0; j < mutations; ++j) {
            size_t offset = (size_t)(next_random() % sizeof(candidate_h));
            ((uint8_t *)&candidate_h)[offset] ^= (uint8_t)next_random();
        }
        if (mf_vmm_abi_header_valid(&candidate_h, MF_VMM_ABI_CMD_QUERY,
                                    sizeof(struct mf_vmm_abi_request))) {
            if (!accepted_header_is_valid(&candidate_h, MF_VMM_ABI_CMD_QUERY,
                                          sizeof(struct mf_vmm_abi_request))) return 2;
            ++accepted_headers;
        }

        mutations = (unsigned int)(next_random() % 13u);
        for (unsigned int j = 0; j < mutations; ++j) {
            size_t offset = (size_t)(next_random() % sizeof(candidate_s));
            ((uint8_t *)&candidate_s)[offset] ^= (uint8_t)next_random();
        }
        uint64_t page = pages[next_random() % (sizeof(pages) / sizeof(pages[0]))];
        int accepted = mf_vmm_abi_memory_slot_valid(&candidate_s, page);
        if (accepted) {
            if (!accepted_slot_is_valid(&candidate_s, page)) return 3;
            ++accepted_slots;
        }
    }

    /* Exercise arithmetic boundaries and malformed page sizes explicitly. */
    s.guest_phys_addr = UINT64_MAX - 4095u;
    s.memory_size = 8192;
    if (mf_vmm_abi_memory_slot_valid(&s, 4096)) return 4;
    if (mf_vmm_abi_memory_slot_valid(&s, 3)) return 5;
    if (mf_vmm_abi_memory_slot_valid(&s, 0)) return 6;

    printf("MATRIXFLOW_VMM_ABI_FUZZ_PASS iterations=1000000 accepted_headers=%llu accepted_slots=%llu seed=0x6d6174726978666c\\n",
           (unsigned long long)accepted_headers,
           (unsigned long long)accepted_slots);
    return 0;
}
