#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/kvm.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <asm/kvm.h>
#endif

static int mock_open(const char *path, int flags, ...);
static int mock_close(int fd);
static int mock_ioctl(int fd, unsigned long request, ...);
static void *mock_mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset);
static int mock_munmap(void *addr, size_t length);

#define open mock_open
#define close mock_close
#define ioctl mock_ioctl
#define mmap mock_mmap
#define munmap mock_munmap
#define main mf_vmm_program_main
#include "mf_vmm.c"
#undef main
#undef munmap
#undef mmap
#undef ioctl
#undef close
#undef open

static struct kvm_run *mock_run_area;
static unsigned int mock_run_count;
static unsigned int mock_memory_region_count;
static unsigned int mock_close_count;
static unsigned int mock_munmap_count;
static bool mock_memory_region_failure;
static unsigned int mock_bad_exit;

static int mock_open(const char *path, int flags, ...) {
    (void)flags;
    if (strcmp(path, "/dev/kvm") != 0) {
        errno = ENOENT;
        return -1;
    }
    return 10;
}

static int mock_close(int fd) {
    (void)fd;
    ++mock_close_count;
    return 0;
}

static void *mock_mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
    (void)addr;
    (void)prot;
    (void)offset;
    void *memory = NULL;
    size_t allocation_size = (length + 4095u) & ~(size_t)4095u;
    if (posix_memalign(&memory, 4096u, allocation_size) != 0) {
        errno = ENOMEM;
        return MAP_FAILED;
    }
    memset(memory, 0, allocation_size);
    if ((flags & MAP_SHARED) != 0 && fd == 12) {
        mock_run_area = (struct kvm_run *)memory;
    }
    return memory;
}

static int mock_munmap(void *addr, size_t length) {
    (void)length;
    ++mock_munmap_count;
    if (addr == (void *)mock_run_area) {
        mock_run_area = NULL;
    }
    free(addr);
    return 0;
}

static int mock_ioctl(int fd, unsigned long request, ...) {
    (void)fd;
    if (request == KVM_GET_API_VERSION) return KVM_API_VERSION;
    if (request == KVM_CREATE_VM) return 11;
    if (request == KVM_CREATE_VCPU) return 12;
    if (request == KVM_GET_VCPU_MMAP_SIZE) return mock_bad_exit == 3u ? 1 : 8192;
    if (request == KVM_RUN) {
        if (mock_run_area == NULL) {
            errno = EFAULT;
            return -1;
        }
#if defined(__x86_64__)
        if (mock_run_count++ == 0) {
            mock_run_area->exit_reason = KVM_EXIT_IO;
            mock_run_area->io.direction = KVM_EXIT_IO_OUT;
            mock_run_area->io.port = mock_bad_exit == 1u ? 0x00f2u : 0x00f1u;
            mock_run_area->io.size = 1;
            mock_run_area->io.count = 1;
            mock_run_area->io.data_offset = mock_bad_exit == 2u ?
                UINT64_MAX : sizeof(struct kvm_run);
            if (mock_run_area->io.data_offset < 8192u) {
                *((uint8_t *)mock_run_area + mock_run_area->io.data_offset) = 0x2au;
            }
        } else {
            mock_run_area->exit_reason = KVM_EXIT_HLT;
        }
#elif defined(__aarch64__)
        mock_run_area->exit_reason = KVM_EXIT_MMIO;
        mock_run_area->mmio.phys_addr = 4096;
        mock_run_area->mmio.len = mock_bad_exit == 2u ? 9u : 8u;
        mock_run_area->mmio.is_write = 1;
        const uint64_t sentinel = mock_bad_exit == 1u ? 43u : 42u;
        memcpy(mock_run_area->mmio.data, &sentinel, sizeof(sentinel));
        ++mock_run_count;
#else
        errno = ENOTSUP;
        return -1;
#endif
        return 0;
    }

    va_list ap;
    va_start(ap, request);
    void *arg = va_arg(ap, void *);
    va_end(ap);

    if (request == KVM_GET_SREGS) {
        memset(arg, 0, sizeof(struct kvm_sregs));
        return 0;
    }

    if (request == KVM_SET_USER_MEMORY_REGION) {
        const struct kvm_userspace_memory_region *region =
            (const struct kvm_userspace_memory_region *)arg;
        const uint64_t expected_gpa = (uint64_t)region->slot * 8192u;
        if (region->slot > 1u || region->guest_phys_addr != expected_gpa ||
            region->memory_size != 4096u ||
            (region->userspace_addr % 4096u) != 0) {
            mock_memory_region_failure = true;
            errno = EINVAL;
            return -1;
        }
        ++mock_memory_region_count;
        return 0;
    }
#if defined(__aarch64__)
    if (request == KVM_ARM_PREFERRED_TARGET) {
        struct kvm_vcpu_init *init = (struct kvm_vcpu_init *)arg;
#ifdef KVM_ARM_TARGET_GENERIC_V8
        init->target = KVM_ARM_TARGET_GENERIC_V8;
#else
        init->target = 0;
#endif
        return 0;
    }
    if (request == KVM_ARM_VCPU_INIT || request == KVM_SET_ONE_REG) return 0;
#endif
    if (request == KVM_SET_SREGS ||
        request == KVM_SET_REGS) return 0;

    errno = ENOTTY;
    return -1;
}

static int run_mock_case(unsigned int bad_exit) {
    mock_run_count = 0;
    mock_memory_region_count = 0;
    mock_close_count = 0;
    mock_munmap_count = 0;
    mock_memory_region_failure = false;
    mock_bad_exit = bad_exit;

    char *args[] = {(char *)"mf-vmm", (char *)"--run", NULL};
    int rc = mf_vmm_program_main(2, args);
    if (mock_memory_region_failure || mock_memory_region_count != 2u) {
        fprintf(stderr, "Expected two valid discontiguous guest memory slots, got %u\n",
                mock_memory_region_count);
        return 1;
    }

    unsigned int expected_unmaps = bad_exit == 3u ? 1u : 2u;
    if (mock_close_count != 3u || mock_munmap_count != expected_unmaps) {
        fprintf(stderr, "VMM cleanup mismatch: closes=%u unmaps=%u\\n",
                mock_close_count, mock_munmap_count);
        return 1;
    }
    if (!bad_exit) {
        if (rc != 0) {
            fprintf(stderr, "MATRIXFLOW_NATIVE_KVM_MOCK_FAIL rc=%d\n", rc);
            return 1;
        }
#if defined(__x86_64__)
        if (mock_run_count != 2) {
            fprintf(stderr, "Expected x86 KVM mock to observe two exits, got %u\n", mock_run_count);
            return 1;
        }
#elif defined(__aarch64__)
        if (mock_run_count != 1) {
            fprintf(stderr, "Expected ARM64 KVM mock to observe one exit, got %u\n", mock_run_count);
            return 1;
        }
#endif
    } else {
        unsigned int expected_runs = bad_exit == 3u ? 0u : 1u;
        if (rc == 0 || mock_run_count != expected_runs) {
            fprintf(stderr, "Malformed KVM input was not rejected (rc=%d, runs=%u)\n",
                    rc, mock_run_count);
            return 1;
        }
    }
    return 0;
}

int main(void) {
    if (run_mock_case(0u) != 0 || run_mock_case(1u) != 0 || run_mock_case(2u) != 0 || run_mock_case(3u) != 0) {
        puts("MATRIXFLOW_NATIVE_KVM_MOCK_FAIL");
        return 1;
    }
#if defined(__x86_64__)
    puts("MATRIXFLOW_NATIVE_KVM_MOCK_PASS arch=x86_64 exits=PIO,HLT memory_slots=2 malformed_pio=rejected invalid_offset=rejected undersized_mapping=rejected cleanup=verified");
#elif defined(__aarch64__)
    puts("MATRIXFLOW_NATIVE_KVM_MOCK_PASS arch=aarch64 exit=MMIO memory_slots=2 malformed_mmio=rejected invalid_width=rejected undersized_mapping=rejected");
#endif
    return 0;
}
