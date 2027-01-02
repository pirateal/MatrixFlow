#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/kvm.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#if defined(__aarch64__)
#include <asm/kvm.h>
#endif
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#define GUEST_PAGE_SIZE 4096u
#define GUEST_MEM_SIZE GUEST_PAGE_SIZE
#define GUEST_ARENA_SIZE (GUEST_MEM_SIZE * 3u)
#define MAX_GUEST_MEMORY_SLOTS 32u
#define PIO_PORT 0x00f1u
#define PIO_VALUE 0x2au


static bool memory_region_valid(uint32_t slot, uint64_t guest_phys_addr,
                                uint64_t memory_size, uint64_t userspace_addr) {
    if (slot >= MAX_GUEST_MEMORY_SLOTS || memory_size == 0) {
        return false;
    }
    if ((guest_phys_addr % GUEST_PAGE_SIZE) != 0 ||
        (memory_size % GUEST_PAGE_SIZE) != 0 ||
        (userspace_addr % GUEST_PAGE_SIZE) != 0) {
        return false;
    }
    if (guest_phys_addr > UINT64_MAX - memory_size ||
        userspace_addr > UINT64_MAX - memory_size) {
        return false;
    }
    return true;
}

static int register_memory_region(int vm_fd, uint32_t slot,
                                  uint64_t guest_phys_addr, uint64_t memory_size,
                                  void *userspace_addr) {
    uint64_t host_addr = (uint64_t)(uintptr_t)userspace_addr;
    if (!memory_region_valid(slot, guest_phys_addr, memory_size, host_addr)) {
        errno = EINVAL;
        return -1;
    }
    struct kvm_userspace_memory_region region = {
        .slot = slot,
        .guest_phys_addr = guest_phys_addr,
        .memory_size = memory_size,
        .userspace_addr = host_addr
    };
    return ioctl(vm_fd, KVM_SET_USER_MEMORY_REGION, &region);
}

static bool memory_region_self_test(void) {
    return memory_region_valid(0, 0, GUEST_PAGE_SIZE, GUEST_PAGE_SIZE) &&
           !memory_region_valid(MAX_GUEST_MEMORY_SLOTS, 0, GUEST_PAGE_SIZE, GUEST_PAGE_SIZE) &&
           !memory_region_valid(0, 1, GUEST_PAGE_SIZE, GUEST_PAGE_SIZE) &&
           !memory_region_valid(0, 0, 0, GUEST_PAGE_SIZE) &&
           !memory_region_valid(0, 0, GUEST_PAGE_SIZE, GUEST_PAGE_SIZE + 1u) &&
           memory_region_valid(MAX_GUEST_MEMORY_SLOTS - 1u, 0, GUEST_PAGE_SIZE, GUEST_PAGE_SIZE) &&
           !memory_region_valid(0, UINT64_MAX - 4095u, GUEST_PAGE_SIZE, GUEST_PAGE_SIZE) &&
           !memory_region_valid(0, 0, GUEST_PAGE_SIZE, UINT64_MAX - 4095u);
}

static void usage(const char *name) {
    fprintf(stderr, "Usage: %s --probe | --self-test | --run\n", name);
}

static int self_test(void) {
    if (!memory_region_self_test()) {
        fputs("MATRIXFLOW_NATIVE_VMM_SELF_TEST_FAIL memory_regions\n", stderr);
        return 1;
    }
#if defined(__x86_64__)
    puts("MATRIXFLOW_NATIVE_VMM_SELF_TEST_PASS arch=x86_64 backend=kvm-api memory_slots=validated");
#elif defined(__aarch64__)
    puts("MATRIXFLOW_NATIVE_VMM_SELF_TEST_PASS arch=aarch64 backend=kvm-api memory_slots=validated");
#else
    puts("MATRIXFLOW_NATIVE_VMM_SELF_TEST_PASS arch=unsupported backend=not-yet-implemented");
#endif
    return 0;
}

static int probe(void) {
    int fd = open("/dev/kvm", O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        printf("{\"kvm_device\":false,\"usable\":false,\"reason\":\"%s\"}\n", strerror(errno));
        return 0;
    }

    int version = ioctl(fd, KVM_GET_API_VERSION, 0);
    int saved_errno = errno;
    close(fd);
    if (version < 0) {
        printf("{\"kvm_device\":true,\"usable\":false,\"reason\":\"%s\"}\n", strerror(saved_errno));
        return 0;
    }

    printf("{\"kvm_device\":true,\"usable\":%s,\"api_version\":%d}\n",
           version == KVM_API_VERSION ? "true" : "false", version);
    return version == KVM_API_VERSION ? 0 : 1;
}

#if defined(__x86_64__)
static int run_guest(void) {
    int kvm_fd = -1;
    int vm_fd = -1;
    int vcpu_fd = -1;
    int result = 1;
    void *guest_mem = MAP_FAILED;
    void *run_area = MAP_FAILED;
    size_t run_size = 0;

    kvm_fd = open("/dev/kvm", O_RDWR | O_CLOEXEC);
    if (kvm_fd < 0) {
        fprintf(stderr, "KVM_UNAVAILABLE: %s\n", strerror(errno));
        return 77;
    }

    int api_version = ioctl(kvm_fd, KVM_GET_API_VERSION, 0);
    if (api_version != KVM_API_VERSION) {
        fprintf(stderr, "KVM_UNAVAILABLE: KVM API %d\n", api_version);
        goto cleanup;
    }

    vm_fd = ioctl(kvm_fd, KVM_CREATE_VM, 0);
    if (vm_fd < 0) {
        perror("KVM_CREATE_VM");
        goto cleanup;
    }

    guest_mem = mmap(NULL, GUEST_ARENA_SIZE, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (guest_mem == MAP_FAILED) {
        perror("mmap guest memory");
        goto cleanup;
    }

    /* Fixed real-mode guest: OUT 0xF1, AL followed by HLT. */
    const uint8_t guest_code[] = {0xb0, PIO_VALUE, 0xe6, PIO_PORT, 0xf4};
    memcpy(guest_mem, guest_code, sizeof(guest_code));

    if (register_memory_region(vm_fd, 0, 0, GUEST_MEM_SIZE, guest_mem) < 0 ||
        register_memory_region(vm_fd, 1, GUEST_MEM_SIZE * 2u, GUEST_MEM_SIZE,
                               (uint8_t *)guest_mem + GUEST_MEM_SIZE * 2u) < 0) {
        perror("KVM_SET_USER_MEMORY_REGION");
        goto cleanup;
    }

    vcpu_fd = ioctl(vm_fd, KVM_CREATE_VCPU, 0);
    if (vcpu_fd < 0) {
        perror("KVM_CREATE_VCPU");
        goto cleanup;
    }

    int mmap_size = ioctl(kvm_fd, KVM_GET_VCPU_MMAP_SIZE, 0);
    if (mmap_size < (int)sizeof(struct kvm_run)) {
        fprintf(stderr, "KVM vCPU run mapping is smaller than struct kvm_run\\n");
        goto cleanup;
    }
    run_size = (size_t)mmap_size;

    run_area = mmap(NULL, run_size, PROT_READ | PROT_WRITE, MAP_SHARED, vcpu_fd, 0);
    if (run_area == MAP_FAILED) {
        perror("mmap kvm_run");
        goto cleanup;
    }

    struct kvm_sregs sregs;
    if (ioctl(vcpu_fd, KVM_GET_SREGS, &sregs) < 0) {
        perror("KVM_GET_SREGS");
        goto cleanup;
    }
    sregs.cs.base = 0;
    sregs.cs.selector = 0;
    if (ioctl(vcpu_fd, KVM_SET_SREGS, &sregs) < 0) {
        perror("KVM_SET_SREGS");
        goto cleanup;
    }

    struct kvm_regs regs = {.rip = 0, .rflags = 0x2};
    if (ioctl(vcpu_fd, KVM_SET_REGS, &regs) < 0) {
        perror("KVM_SET_REGS");
        goto cleanup;
    }

    struct kvm_run *run = (struct kvm_run *)run_area;
    bool saw_pio = false;
    bool saw_hlt = false;

    for (unsigned int exits = 0; exits < 8; ++exits) {
        if (ioctl(vcpu_fd, KVM_RUN, 0) < 0) {
            if (errno == EINTR) {
                continue;
            }
            perror("KVM_RUN");
            goto cleanup;
        }

        if (run->exit_reason == KVM_EXIT_IO) {
            if (run->io.direction != KVM_EXIT_IO_OUT ||
                run->io.port != PIO_PORT ||
                run->io.size != 1 ||
                run->io.count != 1) {
                fprintf(stderr, "Unexpected guest I/O exit\n");
                goto cleanup;
            }
            if (run->io.data_offset < sizeof(*run) ||
                run->io.data_offset > run_size - sizeof(uint8_t)) {
                fprintf(stderr, "Guest PIO data offset is outside the vCPU run mapping\\n");
                goto cleanup;
            }
            uint8_t value = *((uint8_t *)run_area + run->io.data_offset);
            if (value != PIO_VALUE) {
                fprintf(stderr, "Guest PIO mismatch: %u\n", value);
                goto cleanup;
            }
            saw_pio = true;
        } else if (run->exit_reason == KVM_EXIT_HLT) {
            saw_hlt = true;
            break;
        } else {
            fprintf(stderr, "Unexpected KVM exit: %u\n", run->exit_reason);
            goto cleanup;
        }
    }

    if (saw_pio && saw_hlt) {
        puts("MATRIXFLOW_NATIVE_KVM_GUEST_PASS pio=42 hlt=observed");
        result = 0;
    } else {
        fprintf(stderr, "Guest did not complete expected PIO/HLT sequence\n");
    }

cleanup:
    if (run_area != MAP_FAILED) {
        munmap(run_area, run_size);
    }
    if (vcpu_fd >= 0) {
        close(vcpu_fd);
    }
    if (guest_mem != MAP_FAILED) {
        munmap(guest_mem, GUEST_ARENA_SIZE);
    }
    if (vm_fd >= 0) {
        close(vm_fd);
    }
    if (kvm_fd >= 0) {
        close(kvm_fd);
    }
    return result;
}
#endif


#if defined(__aarch64__)
static int set_arm64_reg(int vcpu_fd, uint64_t id, uint64_t value) {
    struct kvm_one_reg reg = {.id = id, .addr = (uint64_t)(uintptr_t)&value};
    return ioctl(vcpu_fd, KVM_SET_ONE_REG, &reg);
}

static int run_guest(void) {
    int kvm_fd = -1, vm_fd = -1, vcpu_fd = -1, result = 1;
    void *guest_mem = MAP_FAILED, *run_area = MAP_FAILED;
    size_t run_size = 0;

    kvm_fd = open("/dev/kvm", O_RDWR | O_CLOEXEC);
    if (kvm_fd < 0) {
        fprintf(stderr, "KVM_UNAVAILABLE: %s\n", strerror(errno));
        return 77;
    }
    if (ioctl(kvm_fd, KVM_GET_API_VERSION, 0) != KVM_API_VERSION) {
        fprintf(stderr, "KVM_UNAVAILABLE: incompatible KVM API\n");
        goto cleanup;
    }
    vm_fd = ioctl(kvm_fd, KVM_CREATE_VM, 0);
    if (vm_fd < 0) {
        perror("KVM_CREATE_VM");
        goto cleanup;
    }

    guest_mem = mmap(NULL, GUEST_MEM_SIZE, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (guest_mem == MAP_FAILED) {
        perror("mmap guest memory");
        goto cleanup;
    }

    /* MOV X0,#42; MOV X1,#0x1000; STR X0,[X1]. The final store
       targets the first byte beyond the single 4 KiB RAM slot. */
    const uint32_t guest_code[] = {0xd2800540u, 0xd2820001u, 0xf9000020u};
    memcpy(guest_mem, guest_code, sizeof(guest_code));
    if (register_memory_region(vm_fd, 0, 0, GUEST_MEM_SIZE, guest_mem) < 0 ||
        register_memory_region(vm_fd, 1, GUEST_MEM_SIZE * 2u, GUEST_MEM_SIZE,
                               (uint8_t *)guest_mem + GUEST_MEM_SIZE * 2u) < 0) {
        perror("KVM_SET_USER_MEMORY_REGION");
        goto cleanup;
    }

    struct kvm_vcpu_init init;
    memset(&init, 0, sizeof(init));
    if (ioctl(vm_fd, KVM_ARM_PREFERRED_TARGET, &init) < 0) {
        perror("KVM_ARM_PREFERRED_TARGET");
        goto cleanup;
    }
    vcpu_fd = ioctl(vm_fd, KVM_CREATE_VCPU, 0);
    if (vcpu_fd < 0) {
        perror("KVM_CREATE_VCPU");
        goto cleanup;
    }
    if (ioctl(vcpu_fd, KVM_ARM_VCPU_INIT, &init) < 0) {
        perror("KVM_ARM_VCPU_INIT");
        goto cleanup;
    }

    int mmap_size = ioctl(kvm_fd, KVM_GET_VCPU_MMAP_SIZE, 0);
    if (mmap_size < (int)sizeof(struct kvm_run)) {
        fprintf(stderr, "KVM vCPU run mapping is smaller than struct kvm_run\\n");
        goto cleanup;
    }
    run_size = (size_t)mmap_size;
    run_area = mmap(NULL, run_size, PROT_READ | PROT_WRITE, MAP_SHARED, vcpu_fd, 0);
    if (run_area == MAP_FAILED) {
        perror("mmap kvm_run");
        goto cleanup;
    }

    const uint64_t reg_base = KVM_REG_ARM64 | KVM_REG_SIZE_U64 | KVM_REG_ARM_CORE;
    if (set_arm64_reg(vcpu_fd, reg_base | KVM_REG_ARM_CORE_REG(regs.pc), 0) < 0 ||
        set_arm64_reg(vcpu_fd, reg_base | KVM_REG_ARM_CORE_REG(regs.pstate), 0x3c5) < 0 ||
        set_arm64_reg(vcpu_fd, reg_base | KVM_REG_ARM_CORE_REG(regs.regs[0]), 0) < 0 ||
        set_arm64_reg(vcpu_fd, reg_base | KVM_REG_ARM_CORE_REG(regs.regs[1]), 0) < 0) {
        perror("KVM_SET_ONE_REG");
        goto cleanup;
    }

    struct kvm_run *run = (struct kvm_run *)run_area;
    bool saw_mmio = false;
    for (unsigned int exits = 0; exits < 8; ++exits) {
        if (ioctl(vcpu_fd, KVM_RUN, 0) < 0) {
            if (errno == EINTR) continue;
            perror("KVM_RUN");
            goto cleanup;
        }
        if (run->exit_reason == KVM_EXIT_MMIO) {
            uint64_t value = 0;
            if (run->mmio.phys_addr != GUEST_MEM_SIZE ||
                run->mmio.len != sizeof(value) ||
                run->mmio.is_write != 1) {
                fprintf(stderr, "Unexpected ARM64 guest MMIO exit\n");
                goto cleanup;
            }
            memcpy(&value, run->mmio.data, sizeof(value));
            if (value != 42) {
                fprintf(stderr, "ARM64 guest MMIO value mismatch: %llu\n",
                        (unsigned long long)value);
                goto cleanup;
            }
            saw_mmio = true;
            break;
        }
        fprintf(stderr, "Unexpected ARM64 KVM exit reason: %u\n", run->exit_reason);
        goto cleanup;
    }

    if (saw_mmio) {
        puts("MATRIXFLOW_NATIVE_KVM_GUEST_PASS arch=aarch64 mmio=42");
        result = 0;
    } else {
        fprintf(stderr, "ARM64 guest did not complete expected MMIO sequence\n");
    }

cleanup:
    if (run_area != MAP_FAILED) munmap(run_area, run_size);
    if (vcpu_fd >= 0) close(vcpu_fd);
    if (guest_mem != MAP_FAILED) munmap(guest_mem, GUEST_MEM_SIZE);
    if (vm_fd >= 0) close(vm_fd);
    if (kvm_fd >= 0) close(kvm_fd);
    return result;
}
#endif

int main(int argc, char **argv) {
    if (argc != 2) {
        usage(argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "--self-test") == 0) {
        return self_test();
    }
    if (strcmp(argv[1], "--probe") == 0) {
        return probe();
    }
    if (strcmp(argv[1], "--run") == 0) {
#if defined(__x86_64__) || defined(__aarch64__)
        return run_guest();
#else
        fprintf(stderr, "KVM_RUN_BACKEND_UNAVAILABLE: unsupported host architecture\n");
        return 77;
#endif
    }
    usage(argv[0]);
    return 2;
}
