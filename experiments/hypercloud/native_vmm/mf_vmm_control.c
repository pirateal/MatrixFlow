#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/kvm.h>
#if defined(__aarch64__)
#include <asm/kvm.h>
#endif
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/time.h>
#include <unistd.h>
#include "mf_vmm_abi.h"

#define MAX_MANAGED_VMS 64u
#define MAX_MANAGED_VCPUS 16u
#define MAX_TOTAL_GUEST_RAM (UINT64_C(1024) * 1024u * 1024u)
struct managed_backing { uint64_t token; uint64_t size; void *address; };
struct managed_slot { bool active; uint32_t slot; uint64_t gpa; uint64_t size; uint64_t token; };
struct managed_vcpu { bool active; bool completed; uint32_t id; int fd; void *run_area; size_t run_size; };
struct managed_vm {
    uint64_t id;
    int kvm_fd;
    int vm_fd;
    struct managed_backing backings[MF_VMM_ABI_MAX_BACKINGS];
    struct managed_slot slots[MF_VMM_ABI_MAX_MEMORY_SLOTS];
    struct managed_vcpu vcpus[MAX_MANAGED_VCPUS];
};
static struct managed_vm managed_vms[MAX_MANAGED_VMS];
static uint64_t next_vm_id = 1;
static uint64_t next_backing_token = 1;
static uint64_t total_guest_ram = 0;
static volatile sig_atomic_t stop_requested = 0;
static volatile sig_atomic_t kvm_run_timeout_signal = 0;
#define MF_VMM_VCPU_RUN_TIMEOUT_MS 2000u

static void kvm_run_timeout_handler(int signal_number) {
    (void)signal_number;
    kvm_run_timeout_signal = 1;
}

/* KVM_RUN is interruptible by a signal. Bound each entry so a faulty or
 * unexpectedly non-terminating guest cannot pin the control service forever.
 * The daemon is single-threaded; ITIMER_REAL is process-wide. */
static int kvm_run_bounded(int vcpu_fd, uint32_t timeout_ms) {
    if (timeout_ms == 0 || timeout_ms > 60000u) return -EINVAL;
    struct itimerval previous_timer;
    if (getitimer(ITIMER_REAL, &previous_timer) < 0) return -errno;
    if (previous_timer.it_value.tv_sec != 0 || previous_timer.it_value.tv_usec != 0)
        return -EBUSY;
    struct sigaction action, previous_action;
    memset(&action, 0, sizeof(action));
    action.sa_handler = kvm_run_timeout_handler;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGALRM, &action, &previous_action) < 0) return -errno;
    struct itimerval timer;
    memset(&timer, 0, sizeof(timer));
    timer.it_value.tv_sec = (time_t)(timeout_ms / 1000u);
    timer.it_value.tv_usec = (suseconds_t)((timeout_ms % 1000u) * 1000u);
    kvm_run_timeout_signal = 0;
    if (setitimer(ITIMER_REAL, &timer, NULL) < 0) {
        int error = errno;
        (void)sigaction(SIGALRM, &previous_action, NULL);
        return -error;
    }
    int result = ioctl(vcpu_fd, KVM_RUN, 0);
    int saved_errno = errno;
    struct itimerval disarm;
    memset(&disarm, 0, sizeof(disarm));
    (void)setitimer(ITIMER_REAL, &disarm, NULL);
    (void)sigaction(SIGALRM, &previous_action, NULL);
    if (kvm_run_timeout_signal) return -ETIMEDOUT;
    return result < 0 ? -saved_errno : 0;
}

#if defined(MF_VMM_FUZZ_NO_AUDIT)
#define audit_event(event, command, object_id, status) \
    ((void)(event), (void)(command), (void)(object_id), (void)(status))
#else
static void audit_event(const char *event, uint32_t command, uint64_t object_id, int status) {
    fprintf(stderr, "MATRIXFLOW_VMM_AUDIT event=%s command=%u object=%llu status=%d\n",
            event, command, (unsigned long long)object_id, status);
    fflush(stderr);
}
#endif

static struct managed_vm *find_vm(uint64_t id) {
    for (size_t i = 0; i < MAX_MANAGED_VMS; ++i)
        if (id != 0 && managed_vms[i].id == id) return &managed_vms[i];
    return NULL;
}
static struct managed_backing *find_backing(struct managed_vm *vm, uint64_t token) {
    for (size_t i = 0; i < MF_VMM_ABI_MAX_BACKINGS; ++i)
        if (token != 0 && vm->backings[i].token == token) return &vm->backings[i];
    return NULL;
}
static int vm_create(uint64_t *created_id) {
    size_t i;
    for (i = 0; i < MAX_MANAGED_VMS; ++i)
        if (managed_vms[i].id == 0) break;
    if (i == MAX_MANAGED_VMS) return -ENOSPC;
    int kvm_fd = open("/dev/kvm", O_RDWR | O_CLOEXEC);
    if (kvm_fd < 0) return -errno;
    int version = ioctl(kvm_fd, KVM_GET_API_VERSION, 0);
    if (version != KVM_API_VERSION) {
        int error = version < 0 ? errno : EPROTONOSUPPORT;
        close(kvm_fd);
        return -error;
    }
    int vm_fd = ioctl(kvm_fd, KVM_CREATE_VM, 0);
    if (vm_fd < 0) {
        int error = errno;
        close(kvm_fd);
        return -error;
    }
    uint64_t id = next_vm_id++;
    if (id == 0) id = next_vm_id++;
    memset(&managed_vms[i], 0, sizeof(managed_vms[i]));
    managed_vms[i].id = id;
    managed_vms[i].kvm_fd = kvm_fd;
    managed_vms[i].vm_fd = vm_fd;
    *created_id = id;
    return 0;
}
static int vm_destroy(uint64_t id) {
    struct managed_vm *vm = find_vm(id);
    if (vm == NULL) return -ENOENT;
    for (size_t i = 0; i < MAX_MANAGED_VCPUS; ++i) {
        struct managed_vcpu *vcpu = &vm->vcpus[i];
        if (!vcpu->active) continue;
        if (vcpu->run_area != NULL) (void)munmap(vcpu->run_area, vcpu->run_size);
        if (vcpu->fd >= 0) (void)close(vcpu->fd);
        memset(vcpu, 0, sizeof(*vcpu));
    }
    /* Closing the VM fd first removes all kernel references to userspace RAM. */
    close(vm->vm_fd);
    close(vm->kvm_fd);
    for (size_t i = 0; i < MF_VMM_ABI_MAX_BACKINGS; ++i)
        if (vm->backings[i].address != NULL) {
            (void)munmap(vm->backings[i].address, (size_t)vm->backings[i].size);
            if (vm->backings[i].size <= total_guest_ram)
                total_guest_ram -= vm->backings[i].size;
        }
    memset(vm, 0, sizeof(*vm));
    return 0;
}
static int ram_alloc(struct managed_vm *vm, uint64_t size, uint64_t *token_out) {
    if (size == 0 || size > MF_VMM_ABI_MAX_GUEST_RAM_PER_VM || size > SIZE_MAX)
        return -EINVAL;
    if (total_guest_ram > MAX_TOTAL_GUEST_RAM - size) return -ENOMEM;
    long page_value = sysconf(_SC_PAGESIZE);
    if (page_value <= 0) return -EINVAL;
    uint64_t page = (uint64_t)page_value;
    if ((page & (page - 1u)) != 0 || size % page != 0) return -EINVAL;
    size_t index;
    for (index = 0; index < MF_VMM_ABI_MAX_BACKINGS; ++index)
        if (vm->backings[index].token == 0) break;
    if (index == MF_VMM_ABI_MAX_BACKINGS) return -ENOSPC;
    uint64_t total = size;
    for (size_t i = 0; i < MF_VMM_ABI_MAX_BACKINGS; ++i) {
        if (vm->backings[i].token != 0) {
            if (vm->backings[i].size > MF_VMM_ABI_MAX_GUEST_RAM_PER_VM - total)
                return -ENOMEM;
            total += vm->backings[i].size;
        }
    }
    void *memory = mmap(NULL, (size_t)size, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED) return -errno;
    uint64_t token = next_backing_token++;
    if (token == 0) token = next_backing_token++;
    vm->backings[index].token = token;
    vm->backings[index].size = size;
    vm->backings[index].address = memory;
    total_guest_ram += size;
    *token_out = token;
    return 0;
}
static int ram_write(struct mf_vmm_abi_ram_write *message) {
    if (message->vm_id == 0 || message->backing_token == 0 ||
        message->data_size == 0 || message->data_size > MF_VMM_ABI_MAX_RAM_WRITE ||
        message->reserved != 0) return -EINVAL;
    struct managed_vm *vm = find_vm(message->vm_id);
    if (vm == NULL) return -ENOENT;
    struct managed_backing *backing = find_backing(vm, message->backing_token);
    if (backing == NULL) return -ENOENT;
    if (message->offset > backing->size ||
        message->data_size > backing->size - message->offset) return -ERANGE;
    memcpy((uint8_t *)backing->address + (size_t)message->offset,
           message->data, message->data_size);
    return 0;
}
static int ram_free(struct managed_vm *vm, uint64_t token) {
    struct managed_backing *backing = find_backing(vm, token);
    if (backing == NULL) return -ENOENT;
    for (size_t i = 0; i < MF_VMM_ABI_MAX_MEMORY_SLOTS; ++i)
        if (vm->slots[i].active && vm->slots[i].token == token) return -EBUSY;
    if (munmap(backing->address, (size_t)backing->size) < 0) return -errno;
    if (backing->size <= total_guest_ram) total_guest_ram -= backing->size;
    memset(backing, 0, sizeof(*backing));
    return 0;
}
static int memory_slot_set(struct mf_vmm_abi_memory_slot *message) {
    long page_value = sysconf(_SC_PAGESIZE);
    if (page_value <= 0 || !mf_vmm_abi_memory_slot_valid(message, (uint64_t)page_value))
        return -EINVAL;
    struct managed_vm *vm = find_vm(message->vm_id);
    if (vm == NULL) return -ENOENT;
    struct managed_backing *backing = find_backing(vm, message->backing_token);
    if (backing == NULL) return -ENOENT;
    if (message->memory_size > backing->size) return -EINVAL;
    uint64_t host_address = (uint64_t)(uintptr_t)backing->address;
    if (host_address > UINT64_MAX - message->memory_size) return -EOVERFLOW;
    if (vm->slots[message->slot].active) return -EEXIST;
    uint64_t end = message->guest_phys_addr + message->memory_size;
    for (size_t i = 0; i < MF_VMM_ABI_MAX_MEMORY_SLOTS; ++i) {
        const struct managed_slot *other = &vm->slots[i];
        if (!other->active) continue;
        if (other->token == message->backing_token) return -EEXIST;
        uint64_t other_end = other->gpa + other->size;
        if (message->guest_phys_addr < other_end && other->gpa < end) return -EEXIST;
    }
    struct kvm_userspace_memory_region region;
    memset(&region, 0, sizeof(region));
    region.slot = message->slot;
    region.guest_phys_addr = message->guest_phys_addr;
    region.memory_size = message->memory_size;
    region.userspace_addr = (uint64_t)(uintptr_t)backing->address;
    if (ioctl(vm->vm_fd, KVM_SET_USER_MEMORY_REGION, &region) < 0) return -errno;
    vm->slots[message->slot].active = true;
    vm->slots[message->slot].slot = message->slot;
    vm->slots[message->slot].gpa = message->guest_phys_addr;
    vm->slots[message->slot].size = message->memory_size;
    vm->slots[message->slot].token = message->backing_token;
    return 0;
}
static int memory_slot_remove(struct mf_vmm_abi_memory_slot *message) {
    if (message->vm_id == 0 || message->slot >= MF_VMM_ABI_MAX_MEMORY_SLOTS ||
        message->slot_flags != 0 || message->guest_phys_addr != 0 ||
        message->memory_size != 0 || message->backing_token != 0) return -EINVAL;
    struct managed_vm *vm = find_vm(message->vm_id);
    if (vm == NULL) return -ENOENT;
    struct managed_slot *slot = &vm->slots[message->slot];
    if (!slot->active) return -ENOENT;
    struct kvm_userspace_memory_region region;
    memset(&region, 0, sizeof(region));
    region.slot = slot->slot;
    region.guest_phys_addr = slot->gpa;
    if (ioctl(vm->vm_fd, KVM_SET_USER_MEMORY_REGION, &region) < 0) return -errno;
    memset(slot, 0, sizeof(*slot));
    return 0;
}

static struct managed_vcpu *find_vcpu(struct managed_vm *vm, uint32_t id) {
    if (id >= MAX_MANAGED_VCPUS) return NULL;
    struct managed_vcpu *vcpu = &vm->vcpus[id];
    return vcpu->active ? vcpu : NULL;
}

static int vcpu_stop(struct managed_vm *vm, uint32_t id) {
    if (id >= MAX_MANAGED_VCPUS) return -EINVAL;
    struct managed_vcpu *vcpu = find_vcpu(vm, id);
    if (vcpu == NULL) return -ENOENT;
    int status = 0;
    if (vcpu->run_area != NULL && munmap(vcpu->run_area, vcpu->run_size) < 0)
        status = -errno;
    if (vcpu->fd >= 0 && close(vcpu->fd) < 0 && status == 0) status = -errno;
    memset(vcpu, 0, sizeof(*vcpu));
    return status;
}

static int vcpu_create(struct managed_vm *vm, uint32_t id) {
    if (id >= MAX_MANAGED_VCPUS) return -EINVAL;
    if (find_vcpu(vm, id) != NULL) return -EEXIST;
    struct managed_slot *slot = &vm->slots[0];
    if (!slot->active || slot->gpa != 0) return -EINVAL;
    struct managed_backing *backing = find_backing(vm, slot->token);
    if (backing == NULL || backing->size < slot->size) return -EINVAL;
    long page_value = sysconf(_SC_PAGESIZE);
    if (page_value <= 0) return -EINVAL;
    uint64_t page = (uint64_t)page_value;
    int fd = -1;
    void *run_area = MAP_FAILED;
    size_t run_size = 0;
    int status = 0;
#if defined(__x86_64__)
    (void)page;
    const uint8_t guest_code[] = {0xb0, 0x2a, 0xe6, 0xf1, 0xf4};
    memcpy(backing->address, guest_code, sizeof(guest_code));
    fd = ioctl(vm->vm_fd, KVM_CREATE_VCPU, id);
    if (fd < 0) return -errno;
    int mmap_size = ioctl(vm->kvm_fd, KVM_GET_VCPU_MMAP_SIZE, 0);
    if (mmap_size < (int)sizeof(struct kvm_run)) { status = -EINVAL; goto create_cleanup; }
    run_size = (size_t)mmap_size;
    run_area = mmap(NULL, run_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (run_area == MAP_FAILED) { status = -errno; goto create_cleanup; }
    struct kvm_sregs sregs;
    if (ioctl(fd, KVM_GET_SREGS, &sregs) < 0) { status = -errno; goto create_cleanup; }
    sregs.cs.base = 0;
    sregs.cs.selector = 0;
    if (ioctl(fd, KVM_SET_SREGS, &sregs) < 0) { status = -errno; goto create_cleanup; }
    struct kvm_regs regs = {.rip = 0, .rflags = 0x2};
    if (ioctl(fd, KVM_SET_REGS, &regs) < 0) { status = -errno; goto create_cleanup; }
#elif defined(__aarch64__)
    if (page > UINT16_MAX) return -EOPNOTSUPP;
    struct kvm_vcpu_init init;
    memset(&init, 0, sizeof(init));
    if (ioctl(vm->kvm_fd, KVM_ARM_PREFERRED_TARGET, &init) < 0) return -errno;
    fd = ioctl(vm->vm_fd, KVM_CREATE_VCPU, id);
    if (fd < 0) return -errno;
    if (ioctl(fd, KVM_ARM_VCPU_INIT, &init) < 0) { status = -errno; goto create_cleanup; }
    int mmap_size = ioctl(vm->kvm_fd, KVM_GET_VCPU_MMAP_SIZE, 0);
    if (mmap_size < (int)sizeof(struct kvm_run)) { status = -EINVAL; goto create_cleanup; }
    run_size = (size_t)mmap_size;
    run_area = mmap(NULL, run_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (run_area == MAP_FAILED) { status = -errno; goto create_cleanup; }
    const uint32_t guest_code[] = {0xd2800540u,
        (uint32_t)(0xd2800001u | ((uint32_t)page << 5)), 0xf9000020u};
    memcpy(backing->address, guest_code, sizeof(guest_code));
    const uint64_t reg_base = KVM_REG_ARM64 | KVM_REG_SIZE_U64 | KVM_REG_ARM_CORE;
    uint64_t reg_value = 0;
    struct kvm_one_reg reg = {.id = reg_base | KVM_REG_ARM_CORE_REG(regs.pc),
                              .addr = (uint64_t)(uintptr_t)&reg_value};
    if (ioctl(fd, KVM_SET_ONE_REG, &reg) < 0) { status = -errno; goto create_cleanup; }
    reg_value = 0x3c5;
    reg.id = reg_base | KVM_REG_ARM_CORE_REG(regs.pstate);
    if (ioctl(fd, KVM_SET_ONE_REG, &reg) < 0) { status = -errno; goto create_cleanup; }
    reg_value = 0;
    reg.id = reg_base | KVM_REG_ARM_CORE_REG(regs.regs[0]);
    if (ioctl(fd, KVM_SET_ONE_REG, &reg) < 0) { status = -errno; goto create_cleanup; }
    reg.id = reg_base | KVM_REG_ARM_CORE_REG(regs.regs[1]);
    if (ioctl(fd, KVM_SET_ONE_REG, &reg) < 0) { status = -errno; goto create_cleanup; }
#else
    (void)page;
    return -ENOTSUP;
#endif
    vm->vcpus[id] = (struct managed_vcpu){
        .active = true, .completed = false, .id = id, .fd = fd,
        .run_area = run_area, .run_size = run_size
    };
    return 0;

create_cleanup:
    if (run_area != MAP_FAILED) (void)munmap(run_area, run_size);
    if (fd >= 0) (void)close(fd);
    return status;
}

static int vcpu_run(struct managed_vm *vm, uint32_t id,
                    uint64_t *observed_value, uint64_t *observed_exits) {
    struct managed_vcpu *vcpu = find_vcpu(vm, id);
    if (vcpu == NULL) return -ENOENT;
    if (vcpu->completed) return -EALREADY;
    struct kvm_run *run = (struct kvm_run *)vcpu->run_area;
    uint64_t value = 0, exits = 0;
#if defined(__x86_64__)
    bool saw_pio = false, saw_hlt = false;
    for (unsigned int i = 0; i < 8; ++i) {
        int run_status = kvm_run_bounded(vcpu->fd, MF_VMM_VCPU_RUN_TIMEOUT_MS);
if (run_status != 0) {
    if (run_status == -EINTR) continue;
    return run_status;
}
        ++exits;
        if (run->exit_reason == KVM_EXIT_IO) {
            if (run->io.direction != KVM_EXIT_IO_OUT || run->io.port != 0x00f1u ||
                run->io.size != 1 || run->io.count != 1 ||
                run->io.data_offset < sizeof(*run) ||
                run->io.data_offset > vcpu->run_size - sizeof(uint8_t)) return -EPROTO;
            value = *((uint8_t *)vcpu->run_area + run->io.data_offset);
            if (value != 42) return -EIO;
            saw_pio = true;
        } else if (run->exit_reason == KVM_EXIT_HLT) {
            saw_hlt = true;
            break;
        } else return -EPROTO;
    }
    if (!saw_pio || !saw_hlt) return -ETIMEDOUT;
#elif defined(__aarch64__)
    bool saw_mmio = false;
    for (unsigned int i = 0; i < 8; ++i) {
        int run_status = kvm_run_bounded(vcpu->fd, MF_VMM_VCPU_RUN_TIMEOUT_MS);
if (run_status != 0) {
    if (run_status == -EINTR) continue;
    return run_status;
}
        ++exits;
        if (run->exit_reason != KVM_EXIT_MMIO || run->mmio.phys_addr !=
            (uint64_t)sysconf(_SC_PAGESIZE) || run->mmio.len != sizeof(uint64_t) ||
            run->mmio.is_write != 1) return -EPROTO;
        memcpy(&value, run->mmio.data, sizeof(value));
        if (value != 42) return -EIO;
        saw_mmio = true;
        break;
    }
    if (!saw_mmio) return -ETIMEDOUT;
#else
    return -ENOTSUP;
#endif
    vcpu->completed = true;
    *observed_value = value;
    *observed_exits = exits;
    return 0;
}

static int run_demo_guest(struct managed_vm *vm, uint64_t *observed_value,
                          uint64_t *observed_exits) {
    long page_value = sysconf(_SC_PAGESIZE);
    if (page_value <= 0) return -EINVAL;
    uint64_t page = (uint64_t)page_value;
    uint64_t token = 0;
    int status = ram_alloc(vm, page, &token);
    if (status != 0) return status;
    struct mf_vmm_abi_memory_slot slot;
    memset(&slot, 0, sizeof(slot));
    mf_vmm_abi_header_init(&slot.header, MF_VMM_ABI_CMD_MEMORY_SLOT_SET, sizeof(slot));
    slot.vm_id = vm->id;
    slot.slot = 0;
    slot.guest_phys_addr = 0;
    slot.memory_size = page;
    slot.backing_token = token;
    status = memory_slot_set(&slot);
    if (status != 0) {
        (void)ram_free(vm, token);
        return status;
    }

    int vcpu_fd = -1;
    void *run_area = MAP_FAILED;
    size_t run_size = 0;
    uint64_t value = 0;
    uint64_t exits_seen = 0;
#if defined(__x86_64__)
    vcpu_fd = ioctl(vm->vm_fd, KVM_CREATE_VCPU, 0);
    if (vcpu_fd < 0) { status = -errno; goto demo_cleanup; }
    int mmap_size = ioctl(vm->kvm_fd, KVM_GET_VCPU_MMAP_SIZE, 0);
    if (mmap_size < (int)sizeof(struct kvm_run)) { status = -EINVAL; goto demo_cleanup; }
    run_size = (size_t)mmap_size;
    run_area = mmap(NULL, run_size, PROT_READ | PROT_WRITE, MAP_SHARED, vcpu_fd, 0);
    if (run_area == MAP_FAILED) { status = -errno; goto demo_cleanup; }
    struct kvm_sregs sregs;
    if (ioctl(vcpu_fd, KVM_GET_SREGS, &sregs) < 0) { status = -errno; goto demo_cleanup; }
    sregs.cs.base = 0;
    sregs.cs.selector = 0;
    if (ioctl(vcpu_fd, KVM_SET_SREGS, &sregs) < 0) { status = -errno; goto demo_cleanup; }
    struct kvm_regs regs = {.rip = 0, .rflags = 0x2};
    if (ioctl(vcpu_fd, KVM_SET_REGS, &regs) < 0) { status = -errno; goto demo_cleanup; }
    const uint8_t guest_code[] = {0xb0, 0x2a, 0xe6, 0xf1, 0xf4};
    struct managed_backing *backing = find_backing(vm, token);
    if (backing == NULL) { status = -ENOENT; goto demo_cleanup; }
    memcpy(backing->address, guest_code, sizeof(guest_code));
    struct kvm_run *run = (struct kvm_run *)run_area;
    bool saw_pio = false, saw_hlt = false;
    for (unsigned int i = 0; i < 8; ++i) {
        int run_status = kvm_run_bounded(vcpu_fd, MF_VMM_VCPU_RUN_TIMEOUT_MS);
if (run_status != 0) {
    if (run_status == -EINTR) continue;
    status = run_status; goto demo_cleanup;
}
        ++exits_seen;
        if (run->exit_reason == KVM_EXIT_IO) {
            if (run->io.direction != KVM_EXIT_IO_OUT || run->io.port != 0x00f1u ||
                run->io.size != 1 || run->io.count != 1 ||
                run->io.data_offset < sizeof(*run) ||
                run->io.data_offset > run_size - sizeof(uint8_t)) {
                status = -EPROTO; goto demo_cleanup;
            }
            value = *((uint8_t *)run_area + run->io.data_offset);
            if (value != 42) { status = -EIO; goto demo_cleanup; }
            saw_pio = true;
        } else if (run->exit_reason == KVM_EXIT_HLT) {
            saw_hlt = true;
            break;
        } else {
            status = -EPROTO; goto demo_cleanup;
        }
    }
    status = (saw_pio && saw_hlt) ? 0 : -ETIMEDOUT;
#elif defined(__aarch64__)
    {
        struct kvm_vcpu_init init;
        memset(&init, 0, sizeof(init));
        if (ioctl(vm->kvm_fd, KVM_ARM_PREFERRED_TARGET, &init) < 0) {
            status = -errno; goto demo_cleanup;
        }
        vcpu_fd = ioctl(vm->vm_fd, KVM_CREATE_VCPU, 0);
        if (vcpu_fd < 0) { status = -errno; goto demo_cleanup; }
        if (ioctl(vcpu_fd, KVM_ARM_VCPU_INIT, &init) < 0) {
            status = -errno; goto demo_cleanup;
        }
        int mmap_size = ioctl(vm->kvm_fd, KVM_GET_VCPU_MMAP_SIZE, 0);
        if (mmap_size < (int)sizeof(struct kvm_run)) { status = -EINVAL; goto demo_cleanup; }
        run_size = (size_t)mmap_size;
        run_area = mmap(NULL, run_size, PROT_READ | PROT_WRITE, MAP_SHARED, vcpu_fd, 0);
        if (run_area == MAP_FAILED) { status = -errno; goto demo_cleanup; }
        if (page > UINT16_MAX) { status = -EOPNOTSUPP; goto demo_cleanup; }
        const uint32_t guest_code[] = {0xd2800540u,
            (uint32_t)(0xd2800001u | ((uint32_t)page << 5)), 0xf9000020u};
        struct managed_backing *backing = find_backing(vm, token);
        if (backing == NULL) { status = -ENOENT; goto demo_cleanup; }
        memcpy(backing->address, guest_code, sizeof(guest_code));
        const uint64_t reg_base = KVM_REG_ARM64 | KVM_REG_SIZE_U64 | KVM_REG_ARM_CORE;
        uint64_t reg_value = 0;
        struct kvm_one_reg reg = {.id = reg_base | KVM_REG_ARM_CORE_REG(regs.pc),
                                  .addr = (uint64_t)(uintptr_t)&reg_value};
        if (ioctl(vcpu_fd, KVM_SET_ONE_REG, &reg) < 0) { status = -errno; goto demo_cleanup; }
        reg_value = 0x3c5;
        reg.id = reg_base | KVM_REG_ARM_CORE_REG(regs.pstate);
        if (ioctl(vcpu_fd, KVM_SET_ONE_REG, &reg) < 0) { status = -errno; goto demo_cleanup; }
        reg_value = 0;
        reg.id = reg_base | KVM_REG_ARM_CORE_REG(regs.regs[0]);
        if (ioctl(vcpu_fd, KVM_SET_ONE_REG, &reg) < 0) { status = -errno; goto demo_cleanup; }
        reg.id = reg_base | KVM_REG_ARM_CORE_REG(regs.regs[1]);
        if (ioctl(vcpu_fd, KVM_SET_ONE_REG, &reg) < 0) { status = -errno; goto demo_cleanup; }
        struct kvm_run *run = (struct kvm_run *)run_area;
        bool saw_mmio = false;
        for (unsigned int i = 0; i < 8; ++i) {
            int run_status = kvm_run_bounded(vcpu_fd, MF_VMM_VCPU_RUN_TIMEOUT_MS);
if (run_status != 0) {
    if (run_status == -EINTR) continue;
    status = run_status; goto demo_cleanup;
}
            ++exits_seen;
            if (run->exit_reason != KVM_EXIT_MMIO || run->mmio.phys_addr != page ||
                run->mmio.len != sizeof(uint64_t) || run->mmio.is_write != 1) {
                status = -EPROTO; goto demo_cleanup;
            }
            memcpy(&value, run->mmio.data, sizeof(value));
            if (value != 42) { status = -EIO; goto demo_cleanup; }
            saw_mmio = true;
            break;
        }
        status = saw_mmio ? 0 : -ETIMEDOUT;
    }
#else
    status = -ENOTSUP;
#endif

demo_cleanup:
    if (run_area != MAP_FAILED) (void)munmap(run_area, run_size);
    if (vcpu_fd >= 0) (void)close(vcpu_fd);
    mf_vmm_abi_header_init(&slot.header, MF_VMM_ABI_CMD_MEMORY_SLOT_REMOVE, sizeof(slot));
    slot.guest_phys_addr = 0;
    slot.memory_size = 0;
    slot.backing_token = 0;
    int remove_status = memory_slot_remove(&slot);
    if (remove_status == 0) {
        int free_status = ram_free(vm, token);
        if (status == 0 && free_status != 0) status = free_status;
    } else if (status == 0) {
        status = remove_status;
    }
    if (status == 0) {
        *observed_value = value;
        *observed_exits = exits_seen;
    }
    return status;
}

static void vm_destroy_all(void) {
    for (size_t i = 0; i < MAX_MANAGED_VMS; ++i)
        if (managed_vms[i].id != 0) (void)vm_destroy(managed_vms[i].id);
}
static void request_stop(int signal_number) {
    (void)signal_number;
    stop_requested = 1;
}
static int read_full(int fd, void *buffer, size_t length) {
    uint8_t *p = buffer;
    size_t done = 0;
    while (done < length) {
        ssize_t n = read(fd, p + done, length - done);
        if (n == 0) return done == 0 ? 0 : -1;
        if (n < 0) { if (errno == EINTR) continue; return -1; }
        done += (size_t)n;
    }
    return 1;
}
static int write_full(int fd, const void *buffer, size_t length) {
    const uint8_t *p = buffer;
    size_t done = 0;
    while (done < length) {
        ssize_t n = send(fd, p + done, length - done, MSG_NOSIGNAL);
        if (n < 0) { if (errno == EINTR) continue; return -1; }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}
static uint64_t capabilities(void) {
    uint64_t caps = MF_VMM_ABI_CAP_MEMORY_SLOTS | MF_VMM_ABI_CAP_MANAGED_VCPU;
#if defined(__x86_64__)
    caps |= MF_VMM_ABI_CAP_X86_64 | MF_VMM_ABI_CAP_PIO;
#elif defined(__aarch64__)
    caps |= MF_VMM_ABI_CAP_ARM64 | MF_VMM_ABI_CAP_MMIO;
#endif
    int fd = open("/dev/kvm", O_RDWR | O_CLOEXEC);
    if (fd >= 0) {
        int version = ioctl(fd, KVM_GET_API_VERSION, 0);
        if (version == KVM_API_VERSION) caps |= MF_VMM_ABI_CAP_KVM;
        close(fd);
    }
    return caps;
}
static int serve_client(int fd) {
    union {
        struct mf_vmm_abi_request request;
        struct mf_vmm_abi_memory_slot memory_slot;
        struct mf_vmm_abi_ram_write ram_write;
    } input;
    memset(&input, 0, sizeof(input));
    int got = read_full(fd, &input.request.header, sizeof(input.request.header));
    if (got <= 0) return got == 0 ? 0 : -1;
    uint32_t command = input.request.header.command;
    uint32_t expected_size = (command == MF_VMM_ABI_CMD_MEMORY_SLOT_SET ||
                              command == MF_VMM_ABI_CMD_MEMORY_SLOT_REMOVE) ?
                             (uint32_t)sizeof(input.memory_slot) :
                             command == MF_VMM_ABI_CMD_RAM_WRITE ?
                             (uint32_t)sizeof(input.ram_write) :
                             (uint32_t)sizeof(input.request);
    if (input.request.header.struct_size != expected_size) {
        audit_event("reject_size", command, 0, -EPROTO);
        return -1;
    }
    if (read_full(fd, ((uint8_t *)&input) + sizeof(input.request.header),
                  expected_size - sizeof(input.request.header)) != 1) {
        audit_event("reject_truncated", command, 0, -EPROTO);
        return -1;
    }

    struct mf_vmm_abi_result response;
    memset(&response, 0, sizeof(response));
    mf_vmm_abi_header_init(&response.header, command, sizeof(response));
    if (command == MF_VMM_ABI_CMD_RAM_WRITE) {
        if (!mf_vmm_abi_header_valid(&input.ram_write.header, command,
                                     sizeof(input.ram_write))) {
            response.status = -EPROTO;
        } else {
            response.status = ram_write(&input.ram_write);
            response.value0 = input.ram_write.data_size;
        }
    } else if (command == MF_VMM_ABI_CMD_MEMORY_SLOT_SET ||
        command == MF_VMM_ABI_CMD_MEMORY_SLOT_REMOVE) {
        if (!mf_vmm_abi_header_valid(&input.memory_slot.header, command,
                                     sizeof(input.memory_slot))) {
            response.status = -EPROTO;
        } else if (command == MF_VMM_ABI_CMD_MEMORY_SLOT_SET) {
            response.status = memory_slot_set(&input.memory_slot);
        } else {
            response.status = memory_slot_remove(&input.memory_slot);
        }
    } else {
        struct mf_vmm_abi_request *request = &input.request;
        if (!mf_vmm_abi_header_valid(&request->header, command, sizeof(*request))) {
            response.status = -EPROTO;
        } else if (command == MF_VMM_ABI_CMD_VM_CREATE) {
            if (request->object_id != 0 || request->arg0 != 0 || request->arg1 != 0)
                response.status = -EINVAL;
            else response.status = vm_create(&response.value0);
        } else if (command == MF_VMM_ABI_CMD_VM_DESTROY) {
            if (request->object_id == 0 || request->arg0 != 0 || request->arg1 != 0)
                response.status = -EINVAL;
            else response.status = vm_destroy(request->object_id);
        } else if (command == MF_VMM_ABI_CMD_QUERY) {
            if (request->object_id != 0 || request->arg0 != 0 || request->arg1 != 0)
                response.status = -EINVAL;
            else {
                response.status = 0;
                response.value0 = capabilities();
                response.value1 = MF_VMM_ABI_MAX_MEMORY_SLOTS;
            }
        } else if (command == MF_VMM_ABI_CMD_RAM_ALLOC) {
            struct managed_vm *vm = find_vm(request->object_id);
            if (vm == NULL) response.status = -ENOENT;
            else if (request->arg1 != 0) response.status = -EINVAL;
            else {
                response.status = ram_alloc(vm, request->arg0, &response.value0);
                if (response.status == 0) response.value1 = request->arg0;
            }
        } else if (command == MF_VMM_ABI_CMD_RAM_FREE) {
            struct managed_vm *vm = find_vm(request->object_id);
            if (vm == NULL) response.status = -ENOENT;
            else if (request->arg1 != 0 || request->arg0 == 0) response.status = -EINVAL;
            else response.status = ram_free(vm, request->arg0);
        } else if (command == MF_VMM_ABI_CMD_VCPU_CREATE ||
                   command == MF_VMM_ABI_CMD_VCPU_RUN ||
                   command == MF_VMM_ABI_CMD_VCPU_STOP) {
            struct managed_vm *vm = find_vm(request->object_id);
            if (vm == NULL) response.status = -ENOENT;
            else if (request->arg0 >= MAX_MANAGED_VCPUS || request->arg1 != 0)
                response.status = -EINVAL;
            else if (command == MF_VMM_ABI_CMD_VCPU_CREATE) {
                response.status = vcpu_create(vm, (uint32_t)request->arg0);
                if (response.status == 0) response.value0 = request->arg0;
            } else if (command == MF_VMM_ABI_CMD_VCPU_RUN) {
                response.status = vcpu_run(vm, (uint32_t)request->arg0,
                                           &response.value0, &response.value1);
            } else {
                response.status = vcpu_stop(vm, (uint32_t)request->arg0);
            }
        } else if (command == MF_VMM_ABI_CMD_VM_RUN_DEMO) {
            struct managed_vm *vm = find_vm(request->object_id);
            if (vm == NULL) response.status = -ENOENT;
            else if (request->arg0 != 0 || request->arg1 != 0) response.status = -EINVAL;
            else response.status = run_demo_guest(vm, &response.value0, &response.value1);
        } else {
            response.status = -ENOTSUP;
        }
    }
    uint64_t object_id = command == MF_VMM_ABI_CMD_RAM_WRITE ? input.ram_write.vm_id :
                         command == MF_VMM_ABI_CMD_MEMORY_SLOT_SET ||
                         command == MF_VMM_ABI_CMD_MEMORY_SLOT_REMOVE ?
                         input.memory_slot.vm_id : input.request.object_id;
    audit_event(response.status == 0 ? "request_ok" : "request_error",
                command, object_id, response.status);
    return write_full(fd, &response, sizeof(response));
}
static int accept_one_client(int server) {
    int client = accept4(server, NULL, NULL, SOCK_CLOEXEC);
    if (client < 0) return -errno;
    struct timeval client_timeout = {.tv_sec = 5, .tv_usec = 0};
    (void)setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &client_timeout, sizeof(client_timeout));
    (void)setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &client_timeout, sizeof(client_timeout));
#if defined(SO_PEERCRED)
    struct ucred peer;
    socklen_t peer_len = sizeof(peer);
    if (getsockopt(client, SOL_SOCKET, SO_PEERCRED, &peer, &peer_len) < 0 ||
        peer.uid != geteuid()) {
        audit_event("reject_peer", 0, 0, -EACCES);
        close(client);
        return 0;
    }
#endif
    (void)serve_client(client);
    close(client);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3 || strcmp(argv[1], "--serve") != 0) {
        fprintf(stderr, "Usage: %s --serve SOCKET_PATH\n", argv[0]);
        return 2;
    }
    const char *path = argv[2];
    if (strlen(path) == 0 || strlen(path) >= sizeof(((struct sockaddr_un *)0)->sun_path)) {
        fprintf(stderr, "invalid Unix socket path\n");
        return 2;
    }
    struct stat st;
    if (lstat(path, &st) == 0 || errno != ENOENT) {
        fprintf(stderr, "refusing to replace an existing socket path\n");
        return 1;
    }
    int server = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (server < 0) { perror("socket"); return 1; }
    struct sockaddr_un address;
    memset(&address, 0, sizeof(address));
    address.sun_family = AF_UNIX;
    memcpy(address.sun_path, path, strlen(path) + 1u);
    if (bind(server, (struct sockaddr *)&address, sizeof(address)) < 0) {
        perror("bind");
        close(server);
        return 1;
    }
    struct stat owned_socket;
    if (lstat(path, &owned_socket) < 0 || !S_ISSOCK(owned_socket.st_mode)) {
        perror("lstat bound socket");
        close(server);
        unlink(path);
        return 1;
    }
    if (chmod(path, S_IRUSR | S_IWUSR) < 0 || listen(server, 8) < 0) {
        perror("chmod/listen");
        close(server);
        unlink(path);
        return 1;
    }
    struct sigaction stop_action;
    memset(&stop_action, 0, sizeof(stop_action));
    stop_action.sa_handler = request_stop;
    sigemptyset(&stop_action.sa_mask);
    stop_action.sa_flags = 0;
    (void)sigaction(SIGTERM, &stop_action, NULL);
    (void)sigaction(SIGINT, &stop_action, NULL);
    printf("MATRIXFLOW_NATIVE_VMM_CONTROL_READY path=%s mode=0600\n", path);
    fflush(stdout);
    while (!stop_requested) {
        int accept_status = accept_one_client(server);
        if (accept_status == -EINTR && stop_requested) break;
        if (accept_status == -EINTR) continue;
        if (accept_status != 0) {
            errno = -accept_status;
            perror("accept");
            break;
        }
    }
    close(server);
    vm_destroy_all();
    struct stat current_socket;
    if (lstat(path, &current_socket) == 0 && S_ISSOCK(current_socket.st_mode) &&
        current_socket.st_dev == owned_socket.st_dev &&
        current_socket.st_ino == owned_socket.st_ino) {
        unlink(path);
    }
    return stop_requested ? 0 : 1;
}
