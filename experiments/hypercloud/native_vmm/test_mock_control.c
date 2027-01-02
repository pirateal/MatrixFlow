#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/kvm.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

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
#define main mf_vmm_control_program_main
#include "mf_vmm_control.c"
#undef main
#undef munmap
#undef mmap
#undef ioctl
#undef close
#undef open

static unsigned int set_region_calls;
static unsigned int remove_region_calls;
static unsigned int unmap_calls;
static unsigned int close_calls;
static bool bad_region;
static bool vm_fd_closed;
static bool mock_run_hang;
static struct kvm_run *mock_run_area;
static unsigned int mock_run_count;
static uintptr_t registered_host_addr;
static int next_mock_vcpu_fd = 12;
struct mock_vcpu_area { int fd; struct kvm_run *area; unsigned int run_count; };
static struct mock_vcpu_area mock_vcpu_areas[MF_VMM_ABI_MAX_MEMORY_SLOTS];

static int mock_open(const char *path, int flags, ...) {
    (void)flags;
    if (strcmp(path, "/dev/kvm") == 0) return 10;
    errno = ENOENT;
    return -1;
}
static int mock_close(int fd) {
    ++close_calls;
    if (fd == 11) vm_fd_closed = true;
    return 0;
}
static int mock_ioctl(int fd, unsigned long request, ...) {
    (void)fd;
    if (request == KVM_GET_API_VERSION) return KVM_API_VERSION;
    if (request == KVM_CREATE_VM) return 11;
    if (request == KVM_CREATE_VCPU) return next_mock_vcpu_fd++;
    if (request == KVM_GET_VCPU_MMAP_SIZE) return 8192;
    if (request == KVM_RUN) {
        if (mock_run_hang) { (void)pause(); errno = EINTR; return -1; }
        struct mock_vcpu_area *vcpu_area = NULL;
        for (size_t i = 0; i < MF_VMM_ABI_MAX_MEMORY_SLOTS; ++i)
            if (mock_vcpu_areas[i].fd == fd && mock_vcpu_areas[i].area != NULL) {
                vcpu_area = &mock_vcpu_areas[i]; break;
            }
        if (vcpu_area == NULL) { errno = EFAULT; return -1; }
        mock_run_area = vcpu_area->area;
#if defined(__x86_64__)
        if (vcpu_area->run_count++ == 0) {
            mock_run_area->exit_reason = KVM_EXIT_IO;
            mock_run_area->io.direction = KVM_EXIT_IO_OUT;
            mock_run_area->io.port = 0x00f1u;
            mock_run_area->io.size = 1;
            mock_run_area->io.count = 1;
            mock_run_area->io.data_offset = sizeof(struct kvm_run);
            *((uint8_t *)mock_run_area + sizeof(struct kvm_run)) = 42;
        } else mock_run_area->exit_reason = KVM_EXIT_HLT;
#elif defined(__aarch64__)
        mock_run_area->exit_reason = KVM_EXIT_MMIO;
        mock_run_area->mmio.phys_addr = 4096;
        mock_run_area->mmio.len = 8;
        mock_run_area->mmio.is_write = 1;
        uint64_t value = 42;
        memcpy(mock_run_area->mmio.data, &value, sizeof(value));
        ++vcpu_area->run_count;
#endif
        ++mock_run_count;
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
    if (request == KVM_SET_SREGS || request == KVM_SET_REGS) return 0;
#if defined(__aarch64__)
    if (request == KVM_ARM_PREFERRED_TARGET) {
        struct kvm_vcpu_init *init = arg;
#ifdef KVM_ARM_TARGET_GENERIC_V8
        init->target = KVM_ARM_TARGET_GENERIC_V8;
#endif
        return 0;
    }
    if (request == KVM_ARM_VCPU_INIT || request == KVM_SET_ONE_REG) return 0;
#endif
    if (request == KVM_SET_USER_MEMORY_REGION) {
        const struct kvm_userspace_memory_region *region = arg;
        if (region->slot >= MF_VMM_ABI_MAX_MEMORY_SLOTS) {
            fprintf(stderr, "mock invalid slot index=%u\n", region->slot);
            bad_region = true;
            errno = EINVAL;
            return -1;
        }
        if (region->memory_size == 0) {
            ++remove_region_calls;
            registered_host_addr = 0;
            return 0;
        }
        if (region->guest_phys_addr != 0 || region->memory_size != 4096 ||
            region->userspace_addr == 0 || (region->userspace_addr % 4096) != 0) {
            fprintf(stderr, "mock invalid region slot=%u gpa=%llu size=%llu host=%llu\n", region->slot, (unsigned long long)region->guest_phys_addr, (unsigned long long)region->memory_size, (unsigned long long)region->userspace_addr);
            bad_region = true;
            errno = EINVAL;
            return -1;
        }
        ++set_region_calls;
        registered_host_addr = (uintptr_t)region->userspace_addr;
        return 0;
    }
    errno = ENOTTY;
    return -1;
}
static void *mock_mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
    (void)addr; (void)prot; (void)flags; (void)fd; (void)offset;
    void *memory = NULL;
    if (posix_memalign(&memory, 4096, length) != 0) {
        errno = ENOMEM;
        return MAP_FAILED;
    }
    memset(memory, 0, length);
    if ((flags & MAP_SHARED) != 0 && fd >= 12) {
        size_t i;
        for (i = 0; i < MF_VMM_ABI_MAX_MEMORY_SLOTS; ++i)
            if (mock_vcpu_areas[i].area == NULL) break;
        if (i == MF_VMM_ABI_MAX_MEMORY_SLOTS) { free(memory); errno = ENOSPC; return MAP_FAILED; }
        mock_vcpu_areas[i].fd = fd;
        mock_vcpu_areas[i].area = (struct kvm_run *)memory;
        mock_vcpu_areas[i].run_count = 0;
        mock_run_area = (struct kvm_run *)memory;
    }
    return memory;
}
static int mock_munmap(void *addr, size_t length) {
    (void)length;
    ++unmap_calls;
    if (addr == (void *)mock_run_area) mock_run_area = NULL;
    for (size_t i = 0; i < MF_VMM_ABI_MAX_MEMORY_SLOTS; ++i)
        if ((void *)mock_vcpu_areas[i].area == addr) memset(&mock_vcpu_areas[i], 0, sizeof(mock_vcpu_areas[i]));
    if (!vm_fd_closed && registered_host_addr == (uintptr_t)addr) {
        fprintf(stderr, "mock unmap of live registered backing %p\n", addr);
        bad_region = true; /* never unmap memory still registered with live KVM */
    }
    free(addr);
    return 0;
}
struct serve_args { int fd; };
static void *serve_thread(void *opaque) {
    struct serve_args *args = opaque;
    (void)serve_client(args->fd);
    close(args->fd);
    return NULL;
}
static int exchange(const void *message, size_t message_size,
                    struct mf_vmm_abi_result *response) {
    int pair[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, pair) < 0) return -1;
    struct serve_args args = {.fd = pair[1]};
    pthread_t thread;
    if (pthread_create(&thread, NULL, serve_thread, &args) != 0) {
        close(pair[0]); close(pair[1]); return -1;
    }
    size_t sent = 0;
    while (sent < message_size) {
        ssize_t n = write(pair[0], (const uint8_t *)message + sent, message_size - sent);
        if (n <= 0) { close(pair[0]); pthread_join(thread, NULL); return -1; }
        sent += (size_t)n;
    }
    shutdown(pair[0], SHUT_WR);
    size_t received = 0;
    while (received < sizeof(*response)) {
        ssize_t n = read(pair[0], (uint8_t *)response + received, sizeof(*response) - received);
        if (n <= 0) { close(pair[0]); pthread_join(thread, NULL); return -1; }
        received += (size_t)n;
    }
    close(pair[0]);
    pthread_join(thread, NULL);
    return 0;
}
static void request_init(struct mf_vmm_abi_request *r, uint32_t command,
                         uint64_t object_id, uint64_t arg0, uint64_t arg1) {
    memset(r, 0, sizeof(*r));
    mf_vmm_abi_header_init(&r->header, command, sizeof(*r));
    r->object_id = object_id; r->arg0 = arg0; r->arg1 = arg1;
}
static void slot_init(struct mf_vmm_abi_memory_slot *s, uint32_t command,
                      uint64_t vm_id, uint32_t slot, uint64_t gpa,
                      uint64_t size, uint64_t token) {
    memset(s, 0, sizeof(*s));
    mf_vmm_abi_header_init(&s->header, command, sizeof(*s));
    s->vm_id = vm_id; s->slot = slot; s->guest_phys_addr = gpa;
    s->memory_size = size; s->backing_token = token;
}

static void ram_write_init(struct mf_vmm_abi_ram_write *message,
                           uint64_t vm_id, uint64_t token, uint64_t offset,
                           const void *data, uint32_t data_size) {
    memset(message, 0, sizeof(*message));
    mf_vmm_abi_header_init(&message->header, MF_VMM_ABI_CMD_RAM_WRITE,
                           sizeof(*message));
    message->vm_id = vm_id;
    message->backing_token = token;
    message->offset = offset;
    message->data_size = data_size;
    if (data != NULL && data_size <= MF_VMM_ABI_MAX_RAM_WRITE)
        memcpy(message->data, data, data_size);
}
static int send_ram_write(struct mf_vmm_abi_ram_write *message, int32_t expected) {
    struct mf_vmm_abi_result response;
    if (exchange(message, sizeof(*message), &response) != 0) return 1;
    if (response.status != expected) {
        fprintf(stderr, "RAM write expected=%d got=%d\n", expected, response.status);
        return 1;
    }
    return 0;
}
static int send_request(struct mf_vmm_abi_request *request, int32_t expected) {
    struct mf_vmm_abi_result response;
    if (exchange(request, sizeof(*request), &response) != 0) return 1;
    if (response.status != expected) { fprintf(stderr, "request command=%u expected=%d got=%d\n", request->header.command, expected, response.status); return 1; }
    return 0;
}
static int send_slot(struct mf_vmm_abi_memory_slot *slot, int32_t expected) {
    struct mf_vmm_abi_result response;
    if (exchange(slot, sizeof(*slot), &response) != 0) return 1;
    if (response.status != expected) { fprintf(stderr, "slot command=%u slot=%u expected=%d got=%d\n", slot->header.command, slot->slot, expected, response.status); return 1; }
    return 0;
}
int main(void) {
    const uint64_t page = 4096;
    struct mf_vmm_abi_request request;
    struct mf_vmm_abi_result response;

    request_init(&request, MF_VMM_ABI_CMD_VM_CREATE, 0, 0, 0);
    if (exchange(&request, sizeof(request), &response) != 0 || response.status != 0 ||
        response.value0 == 0) return 1;
    uint64_t vm_id = response.value0;

    request_init(&request, MF_VMM_ABI_CMD_RAM_ALLOC, vm_id, page, 0);
    if (exchange(&request, sizeof(request), &response) != 0 || response.status != 0 ||
        response.value0 == 0 || response.value1 != page) return 1;
    uint64_t token = response.value0;

    /* Bounded writes populate VMM-owned backing memory without exposing its
       host pointer. Invalid handles, lengths and ranges must be rejected. */
    struct mf_vmm_abi_ram_write ram_message;
    const uint8_t guest_payload[] = {0x4d, 0x46, 0x56, 0x4d, 0x2a};
    ram_write_init(&ram_message, vm_id, token, 17, guest_payload,
                   sizeof(guest_payload));
    if (send_ram_write(&ram_message, 0) != 0) return 1;
    struct managed_vm *write_vm = find_vm(vm_id);
    struct managed_backing *write_backing = find_backing(write_vm, token);
    if (write_backing == NULL ||
        memcmp((uint8_t *)write_backing->address + 17, guest_payload,
               sizeof(guest_payload)) != 0) return 1;
    ram_write_init(&ram_message, vm_id, UINT64_MAX, 0, guest_payload,
                   sizeof(guest_payload));
    if (send_ram_write(&ram_message, -ENOENT) != 0) return 1;
    ram_write_init(&ram_message, vm_id, token, page - 2, guest_payload,
                   sizeof(guest_payload));
    if (send_ram_write(&ram_message, -ERANGE) != 0) return 1;
    ram_write_init(&ram_message, vm_id, token, 0, NULL, 0);
    if (send_ram_write(&ram_message, -EINVAL) != 0) return 1;
    ram_message.data_size = MF_VMM_ABI_MAX_RAM_WRITE + 1u;
    if (send_ram_write(&ram_message, -EINVAL) != 0) return 1;
    ram_write_init(&ram_message, UINT64_MAX, token, 0, guest_payload,
                   sizeof(guest_payload));
    if (send_ram_write(&ram_message, -ENOENT) != 0) return 1;

    struct mf_vmm_abi_memory_slot slot;
    slot_init(&slot, MF_VMM_ABI_CMD_MEMORY_SLOT_SET, vm_id, 0, 0, page, token);
    if (send_slot(&slot, 0) != 0) return 1;
    if (send_slot(&slot, -EEXIST) != 0) return 1;

    request_init(&request, MF_VMM_ABI_CMD_RAM_FREE, vm_id, token, 0);
    if (send_request(&request, -EBUSY) != 0) return 1;

    request_init(&request, MF_VMM_ABI_CMD_RAM_ALLOC, vm_id, page, 0);
    if (exchange(&request, sizeof(request), &response) != 0 || response.status != 0) return 1;
    uint64_t token2 = response.value0;
    slot_init(&slot, MF_VMM_ABI_CMD_MEMORY_SLOT_SET, vm_id, 1, 0, page, token2);
    if (send_slot(&slot, -EEXIST) != 0) return 1; /* overlapping GPA */
    slot_init(&slot, MF_VMM_ABI_CMD_MEMORY_SLOT_SET, vm_id, 1, page, page, token);
    if (send_slot(&slot, -EEXIST) != 0) return 1; /* same backing alias */
    request_init(&request, MF_VMM_ABI_CMD_RAM_FREE, vm_id, token2, 0);
    if (send_request(&request, 0) != 0) return 1;

    slot_init(&slot, MF_VMM_ABI_CMD_MEMORY_SLOT_REMOVE, vm_id, 0, 0, 0, 0);
    if (send_slot(&slot, 0) != 0) return 1;
    request_init(&request, MF_VMM_ABI_CMD_RAM_FREE, vm_id, token, 0);
    if (send_request(&request, 0) != 0 || send_request(&request, -ENOENT) != 0) return 1;

    request_init(&request, MF_VMM_ABI_CMD_VM_DESTROY, vm_id, 0, 0);
    if (send_request(&request, 0) != 0) return 1;
    if (bad_region || set_region_calls != 1 || remove_region_calls != 1 ||
        unmap_calls != 2 || close_calls != 2) { fprintf(stderr, "phase1 bad=%d set=%u remove=%u unmap=%u close=%u total=%llu\n", bad_region, set_region_calls, remove_region_calls, unmap_calls, close_calls, (unsigned long long)total_guest_ram); return 1; }

    /* A VM destroyed with a still-registered slot must close the VM fd before
       unmapping the backing, allowing the kernel to drop its reference first. */
    vm_fd_closed = false;
    request_init(&request, MF_VMM_ABI_CMD_VM_CREATE, 0, 0, 0);
    if (exchange(&request, sizeof(request), &response) != 0 || response.status != 0) return 1;
    vm_id = response.value0;
    request_init(&request, MF_VMM_ABI_CMD_RAM_ALLOC, vm_id, page, 0);
    if (exchange(&request, sizeof(request), &response) != 0 || response.status != 0) return 1;
    token = response.value0;
    slot_init(&slot, MF_VMM_ABI_CMD_MEMORY_SLOT_SET, vm_id, 0, 0, page, token);
    if (send_slot(&slot, 0) != 0) return 1;
    request_init(&request, MF_VMM_ABI_CMD_VM_DESTROY, vm_id, 0, 0);
    if (send_request(&request, 0) != 0) return 1;
    if (!vm_fd_closed || unmap_calls != 3 || bad_region) { fprintf(stderr, "phase2 vm_closed=%d unmap=%u bad=%d total=%llu\n", vm_fd_closed, unmap_calls, bad_region, (unsigned long long)total_guest_ram); return 1; }

    /* Exercise the complete control-managed vCPU path with deterministic KVM
       responses: fixed guest, expected PIO/HLT or ARM64 MMIO exit, cleanup. */
    vm_fd_closed = false;
    mock_run_area = NULL;
    mock_run_count = 0;
    request_init(&request, MF_VMM_ABI_CMD_VM_CREATE, 0, 0, 0);
    if (exchange(&request, sizeof(request), &response) != 0 || response.status != 0) return 1;
    vm_id = response.value0;
    request_init(&request, MF_VMM_ABI_CMD_VM_RUN_DEMO, vm_id, 0, 0);
    if (exchange(&request, sizeof(request), &response) != 0 || response.status != 0 ||
        response.value0 != 42) return 1;
#if defined(__x86_64__)
    if (response.value1 != 2 || mock_run_count != 2) return 1;
#elif defined(__aarch64__)
    if (response.value1 != 1 || mock_run_count != 1) return 1;
#endif
    request_init(&request, MF_VMM_ABI_CMD_VM_DESTROY, vm_id, 0, 0);
    if (send_request(&request, 0) != 0 || mock_run_area != NULL || bad_region || total_guest_ram != 0) { fprintf(stderr, "phase3 run_area=%p bad=%d total=%llu\n", (void *)mock_run_area, bad_region, (unsigned long long)total_guest_ram); return 1; }

    /* Exercise two independently managed vCPUs in one VM. */
    vm_fd_closed = false;
    request_init(&request, MF_VMM_ABI_CMD_VM_CREATE, 0, 0, 0);
    if (exchange(&request, sizeof(request), &response) != 0 || response.status != 0) return 1;
    vm_id = response.value0;
    request_init(&request, MF_VMM_ABI_CMD_RAM_ALLOC, vm_id, page, 0);
    if (exchange(&request, sizeof(request), &response) != 0 || response.status != 0) return 1;
    token = response.value0;
    slot_init(&slot, MF_VMM_ABI_CMD_MEMORY_SLOT_SET, vm_id, 0, 0, page, token);
    if (send_slot(&slot, 0) != 0) return 1;
    request_init(&request, MF_VMM_ABI_CMD_VCPU_CREATE, vm_id, 0, 0);
    if (send_request(&request, 0) != 0) return 1;
    request_init(&request, MF_VMM_ABI_CMD_VCPU_CREATE, vm_id, 1, 0);
    if (send_request(&request, 0) != 0) return 1;
    request_init(&request, MF_VMM_ABI_CMD_VCPU_CREATE, vm_id, 16, 0);
    if (send_request(&request, -EINVAL) != 0) return 1; /* bounded vCPU ID range */
    request_init(&request, MF_VMM_ABI_CMD_VCPU_CREATE, vm_id, 1, 0);
    if (send_request(&request, -EEXIST) != 0) return 1; /* duplicate ID 1 is rejected */
    request_init(&request, MF_VMM_ABI_CMD_VCPU_RUN, vm_id, 0, 0);
    if (exchange(&request, sizeof(request), &response) != 0 ||
        response.status != 0 || response.value0 != 42) return 1;
#if defined(__x86_64__)
    if (response.value1 != 2) return 1;
#elif defined(__aarch64__)
    if (response.value1 != 1) return 1;
#endif
    request_init(&request, MF_VMM_ABI_CMD_VCPU_RUN, vm_id, 1, 0);
    if (exchange(&request, sizeof(request), &response) != 0 ||
        response.status != 0 || response.value0 != 42) return 1;
    request_init(&request, MF_VMM_ABI_CMD_VCPU_RUN, vm_id, 1, 0);
    if (send_request(&request, -EALREADY) != 0) return 1;
    request_init(&request, MF_VMM_ABI_CMD_VCPU_STOP, vm_id, 0, 0);
    if (send_request(&request, 0) != 0) return 1;
    request_init(&request, MF_VMM_ABI_CMD_VCPU_STOP, vm_id, 1, 0);
    if (send_request(&request, 0) != 0) return 1;
    /* Leave a third vCPU active: VM destruction must release its run mapping,
       vCPU fd, VM fd, and registered RAM without a separate STOP. */
    request_init(&request, MF_VMM_ABI_CMD_VCPU_CREATE, vm_id, 2, 0);
    if (send_request(&request, 0) != 0) return 1;
    request_init(&request, MF_VMM_ABI_CMD_VM_DESTROY, vm_id, 0, 0);
    if (send_request(&request, 0) != 0 || mock_run_area != NULL ||
        total_guest_ram != 0 || !vm_fd_closed) return 1;

    /* Prove that a KVM_RUN which does not return is interrupted by the
       wall-clock guard and reported as a timeout, not an indefinite hang. */
    mock_run_hang = true;
    if (kvm_run_bounded(99, 25) != -ETIMEDOUT) return 1;
    mock_run_hang = false;
    if (kvm_run_bounded(99, 0) != -EINVAL) return 1;

    puts("MATRIXFLOW_NATIVE_VMM_CONTROL_MOCK_PASS ram_alloc=ok slot_set_remove=ok overlap=rejected backing_alias=rejected busy_free=rejected vm_teardown=ordered control_guest=42 multi_vcpu=2 active_vcpu_vm_cleanup=ok vcpu_cleanup=ok");
    return 0;
}
