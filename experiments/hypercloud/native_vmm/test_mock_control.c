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
    va_list ap;
    va_start(ap, request);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (request == KVM_SET_USER_MEMORY_REGION) {
        const struct kvm_userspace_memory_region *region = arg;
        if (region->slot >= MF_VMM_ABI_MAX_MEMORY_SLOTS) {
            bad_region = true;
            errno = EINVAL;
            return -1;
        }
        if (region->memory_size == 0) {
            ++remove_region_calls;
            return 0;
        }
        if (region->guest_phys_addr != 0 || region->memory_size != 4096 ||
            region->userspace_addr == 0 || (region->userspace_addr % 4096) != 0) {
            bad_region = true;
            errno = EINVAL;
            return -1;
        }
        ++set_region_calls;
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
    return memory;
}
static int mock_munmap(void *addr, size_t length) {
    (void)length;
    ++unmap_calls;
    if (!vm_fd_closed) {
        /* Normal RAM_FREE is permitted after KVM slot removal; VM teardown
           must close the VM fd before releasing still-registered backing. */
        if (remove_region_calls == 0) bad_region = true;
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
static int send_request(struct mf_vmm_abi_request *request, int32_t expected) {
    struct mf_vmm_abi_result response;
    if (exchange(request, sizeof(*request), &response) != 0) return 1;
    return response.status == expected ? 0 : 1;
}
static int send_slot(struct mf_vmm_abi_memory_slot *slot, int32_t expected) {
    struct mf_vmm_abi_result response;
    if (exchange(slot, sizeof(*slot), &response) != 0) return 1;
    return response.status == expected ? 0 : 1;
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

    struct mf_vmm_abi_memory_slot slot;
    slot_init(&slot, MF_VMM_ABI_CMD_MEMORY_SLOT_SET, vm_id, 0, 0, page, token);
    if (send_slot(&slot, 0) != 0) return 1;
    if (send_slot(&slot, -EEXIST) != 0) return 1;

    request_init(&request, MF_VMM_ABI_CMD_RAM_FREE, vm_id, token, 0);
    if (send_request(&request, -EBUSY) != 0) return 1;

    slot_init(&slot, MF_VMM_ABI_CMD_MEMORY_SLOT_SET, vm_id, 1, 0, page, token);
    if (send_slot(&slot, -EEXIST) != 0) return 1;

    slot_init(&slot, MF_VMM_ABI_CMD_MEMORY_SLOT_REMOVE, vm_id, 0, 0, 0, 0);
    if (send_slot(&slot, 0) != 0) return 1;
    request_init(&request, MF_VMM_ABI_CMD_RAM_FREE, vm_id, token, 0);
    if (send_request(&request, 0) != 0 || send_request(&request, -ENOENT) != 0) return 1;

    request_init(&request, MF_VMM_ABI_CMD_VM_DESTROY, vm_id, 0, 0);
    if (send_request(&request, 0) != 0) return 1;
    if (bad_region || set_region_calls != 1 || remove_region_calls != 1 ||
        unmap_calls != 1 || close_calls != 2) return 1;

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
    if (!vm_fd_closed || unmap_calls != 2 || bad_region) return 1;

    puts("MATRIXFLOW_NATIVE_VMM_CONTROL_MOCK_PASS ram_alloc=ok slot_set_remove=ok overlap=rejected busy_free=rejected vm_teardown=ordered");
    return 0;
}
