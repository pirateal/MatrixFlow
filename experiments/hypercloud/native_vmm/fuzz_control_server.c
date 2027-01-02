#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/kvm.h>
#include <stdarg.h>
#include <stdint.h>
#include <stddef.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

/* A tiny fake KVM fd lets the real control dispatcher exercise successful
 * VM/RAM/slot lifecycle transitions without requiring /dev/kvm. */
static int fuzz_open(const char *path, int flags, ...) {
    (void)path;
    return open("/dev/null", flags | O_CLOEXEC);
}
static int fuzz_ioctl(int fd, unsigned long request, ...) {
    (void)fd;
    if (request == KVM_GET_API_VERSION) return KVM_API_VERSION;
    if (request == KVM_CREATE_VM) return open("/dev/null", O_RDWR | O_CLOEXEC);
    if (request == KVM_SET_USER_MEMORY_REGION) return 0;
    errno = ENOTTY;
    return -1;
}
#define open fuzz_open
#define ioctl fuzz_ioctl
#define MF_VMM_FUZZ_NO_AUDIT 1
#define main mf_vmm_control_program_main
#include "mf_vmm_control.c"
#undef main
#undef MF_VMM_FUZZ_NO_AUDIT
#undef ioctl
#undef open

static int fuzz_dispatch(const void *request, size_t request_size,
                         struct mf_vmm_abi_result *response) {
    if (request == NULL || request_size == 0 || response == NULL) return -1;
    int sockets[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) < 0) return -1;
    int status = 0;
    if (write_full(sockets[0], request, request_size) != 0 ||
        shutdown(sockets[0], SHUT_WR) < 0 ||
        serve_client(sockets[1]) < 0 ||
        read_full(sockets[0], response, sizeof(*response)) != 1) {
        status = -1;
    }
    (void)close(sockets[0]);
    (void)close(sockets[1]);
    return status;
}

static int fuzz_request(uint32_t command, uint64_t object_id,
                        uint64_t arg0, uint64_t arg1,
                        struct mf_vmm_abi_result *response) {
    struct mf_vmm_abi_request request;
    memset(&request, 0, sizeof(request));
    mf_vmm_abi_header_init(&request.header, command, sizeof(request));
    request.object_id = object_id;
    request.arg0 = arg0;
    request.arg1 = arg1;
    return fuzz_dispatch(&request, sizeof(request), response);
}

/* Run a successful multi-command lifecycle on every iteration. The fake KVM
 * accepts VM creation and slot ioctls, while all host RAM allocation, token
 * ownership, busy-free checks, slot removal and teardown are the real code. */
static void fuzz_valid_lifecycle(void) {
    struct mf_vmm_abi_result response;
    if (fuzz_request(MF_VMM_ABI_CMD_VM_CREATE, 0, 0, 0, &response) < 0 ||
        response.status != 0 || response.value0 == 0) __builtin_trap();
    uint64_t vm_id = response.value0;
    long page_value = sysconf(_SC_PAGESIZE);
    if (page_value <= 0) __builtin_trap();
    uint64_t page = (uint64_t)page_value;

    if (fuzz_request(MF_VMM_ABI_CMD_RAM_ALLOC, vm_id, page, 0, &response) < 0 ||
        response.status != 0 || response.value0 == 0) __builtin_trap();
    uint64_t token = response.value0;

    struct mf_vmm_abi_memory_slot slot;
    memset(&slot, 0, sizeof(slot));
    mf_vmm_abi_header_init(&slot.header, MF_VMM_ABI_CMD_MEMORY_SLOT_SET, sizeof(slot));
    slot.vm_id = vm_id;
    slot.slot = 0;
    slot.guest_phys_addr = 0;
    slot.memory_size = page;
    slot.backing_token = token;
    if (fuzz_dispatch(&slot, sizeof(slot), &response) < 0 || response.status != 0)
        __builtin_trap();

    if (fuzz_request(MF_VMM_ABI_CMD_RAM_FREE, vm_id, token, 0, &response) < 0 ||
        response.status != -EBUSY) __builtin_trap();

    memset(&slot, 0, sizeof(slot));
    mf_vmm_abi_header_init(&slot.header, MF_VMM_ABI_CMD_MEMORY_SLOT_REMOVE, sizeof(slot));
    slot.vm_id = vm_id;
    slot.slot = 0;
    if (fuzz_dispatch(&slot, sizeof(slot), &response) < 0 || response.status != 0)
        __builtin_trap();

    if (fuzz_request(MF_VMM_ABI_CMD_RAM_FREE, vm_id, token, 0, &response) < 0 ||
        response.status != 0) __builtin_trap();
    if (fuzz_request(MF_VMM_ABI_CMD_VM_DESTROY, vm_id, 0, 0, &response) < 0 ||
        response.status != 0) __builtin_trap();
    if (total_guest_ram != 0) __builtin_trap();
    for (size_t i = 0; i < MAX_MANAGED_VMS; ++i)
        if (managed_vms[i].id != 0) __builtin_trap();
}


static uint64_t fuzz_accept_sequence;

static void fuzz_accept_path(const uint8_t *data, size_t size) {
    int server = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (server < 0) return;
    struct sockaddr_un address;
    memset(&address, 0, sizeof(address));
    address.sun_family = AF_UNIX;
    int name_length = snprintf(address.sun_path + 1, sizeof(address.sun_path) - 1,
                               "mf-vmm-fuzz-%llu",
                               (unsigned long long)fuzz_accept_sequence++);
    if (name_length <= 0 ||
        (size_t)name_length >= sizeof(address.sun_path) - 1) __builtin_trap();
    socklen_t address_length = (socklen_t)(offsetof(struct sockaddr_un, sun_path) +
                                            1u + (size_t)name_length);
    if (bind(server, (struct sockaddr *)&address, address_length) < 0 ||
        listen(server, 1) < 0) __builtin_trap();

    int client = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (client < 0) __builtin_trap();
    if (connect(client, (struct sockaddr *)&address, address_length) < 0)
        __builtin_trap();
    size_t sent = 0;
    while (sent < size) {
        ssize_t count = send(client, data + sent, size - sent, MSG_NOSIGNAL);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) __builtin_trap();
        sent += (size_t)count;
    }
    if (shutdown(client, SHUT_WR) < 0) __builtin_trap();
    if (accept_one_client(server) != 0) __builtin_trap();
    (void)close(client);
    (void)close(server);
}

/* Fuzz arbitrary request frames after the valid stateful lifecycle. */
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fuzz_valid_lifecycle();
    if (data == NULL || size > sizeof(struct mf_vmm_abi_memory_slot)) return 0;
    struct mf_vmm_abi_result response;
    (void)fuzz_dispatch(data, size, &response);
    vm_destroy_all();
    fuzz_accept_path(data, size);
    vm_destroy_all();
    if (total_guest_ram != 0) __builtin_trap();
    for (size_t i = 0; i < MAX_MANAGED_VMS; ++i)
        if (managed_vms[i].id != 0) __builtin_trap();
    return 0;
}
