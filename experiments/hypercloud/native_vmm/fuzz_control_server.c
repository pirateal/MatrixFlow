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

static int fuzz_open(const char *path, int flags, ...) {
    (void)path;
    (void)flags;
    errno = ENODEV;
    return -1;
}
static int fuzz_ioctl(int fd, unsigned long request, ...) {
    (void)fd;
    (void)request;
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

/* Fuzz the actual one-request socket framing and command-dispatch path. KVM
 * access is stubbed unavailable so malformed or valid VM_CREATE requests
 * cannot allocate host VMs during mutation. */
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    int sockets[2];
    if (data == NULL || size > sizeof(struct mf_vmm_abi_memory_slot)) return 0;
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) < 0) return 0;
    size_t written = 0;
    while (written < size) {
        ssize_t count = write(sockets[0], data + written, size - written);
        if (count <= 0) break;
        written += (size_t)count;
    }
    (void)shutdown(sockets[0], SHUT_WR);
    if (written == size) (void)serve_client(sockets[1]);
    (void)close(sockets[0]);
    (void)close(sockets[1]);

    /* Every fuzz iteration must leave the dispatcher free of leaked VMs/RAM. */
    if (total_guest_ram != 0) __builtin_trap();
    for (size_t i = 0; i < MAX_MANAGED_VMS; ++i)
        if (managed_vms[i].id != 0) __builtin_trap();
    return 0;
}
