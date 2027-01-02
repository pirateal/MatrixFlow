#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/kvm.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include "mf_vmm_abi.h"

#define MAX_MANAGED_VMS 64u
struct managed_vm { uint64_t id; int kvm_fd; int vm_fd; };
static struct managed_vm managed_vms[MAX_MANAGED_VMS];
static uint64_t next_vm_id = 1;
static volatile sig_atomic_t stop_requested = 0;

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
    managed_vms[i].id = id;
    managed_vms[i].kvm_fd = kvm_fd;
    managed_vms[i].vm_fd = vm_fd;
    *created_id = id;
    return 0;
}
static int vm_destroy(uint64_t id) {
    for (size_t i = 0; i < MAX_MANAGED_VMS; ++i) {
        if (managed_vms[i].id != id || id == 0) continue;
        close(managed_vms[i].vm_fd);
        close(managed_vms[i].kvm_fd);
        memset(&managed_vms[i], 0, sizeof(managed_vms[i]));
        return 0;
    }
    return -ENOENT;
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
    uint64_t caps = MF_VMM_ABI_CAP_MEMORY_SLOTS;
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
    struct mf_vmm_abi_request request;
    int got = read_full(fd, &request, sizeof(request));
    if (got <= 0) return got == 0 ? 0 : -1;
    struct mf_vmm_abi_result response;
    memset(&response, 0, sizeof(response));
    mf_vmm_abi_header_init(&response.header, request.header.command, sizeof(response));
    if (!mf_vmm_abi_header_valid(&request.header, request.header.command, sizeof(request))) {
        response.status = -EPROTO;
    } else if (request.header.command == MF_VMM_ABI_CMD_VM_CREATE) {
        if (request.object_id != 0 || request.arg0 != 0 || request.arg1 != 0) {
            response.status = -EINVAL;
        } else {
            response.status = vm_create(&response.value0);
        }
    } else if (request.header.command == MF_VMM_ABI_CMD_VM_DESTROY) {
        if (request.object_id == 0 || request.arg0 != 0 || request.arg1 != 0) {
            response.status = -EINVAL;
        } else {
            response.status = vm_destroy(request.object_id);
        }
    } else if (request.header.command == MF_VMM_ABI_CMD_QUERY) {
        if (request.object_id != 0 || request.arg0 != 0 || request.arg1 != 0) {
            response.status = -EINVAL;
        } else {
            response.status = 0;
            response.value0 = capabilities();
            response.value1 = MF_VMM_ABI_MAX_MEMORY_SLOTS;
        }
    } else {
        /* Lifecycle commands are deliberately unavailable until their KVM
           resource ownership and cleanup paths are implemented. */
        response.status = -ENOTSUP;
    }
    return write_full(fd, &response, sizeof(response));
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
        int client = accept4(server, NULL, NULL, SOCK_CLOEXEC);
        if (client < 0) {
            if (errno == EINTR && stop_requested) break;
            if (errno == EINTR) continue;
            perror("accept");
            break;
        }
#if defined(SO_PEERCRED)
        struct ucred peer;
        socklen_t peer_len = sizeof(peer);
        if (getsockopt(client, SOL_SOCKET, SO_PEERCRED, &peer, &peer_len) < 0 ||
            peer.uid != geteuid()) {
            close(client);
            continue;
        }
#endif
        (void)serve_client(client);
        close(client);
    }
    close(server);
    vm_destroy_all();
    unlink(path);
    return stop_requested ? 0 : 1;
}
