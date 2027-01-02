#define _GNU_SOURCE
#include "mf_vswitch.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/if.h>
#include <linux/if_tun.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#define MF_VSWITCHD_POLL_MS 1000

static volatile sig_atomic_t stop_requested;

static void handle_signal(int signo) {
    (void)signo;
    stop_requested = 1;
}

static uint64_t monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)ts.tv_nsec / 1000000u;
}

static int open_tap(const char *name) {
    if (name == NULL || name[0] == '\0' || strlen(name) >= IFNAMSIZ) {
        errno = EINVAL;
        return -1;
    }
    int fd = open("/dev/net/tun", O_RDWR | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return -1;
    struct ifreq ifr;
    memset(&ifr, 0, sizeof(ifr));
    ifr.ifr_flags = IFF_TAP | IFF_NO_PI;
    memcpy(ifr.ifr_name, name, strlen(name) + 1u);
    if (ioctl(fd, TUNSETIFF, &ifr) < 0) {
        int saved = errno;
        close(fd);
        errno = saved;
        return -1;
    }
    fprintf(stderr, "MATRIXFLOW_VSWITCH_TAP_ATTACHED name=%s\n", ifr.ifr_name);
    return fd;
}

static void usage(const char *program) {
    fprintf(stderr, "Usage: %s TAP_NAME [TAP_NAME ...] (2..%u ports)\n",
            program, MF_VSWITCH_MAX_PORTS);
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > (int)MF_VSWITCH_MAX_PORTS + 1) {
        usage(argv[0]);
        return 2;
    }
    const size_t count = (size_t)argc - 1u;
    int fds[MF_VSWITCH_MAX_PORTS];
    struct pollfd pfds[MF_VSWITCH_MAX_PORTS];
    memset(fds, -1, sizeof(fds));
    memset(pfds, 0, sizeof(pfds));

    for (size_t i = 0; i < count; ++i) {
        for (size_t j = 0; j < i; ++j) {
            if (strcmp(argv[i + 1u], argv[j + 1u]) == 0) {
                fprintf(stderr, "duplicate TAP name: %s\n", argv[i + 1u]);
                goto fail;
            }
        }
        fds[i] = open_tap(argv[i + 1u]);
        if (fds[i] < 0) {
            fprintf(stderr, "cannot attach TAP %s: %s\n",
                    argv[i + 1u], strerror(errno));
            goto fail;
        }
        pfds[i].fd = fds[i];
        pfds[i].events = POLLIN;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    (void)sigaction(SIGINT, &sa, NULL);
    (void)sigaction(SIGTERM, &sa, NULL);

    uint16_t active = (uint16_t)((UINT32_C(1) << count) - 1u);
    struct mf_vswitch sw;
    mf_vswitch_init(&sw, active);
    uint8_t frame[MF_VSWITCH_MAX_FRAME];

    printf("MATRIXFLOW_VSWITCHD_READY ports=%zu mode=isolated-l2\n", count);
    fflush(stdout);

    while (!stop_requested) {
        int ready = poll(pfds, count, MF_VSWITCHD_POLL_MS);
        if (ready < 0) {
            if (errno == EINTR) continue;
            perror("poll");
            goto fail;
        }
        if (ready == 0) continue;

        for (size_t ingress = 0; ingress < count; ++ingress) {
            if ((pfds[ingress].revents & POLLIN) == 0) {
                if ((pfds[ingress].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
                    fprintf(stderr, "TAP port %zu disconnected\n", ingress);
                    goto fail;
                }
                continue;
            }
            ssize_t length = read(fds[ingress], frame, sizeof(frame));
            if (length < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)
                    continue;
                perror("read TAP");
                goto fail;
            }
            if (length < 14) continue;

            uint16_t egress = 0;
            if (mf_vswitch_forward_mask(&sw, (uint16_t)ingress, frame,
                                        (size_t)length, monotonic_ms(),
                                        &egress) != 0) {
                fprintf(stderr, "drop invalid Ethernet frame on port %zu\n", ingress);
                continue;
            }
            for (size_t port = 0; port < count; ++port) {
                if ((egress & (uint16_t)(1u << port)) == 0) continue;
                ssize_t written = write(fds[port], frame, (size_t)length);
                if (written < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
                    continue;
                if (written != length) {
                    if (written < 0) perror("write TAP");
                    else fprintf(stderr, "short TAP frame write\n");
                }
            }
        }
    }

    puts("MATRIXFLOW_VSWITCHD_STOPPED");
    for (size_t i = 0; i < count; ++i) close(fds[i]);
    return 0;

fail:
    for (size_t i = 0; i < count; ++i) {
        if (fds[i] >= 0) close(fds[i]);
    }
    return 1;
}
