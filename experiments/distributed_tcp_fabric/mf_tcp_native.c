#define _POSIX_C_SOURCE 200809L

#include <arpa/inet.h>
#include <errno.h>
#include <poll.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>
#include <openssl/sha.h>

#define MF_MAGIC "MF4!"
#define MF_VERSION 1u
#define MF_HEADER_SIZE 50u
#define MF_MAX_PAYLOAD (16u * 1024u * 1024u)

static int wait_fd(int fd, short events, int timeout_ms) {
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = events;
    pfd.revents = 0;

    int rc;
    do {
        rc = poll(&pfd, 1, timeout_ms);
    } while (rc < 0 && errno == EINTR);

    if (rc == 0) {
        errno = ETIMEDOUT;
        return -1;
    }
    if (rc < 0) {
        return -1;
    }
    if (pfd.revents & POLLNVAL) {
        errno = EBADF;
        return -1;
    }
    if (pfd.revents & POLLERR) {
        int socket_error = 0;
        socklen_t error_size = sizeof(socket_error);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &socket_error, &error_size) == 0 && socket_error) {
            errno = socket_error;
        } else {
            errno = EIO;
        }
        return -1;
    }
    if (pfd.revents & (events | POLLHUP)) {
        return 0;
    }

    errno = EIO;
    return -1;
}

/* Returns 0 on success, 1 for clean EOF before any byte when allowed,
 * 2 for a truncated stream, and -1 for an operating-system error. */
static int recv_all(int fd, uint8_t *buffer, size_t length, int timeout_ms, int allow_clean_eof) {
    size_t offset = 0;
    while (offset < length) {
        if (wait_fd(fd, POLLIN, timeout_ms) < 0) {
            return -1;
        }

        ssize_t count = recv(fd, buffer + offset, length - offset, MSG_DONTWAIT);
        if (count == 0) {
            if (offset == 0 && allow_clean_eof) {
                return 1;
            }
            return 2;
        }
        if (count < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                continue;
            }
            return -1;
        }
        offset += (size_t)count;
    }
    return 0;
}

static int send_iov_all(int fd, struct iovec *iov, int iov_count, int timeout_ms) {
    int first = 0;
    while (first < iov_count) {
        if (wait_fd(fd, POLLOUT, timeout_ms) < 0) {
            return -1;
        }

        struct msghdr message;
        memset(&message, 0, sizeof(message));
        message.msg_iov = iov + first;
        message.msg_iovlen = (size_t)(iov_count - first);
        ssize_t count = sendmsg(fd, &message, MSG_DONTWAIT | MSG_NOSIGNAL);
        if (count < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                continue;
            }
            return -1;
        }
        if (count == 0) {
            errno = EPIPE;
            return -1;
        }

        size_t consumed = (size_t)count;
        while (first < iov_count && consumed >= iov[first].iov_len) {
            consumed -= iov[first].iov_len;
            ++first;
        }
        if (first < iov_count && consumed) {
            iov[first].iov_base = (uint8_t *)iov[first].iov_base + consumed;
            iov[first].iov_len -= consumed;
        }
    }
    return 0;
}


/* Send a pre-encoded sequence of complete MatrixFlow frames as one stream batch. */
int mf_send_raw(int fd, const uint8_t *buffer, uint32_t length, int timeout_ms) {
    if (length == 0) {
        return 0;
    }
    if (!buffer) {
        errno = EINVAL;
        return -1;
    }
    struct iovec vector;
    vector.iov_base = (void *)buffer;
    vector.iov_len = length;
    return send_iov_all(fd, &vector, 1, timeout_ms);
}

int mf_send_frame(
    int fd,
    uint8_t frame_type,
    uint16_t flags,
    uint16_t peer_id,
    uint32_t sequence,
    const uint8_t *payload,
    uint32_t payload_length,
    int timeout_ms
) {
    if (payload_length > MF_MAX_PAYLOAD || (payload_length && payload == NULL)) {
        errno = EMSGSIZE;
        return -1;
    }

    uint8_t header[MF_HEADER_SIZE];
    uint16_t flags_net = htons(flags);
    uint16_t peer_net = htons(peer_id);
    uint32_t sequence_net = htonl(sequence);
    uint32_t length_net = htonl(payload_length);
    uint8_t digest[SHA256_DIGEST_LENGTH];

    memcpy(header, MF_MAGIC, 4);
    header[4] = MF_VERSION;
    header[5] = frame_type;
    memcpy(header + 6, &flags_net, sizeof(flags_net));
    memcpy(header + 8, &peer_net, sizeof(peer_net));
    memcpy(header + 10, &sequence_net, sizeof(sequence_net));
    memcpy(header + 14, &length_net, sizeof(length_net));
    SHA256(payload ? payload : (const uint8_t *)"", payload_length, digest);
    memcpy(header + 18, digest, sizeof(digest));

    struct iovec vectors[2];
    vectors[0].iov_base = header;
    vectors[0].iov_len = sizeof(header);
    int vector_count = 1;
    if (payload_length) {
        vectors[1].iov_base = (void *)payload;
        vectors[1].iov_len = payload_length;
        vector_count = 2;
    }
    return send_iov_all(fd, vectors, vector_count, timeout_ms);
}

/* Return values: 0 success, -1 OS error, -2 clean EOF, -3 truncated,
 * -4 bad magic/version, -5 oversized frame, -6 checksum mismatch. */
int mf_recv_frame(
    int fd,
    uint8_t *frame_type,
    uint16_t *flags,
    uint16_t *peer_id,
    uint32_t *sequence,
    uint8_t **payload_out,
    uint32_t *payload_length_out,
    int timeout_ms
) {
    if (!frame_type || !flags || !peer_id || !sequence || !payload_out || !payload_length_out) {
        errno = EINVAL;
        return -1;
    }

    *payload_out = NULL;
    *payload_length_out = 0;

    uint8_t header[MF_HEADER_SIZE];
    int header_status = recv_all(fd, header, sizeof(header), timeout_ms, 1);
    if (header_status == 1) {
        return -2;
    }
    if (header_status == 2) {
        return -3;
    }
    if (header_status < 0) {
        return -1;
    }

    if (memcmp(header, MF_MAGIC, 4) != 0 || header[4] != MF_VERSION) {
        return -4;
    }

    uint16_t flags_net, peer_net;
    uint32_t sequence_net, length_net;
    memcpy(&flags_net, header + 6, sizeof(flags_net));
    memcpy(&peer_net, header + 8, sizeof(peer_net));
    memcpy(&sequence_net, header + 10, sizeof(sequence_net));
    memcpy(&length_net, header + 14, sizeof(length_net));

    uint32_t payload_length = ntohl(length_net);
    if (payload_length > MF_MAX_PAYLOAD) {
        return -5;
    }

    uint8_t *payload = NULL;
    if (payload_length) {
        payload = (uint8_t *)malloc(payload_length);
        if (!payload) {
            errno = ENOMEM;
            return -1;
        }
        int payload_status = recv_all(fd, payload, payload_length, timeout_ms, 0);
        if (payload_status != 0) {
            free(payload);
            return payload_status < 0 ? -1 : -3;
        }
    }

    uint8_t digest[SHA256_DIGEST_LENGTH];
    SHA256(payload ? payload : (const uint8_t *)"", payload_length, digest);
    if (memcmp(digest, header + 18, sizeof(digest)) != 0) {
        free(payload);
        return -6;
    }

    *frame_type = header[5];
    *flags = ntohs(flags_net);
    *peer_id = ntohs(peer_net);
    *sequence = ntohl(sequence_net);
    *payload_out = payload;
    *payload_length_out = payload_length;
    return 0;
}


/* Receive a frame directly into caller-owned slab memory.
 * Return values match mf_recv_frame(), plus -7 for an undersized slab. */
int mf_recv_frame_into(
    int fd,
    uint8_t *frame_type,
    uint16_t *flags,
    uint16_t *peer_id,
    uint32_t *sequence,
    uint8_t *payload_buffer,
    uint32_t payload_capacity,
    uint32_t *payload_length_out,
    int timeout_ms
) {
    if (!frame_type || !flags || !peer_id || !sequence || !payload_length_out) {
        errno = EINVAL;
        return -1;
    }

    *payload_length_out = 0;
    uint8_t header[MF_HEADER_SIZE];
    int header_status = recv_all(fd, header, sizeof(header), timeout_ms, 1);
    if (header_status == 1) return -2;
    if (header_status == 2) return -3;
    if (header_status < 0) return -1;
    if (memcmp(header, MF_MAGIC, 4) != 0 || header[4] != MF_VERSION) return -4;

    uint16_t flags_net, peer_net;
    uint32_t sequence_net, length_net;
    memcpy(&flags_net, header + 6, sizeof(flags_net));
    memcpy(&peer_net, header + 8, sizeof(peer_net));
    memcpy(&sequence_net, header + 10, sizeof(sequence_net));
    memcpy(&length_net, header + 14, sizeof(length_net));

    uint32_t payload_length = ntohl(length_net);
    if (payload_length > MF_MAX_PAYLOAD) return -5;
    if (payload_length > payload_capacity || (payload_length && !payload_buffer)) return -7;

    if (payload_length) {
        int payload_status = recv_all(fd, payload_buffer, payload_length, timeout_ms, 0);
        if (payload_status != 0) return payload_status < 0 ? -1 : -3;
    }

    uint8_t digest[SHA256_DIGEST_LENGTH];
    SHA256(payload_buffer ? payload_buffer : (const uint8_t *)"", payload_length, digest);
    if (memcmp(digest, header + 18, sizeof(digest)) != 0) return -6;

    *frame_type = header[5];
    *flags = ntohs(flags_net);
    *peer_id = ntohs(peer_net);
    *sequence = ntohl(sequence_net);
    *payload_length_out = payload_length;
    return 0;
}

/* Fill a packed FP4 lattice directly into a caller-owned memory slab. */
int mf_generate_fp4_packed(uint8_t *output, uint32_t node_count, uint32_t seed, uint32_t capacity) {
    uint32_t required = (node_count + 1u) / 2u;
    if (capacity < required || (required && !output)) {
        errno = EINVAL;
        return -1;
    }

    for (uint32_t i = 0; i < node_count; i += 2) {
        uint8_t high = (uint8_t)((i * 13u + seed * 3u + 7u) & 0x0fu);
        uint8_t low = 0;
        if (i + 1u < node_count) {
            low = (uint8_t)(((i + 1u) * 13u + seed * 3u + 7u) & 0x0fu);
        }
        output[i / 2u] = (uint8_t)((high << 4) | low);
    }
    return 0;
}

/* Transform packed FP4 in place-from-input to packed FP4 output, without
 * expanding the lattice into one byte per node. The formula matches MatrixFlow
 * worker.transform(): (v*v + 3*v + worker_id + sequence) & 15. */
int mf_transform_fp4_packed(
    const uint8_t *input,
    uint8_t *output,
    uint32_t node_count,
    uint16_t worker_id,
    uint32_t sequence,
    uint32_t input_length,
    uint32_t output_capacity
) {
    uint32_t required = (node_count + 1u) / 2u;
    if (input_length != required || output_capacity < required ||
        (required && (!input || !output))) {
        errno = EINVAL;
        return -1;
    }

    uint8_t lut[16];
    for (uint32_t v = 0; v < 16; ++v) {
        lut[v] = (uint8_t)((v * v + 3u * v + worker_id + sequence) & 0x0fu);
    }

    for (uint32_t byte_index = 0; byte_index < required; ++byte_index) {
        uint8_t source = input[byte_index];
        uint8_t high = lut[(source >> 4) & 0x0fu];
        uint8_t low = 0;
        if ((byte_index * 2u + 1u) < node_count) {
            low = lut[source & 0x0fu];
        }
        output[byte_index] = (uint8_t)((high << 4) | low);
    }
    return 0;
}

void mf_free(void *pointer) {
    free(pointer);
}

int mf_pack_fp4(
    const uint8_t *values,
    uint32_t node_count,
    uint8_t *packed_out,
    uint32_t packed_capacity
) {
    uint32_t required = (node_count + 1u) / 2u;
    if (packed_capacity < required || (node_count && (!values || !packed_out))) {
        return -2;
    }

    for (uint32_t i = 0; i < node_count; i += 2) {
        uint8_t high = values[i];
        uint8_t low = (i + 1u < node_count) ? values[i + 1u] : 0;
        if (high > 15 || low > 15) {
            return -1;
        }
        packed_out[i / 2u] = (uint8_t)((high << 4) | low);
    }
    return 0;
}

int mf_unpack_fp4(
    const uint8_t *packed,
    uint32_t packed_length,
    uint32_t node_count,
    uint8_t *values_out,
    uint32_t values_capacity
) {
    uint32_t required = (node_count + 1u) / 2u;
    if (packed_length != required || values_capacity < node_count ||
        (node_count && (!packed || !values_out))) {
        return -2;
    }

    for (uint32_t i = 0; i < node_count; ++i) {
        uint8_t value = packed[i / 2u];
        values_out[i] = (i & 1u) ? (uint8_t)(value & 0x0fu) : (uint8_t)(value >> 4);
    }

    if ((node_count & 1u) && node_count && (packed[packed_length - 1u] & 0x0fu)) {
        return -1;
    }
    return 0;
}
