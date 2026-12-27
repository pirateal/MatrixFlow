// Repeated independent-process TCP loopback benchmark.
// Reports medians/ranges, application bytes and send() syscall counts.
// This is localhost transport, not a physical-network benchmark.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static constexpr uint32_t MAGIC = 0x4d465033;
static constexpr uint32_t FRAMES = 256;
static constexpr uint32_t REPEATS = 5;
static constexpr uint32_t GROUP = 16;
static constexpr size_t PAYLOAD = 32 * 1024;
static constexpr size_t TOTAL = size_t(FRAMES) * PAYLOAD;

#pragma pack(push, 1)
struct Header { uint32_t magic, sequence, length, checksum; };
struct BulkHeader { uint32_t magic, length, checksum; };
#pragma pack(pop)

static uint32_t hash32(const uint8_t* p, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 16777619u;
    return h;
}
struct SendStats { uint64_t calls = 0, bytes = 0; };
static bool send_all(int fd, const uint8_t* p, size_t n, SendStats& stats) {
    while (n) {
        ++stats.calls;
        ssize_t k = send(fd, p, n, MSG_NOSIGNAL);
        if (k <= 0) return false;
        stats.bytes += uint64_t(k);
        p += k;
        n -= size_t(k);
    }
    return true;
}
static bool recv_all(int fd, uint8_t* p, size_t n) {
    while (n) {
        ssize_t k = recv(fd, p, n, MSG_WAITALL);
        if (k <= 0) return false;
        p += k;
        n -= size_t(k);
    }
    return true;
}
static int server_run(int listener, int mode) {
    int fd = accept(listener, nullptr, nullptr);
    if (fd < 0) return 2;
    std::vector<uint8_t> data(mode == 2 ? TOTAL : PAYLOAD);
    bool ok = true;
    if (mode == 2) {
        BulkHeader h{};
        ok = recv_all(fd, reinterpret_cast<uint8_t*>(&h), sizeof(h)) &&
             h.magic == MAGIC && h.length == TOTAL &&
             recv_all(fd, data.data(), TOTAL) &&
             hash32(data.data(), TOTAL) == h.checksum;
    } else {
        for (uint32_t i = 0; i < FRAMES && ok; ++i) {
            Header h{};
            ok = recv_all(fd, reinterpret_cast<uint8_t*>(&h), sizeof(h)) &&
                 h.magic == MAGIC && h.sequence == i && h.length == PAYLOAD &&
                 recv_all(fd, data.data(), PAYLOAD) &&
                 hash32(data.data(), PAYLOAD) == h.checksum;
        }
    }
    close(fd);
    return ok ? 0 : 3;
}
struct Sample { double seconds; uint64_t calls, bytes; bool integrity; };

static Sample run_once(int mode, const std::vector<uint8_t>& payload) {
    Sample out{};
    int listener = socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) return out;
    int yes = 1;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (bind(listener, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
        listen(listener, 1) < 0) { close(listener); return out; }
    socklen_t alen = sizeof(addr);
    if (getsockname(listener, reinterpret_cast<sockaddr*>(&addr), &alen) < 0) {
        close(listener); return out;
    }
    pid_t child = fork();
    if (child < 0) { close(listener); return out; }
    if (child == 0) {
        int rc = server_run(listener, mode);
        close(listener);
        _exit(rc);
    }
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0 || connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        if (fd >= 0) close(fd);
        kill(child, SIGTERM);
        waitpid(child, nullptr, 0);
        close(listener);
        return out;
    }

    SendStats stats;
    const uint32_t frame_sum = hash32(payload.data(), PAYLOAD);
    auto t0 = Clock::now();
    bool sent = true;
    if (mode == 2) {
        BulkHeader h{MAGIC, uint32_t(TOTAL), hash32(payload.data(), TOTAL)};
        sent = send_all(fd, reinterpret_cast<uint8_t*>(&h), sizeof(h), stats) &&
               send_all(fd, payload.data(), TOTAL, stats);
    } else if (mode == 0) {
        for (uint32_t i = 0; i < FRAMES && sent; ++i) {
            Header h{MAGIC, i, uint32_t(PAYLOAD), frame_sum};
            sent = send_all(fd, reinterpret_cast<uint8_t*>(&h), sizeof(h), stats) &&
                   send_all(fd, payload.data() + size_t(i) * PAYLOAD, PAYLOAD, stats);
        }
    } else {
        std::vector<uint8_t> batch((sizeof(Header) + PAYLOAD) * GROUP);
        for (uint32_t base = 0; base < FRAMES && sent; base += GROUP) {
            size_t off = 0;
            for (uint32_t j = 0; j < GROUP; ++j) {
                Header h{MAGIC, base + j, uint32_t(PAYLOAD), frame_sum};
                std::memcpy(batch.data() + off, &h, sizeof(h)); off += sizeof(h);
                std::memcpy(batch.data() + off,
                            payload.data() + size_t(base + j) * PAYLOAD, PAYLOAD);
                off += PAYLOAD;
            }
            sent = send_all(fd, batch.data(), off, stats);
        }
    }
    shutdown(fd, SHUT_WR);
    close(fd);
    int status = 0;
    waitpid(child, &status, 0);
    close(listener);
    out.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
    out.calls = stats.calls;
    out.bytes = stats.bytes;
    out.integrity = sent && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    return out;
}
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
static bool run_mode(const char* name, int mode, const std::vector<uint8_t>& payload) {
    // One warm-up is discarded; five measured repetitions follow.
    (void)run_once(mode, payload);
    std::vector<Sample> samples;
    for (uint32_t i = 0; i < REPEATS; ++i) samples.push_back(run_once(mode, payload));
    std::vector<double> times;
    bool ok = true;
    uint64_t calls = 0, bytes = 0;
    for (const auto& s : samples) {
        times.push_back(s.seconds);
        ok = ok && s.integrity && s.bytes > 0 && s.calls > 0;
        calls += s.calls;
        bytes += s.bytes;
    }
    const double med = median(times);
    const auto mm = std::minmax_element(times.begin(), times.end());
    std::cout << "mode=" << name << " repeats=" << REPEATS
              << " payload_bytes=" << TOTAL
              << " app_bytes=" << samples.back().bytes
              << " send_calls=" << samples.back().calls
              << " median_MB_s=" << (TOTAL / 1e6 / med)
              << " min_seconds=" << *mm.first << " max_seconds=" << *mm.second
              << " integrity=" << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}
int main() {
    std::vector<uint8_t> payload(TOTAL);
    for (size_t i = 0; i < TOTAL; ++i) payload[i] = uint8_t((i * 31u + 7u) & 255u);
    bool a = run_mode("framed_single", 0, payload);
    bool b = run_mode("framed_group16", 1, payload);
    bool c = run_mode("plain_bulk", 2, payload);
    return a && b && c ? 0 : 1;
}
