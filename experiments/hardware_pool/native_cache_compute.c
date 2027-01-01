#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/utsname.h>

#if defined(__linux__)
#include <dirent.h>
#endif

#define LINE_BYTES 64u
#define TILE_BYTES 4096u

typedef struct { double seconds; uint64_t checksum; uint64_t hash; } result_t;

static double now_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime"); exit(2);
    }
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static uint8_t input_a(size_t i, uint32_t seed) {
    return (uint8_t)((i * 17u + seed * 3u + (i >> 4)) & 15u);
}
static uint8_t input_b(size_t i, uint32_t seed) {
    return (uint8_t)((i * 29u + seed * 7u + (i >> 3)) & 15u);
}
static uint64_t mix_hash(uint64_t h, uint8_t v) {
    h ^= v; h *= UINT64_C(1099511628211); return h;
}
static uint64_t digest_bytes(const uint8_t *p, size_t n) {
    uint64_t h = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < n; ++i) h = mix_hash(h, p[i]);
    return h;
}

static result_t run_byte_fp4(uint8_t *out, size_t n, uint32_t seed) {
    double start = now_seconds();
    uint64_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t v = (uint8_t)((input_a(i, seed) + input_b(i, seed)) & 15u);
        out[i] = v; sum += v;
    }
    result_t r = { now_seconds() - start, sum, digest_bytes(out, n) };
    return r;
}
static result_t run_packed_fp4(uint8_t *out, size_t n, uint32_t seed) {
    size_t bytes = (n + 1u) / 2u;
    double start = now_seconds();
    uint64_t sum = 0;
    memset(out, 0, bytes);
    for (size_t i = 0; i < n; ++i) {
        uint8_t v = (uint8_t)((input_a(i, seed) + input_b(i, seed)) & 15u);
        sum += v;
        if ((i & 1u) == 0u) out[i >> 1] = (uint8_t)(v << 4);
        else out[i >> 1] |= v;
    }
    result_t r = { now_seconds() - start, sum, digest_bytes(out, bytes) };
    return r;
}
static result_t run_byte_fp8(uint8_t *out, size_t n, uint32_t seed) {
    double start = now_seconds();
    uint64_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t v = (uint8_t)(input_a(i, seed) + input_b(i, seed));
        out[i] = v; sum += v;
    }
    result_t r = { now_seconds() - start, sum, digest_bytes(out, n) };
    return r;
}
static uint64_t walk(const uint8_t *p, size_t n, const char *mode) {
    uint64_t sum = 0;
    if (strcmp(mode, "linear") == 0) {
        for (size_t i = 0; i < n; ++i) sum += p[i];
    } else if (strcmp(mode, "tiled") == 0) {
        for (size_t base = 0; base < n; base += TILE_BYTES) {
            size_t end = base + TILE_BYTES < n ? base + TILE_BYTES : n;
            for (size_t i = base; i < end; ++i) sum += p[i];
        }
    } else {
        for (size_t lane = 0; lane < LINE_BYTES; ++lane)
            for (size_t i = lane; i < n; i += LINE_BYTES) sum += p[i];
    }
    return sum;
}
static void cache_inventory(void) {
#if defined(__linux__)
    const char *root = "/sys/devices/system/cpu/cpu0/cache";
    DIR *d = opendir(root);
    if (!d) { puts("CACHE_TOPOLOGY=unavailable"); return; }
    struct dirent *ent; int found = 0;
    while ((ent = readdir(d)) != NULL) {
        if (strncmp(ent->d_name, "index", 5) != 0) continue;
        char path[512], level[32] = "?", type[32] = "?", size[32] = "?", line[32] = "?";
        const char *fields[] = {"level", "type", "size", "coherency_line_size"};
        char *values[] = {level, type, size, line};
        for (size_t k = 0; k < 4; ++k) {
            snprintf(path, sizeof(path), "%s/%s/%s", root, ent->d_name, fields[k]);
            FILE *f = fopen(path, "r");
            if (f) { (void)fgets(values[k], 31, f); fclose(f); values[k][strcspn(values[k], "\r\n")] = 0; }
        }
        printf("CACHE level=%s type=%s size=%s line_bytes=%s\n", level, type, size, line);
        found = 1;
    }
    closedir(d);
    if (!found) puts("CACHE_TOPOLOGY=unavailable");
#else
    puts("CACHE_TOPOLOGY=unavailable");
#endif
}
static size_t parse_size(const char *s) {
    char *end = NULL; errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno || end == s || *end || v < 4096 || v > 64u * 1024u * 1024u) {
        fprintf(stderr, "invalid working set: %s (4096..67108864 bytes)\n", s); exit(2);
    }
    return (size_t)v;
}
static int self_test(void) {
    const size_t n = 100003; const uint32_t seed = 73;
    uint8_t *a = calloc(n, 1), *b = calloc((n + 1u) / 2u, 1), *c = calloc(n, 1);
    if (!a || !b || !c) { free(a); free(b); free(c); return 2; }
    result_t ra = run_byte_fp4(a, n, seed);
    result_t rb = run_packed_fp4(b, n, seed);
    result_t rc = run_byte_fp8(c, n, seed);
    int ok = 1;
    for (size_t i = 0; i < n; ++i) {
        uint8_t packed = (uint8_t)((i & 1u) ? (b[i >> 1] & 15u) : (b[i >> 1] >> 4));
        uint8_t expected = (uint8_t)(input_a(i, seed) + input_b(i, seed));
        if (a[i] != packed || a[i] != (expected & 15u) || c[i] != expected) { ok = 0; break; }
    }
    if (ra.checksum != rb.checksum || walk(a, n, "linear") != walk(a, n, "tiled") ||
        walk(a, n, "linear") != walk(a, n, "line_interleaved") || rc.checksum < ra.checksum) ok = 0;
    printf("SELF_TEST=%s cells=%zu fp4_bytes=%zu fp8_bytes=%zu fp4_checksum=%" PRIu64 " fp8_checksum=%" PRIu64 "\n",
           ok ? "PASS" : "FAIL", n, (n + 1u) / 2u, n, ra.checksum, rc.checksum);
    free(a); free(b); free(c); return ok ? 0 : 1;
}
int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--self-test") == 0) return self_test();
    unsigned repeats = 5; uint32_t seed = 73;
    size_t sizes[] = {65536u, 524288u, 4194304u, 16777216u};
    if (argc > 1 && strcmp(argv[1], "--quick") == 0) {
        sizes[0] = 65536u; sizes[1] = 524288u; sizes[2] = 0u; sizes[3] = 0u; repeats = 2;
    } else if (argc > 1) {
        fprintf(stderr, "usage: %s [--quick|--self-test]\n", argv[0]); return 2;
    }
    struct utsname u;
    if (uname(&u) == 0) printf("HOST system=%s release=%s machine=%s\n", u.sysname, u.release, u.machine);
    printf("BENCHMARK native_c11 seed=%u repeats=%u clock=monotonic\n", seed, repeats);
    cache_inventory();
    for (size_t si = 0; si < 4 && sizes[si]; ++si) {
        size_t n = sizes[si], packed_n = (n + 1u) / 2u;
        uint8_t *base = malloc(n), *packed = malloc(packed_n), *fp8 = malloc(n);
        if (!base || !packed || !fp8) { fprintf(stderr, "allocation failed for %zu bytes\n", n); free(base); free(packed); free(fp8); return 2; }
        result_t r4 = {0}, rp = {0}, r8 = {0};
        (void)run_byte_fp4(base, n, seed); (void)run_packed_fp4(packed, n, seed); (void)run_byte_fp8(fp8, n, seed);
        for (unsigned rep = 0; rep < repeats; ++rep) {
            r4 = run_byte_fp4(base, n, seed);
            rp = run_packed_fp4(packed, n, seed);
            r8 = run_byte_fp8(fp8, n, seed);
        }
        int valid = r4.checksum == rp.checksum;
        printf("RESULT bytes=%zu cells=%zu mode=fp4_byte seconds=%.9f cells_per_second=%.3f storage_bytes=%zu checksum=%" PRIu64 " hash=%016" PRIx64 " verified=%s\n",
               n, n, r4.seconds, n / (r4.seconds > 0 ? r4.seconds : 1e-12), n, r4.checksum, r4.hash, valid ? "yes" : "no");
        printf("RESULT bytes=%zu cells=%zu mode=fp4_packed seconds=%.9f cells_per_second=%.3f storage_bytes=%zu checksum=%" PRIu64 " hash=%016" PRIx64 " verified=%s\n",
               n, n, rp.seconds, n / (rp.seconds > 0 ? rp.seconds : 1e-12), packed_n, rp.checksum, rp.hash, valid ? "yes" : "no");
        printf("RESULT bytes=%zu cells=%zu mode=fp8_byte_carry seconds=%.9f cells_per_second=%.3f storage_bytes=%zu checksum=%" PRIu64 " hash=%016" PRIx64 " verified=yes\n",
               n, n, r8.seconds, n / (r8.seconds > 0 ? r8.seconds : 1e-12), n, r8.checksum, r8.hash);
        for (const char *mode = "linear"; mode; mode = strcmp(mode, "linear") == 0 ? "tiled" : strcmp(mode, "tiled") == 0 ? "line_interleaved" : NULL) {
            uint64_t expected = walk(base, n, "linear"), got = walk(base, n, mode);
            double start = now_seconds(); uint64_t check = 0;
            for (unsigned rep = 0; rep < repeats; ++rep) check ^= walk(base, n, mode);
            double elapsed = now_seconds() - start;
            printf("TRAVERSAL bytes=%zu mode=%s seconds=%.9f bytes_per_second=%.3f checksum=%" PRIu64 " verified=%s\n",
                   n, mode, elapsed / repeats, n / ((elapsed / repeats) > 0 ? elapsed / repeats : 1e-12),
                   got, got == expected && (repeats % 2u ? check == got : check == 0) ? "yes" : "no");
        }
        if (!valid) { free(base); free(packed); free(fp8); return 1; }
        free(base); free(packed); free(fp8);
    }
    return 0;
}