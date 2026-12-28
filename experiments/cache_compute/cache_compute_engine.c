#define _POSIX_C_SOURCE 200809L
#include "matrixflow_fp4_kernels.h"

#include <dirent.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <ctype.h>

#define ARRAY_COUNT 9u
#ifndef LATTICE_SIDE
#define LATTICE_SIDE 32u
#endif
#define LATTICE_TILE_BYTES (LATTICE_SIDE * LATTICE_SIDE)
#define MAX_REPEATS 7u

typedef struct {
    size_t l1;
    size_t l2;
    size_t l3;
    size_t line;
    int sysfs_ok;
    char l1_shared[64];
    char l2_shared[64];
    char l3_shared[64];
} CacheInfo;

typedef struct {
    size_t l1_tile;
    size_t l2_tile;
    size_t l3_tile;
} TilePlan;

typedef struct {
    uint8_t *a, *b, *c, *d;
    uint8_t *sum, *carry1, *mixed, *out, *carry2;
    size_t bytes;
    int tiled;
    size_t side;
} Data;

typedef struct {
    uint64_t sum;
    uint64_t carry1;
    uint64_t mixed;
    uint64_t out;
    uint64_t carry2;
} Checksums;

typedef struct {
    const char *id;
    const char *name;
    double median_ms;
    double logical_fp4_lane_gops;
    Checksums checksums;
} Result;

static const size_t profiles[] = {
    256u << 10, 1u << 20, 4u << 20, 16u << 20, 64u << 20
};

static double monotonic_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static size_t parse_cache_size(const char *text) {
    char *end = NULL;
    double value = strtod(text, &end);
    if (end == text || value <= 0.0) return 0;
    while (*end && isspace((unsigned char)*end)) ++end;
    if (*end == 'K' || *end == 'k') value *= 1024.0;
    else if (*end == 'M' || *end == 'm') value *= 1024.0 * 1024.0;
    else if (*end == 'G' || *end == 'g') value *= 1024.0 * 1024.0 * 1024.0;
    if (value > (double)SIZE_MAX) return 0;
    return (size_t)value;
}

static int read_text(const char *path, char *out, size_t capacity) {
    FILE *f = fopen(path, "r");
    size_t n;
    if (f == NULL) return 0;
    n = fread(out, 1, capacity - 1u, f);
    fclose(f);
    out[n] = '\0';
    while (n > 0 && isspace((unsigned char)out[n - 1u])) out[--n] = '\0';
    return n > 0;
}

static int is_cpu_directory(const char *name) {
    if (strncmp(name, "cpu", 3) != 0 || !isdigit((unsigned char)name[3])) return 0;
    for (size_t i = 3; name[i] != '\0'; ++i)
        if (!isdigit((unsigned char)name[i])) return 0;
    return 1;
}

static void detect_cache(CacheInfo *info) {
    DIR *cpus;
    struct dirent *cpu_entry;
    memset(info, 0, sizeof(*info));
    cpus = opendir("/sys/devices/system/cpu");
    if (cpus != NULL) {
        while ((cpu_entry = readdir(cpus)) != NULL) {
            DIR *indexes;
            struct dirent *entry;
            char cpu_path[320];
            if (!is_cpu_directory(cpu_entry->d_name)) continue;
            snprintf(cpu_path, sizeof(cpu_path), "/sys/devices/system/cpu/%s/cache",
                     cpu_entry->d_name);
            indexes = opendir(cpu_path);
            if (indexes == NULL) continue;
            while ((entry = readdir(indexes)) != NULL) {
                char base[640], path[768], value[128];
                int level = 0;
                size_t bytes = 0, line = 0;
                if (strncmp(entry->d_name, "index", 5) != 0) continue;
                snprintf(base, sizeof(base), "%s/%s", cpu_path, entry->d_name);
                snprintf(path, sizeof(path), "%s/level", base);
                if (read_text(path, value, sizeof(value))) level = atoi(value);
                snprintf(path, sizeof(path), "%s/type", base);
                if (!read_text(path, value, sizeof(value))) continue;
                if (strcmp(value, "Data") != 0 && strcmp(value, "Unified") != 0) continue;
                snprintf(path, sizeof(path), "%s/size", base);
                if (read_text(path, value, sizeof(value))) bytes = parse_cache_size(value);
                snprintf(path, sizeof(path), "%s/coherency_line_size", base);
                if (read_text(path, value, sizeof(value))) line = (size_t)strtoull(value, NULL, 10);
                snprintf(path, sizeof(path), "%s/shared_cpu_list", base);
                if (level == 1 && bytes > info->l1) {
                    info->l1 = bytes;
                    if (read_text(path, info->l1_shared, sizeof(info->l1_shared)) == 0)
                        info->l1_shared[0] = '\0';
                } else if (level == 2 && bytes > info->l2) {
                    info->l2 = bytes;
                    if (read_text(path, info->l2_shared, sizeof(info->l2_shared)) == 0)
                        info->l2_shared[0] = '\0';
                } else if (level == 3 && bytes > info->l3) {
                    info->l3 = bytes;
                    if (read_text(path, info->l3_shared, sizeof(info->l3_shared)) == 0)
                        info->l3_shared[0] = '\0';
                }
                if (line > info->line) info->line = line;
            }
            closedir(indexes);
        }
        closedir(cpus);
    }
    info->sysfs_ok = info->l1 > 0 || info->l2 > 0 || info->l3 > 0;
    /* Conservative planning fallbacks only; the report flags their use. */
    if (info->l1 == 0) info->l1 = 32u << 10;
    if (info->l2 == 0) info->l2 = 256u << 10;
    if (info->l3 == 0) info->l3 = 4u << 20;
    if (info->line == 0) info->line = 64;
}
static size_t cache_tile(size_t capacity) {
    size_t value = (capacity / 2u) / ARRAY_COUNT;
    value &= ~(size_t)63u;
    if (value < 256u) value = 256u;
    return value;
}

static TilePlan make_tile_plan(const CacheInfo *cache, size_t bytes) {
    TilePlan plan;
    plan.l1_tile = cache_tile(cache->l1);
    plan.l2_tile = cache_tile(cache->l2);
    plan.l3_tile = cache_tile(cache->l3);
    if (plan.l2_tile < plan.l1_tile) plan.l2_tile = plan.l1_tile;
    if (plan.l3_tile < plan.l2_tile) plan.l3_tile = plan.l2_tile;
    if (plan.l1_tile > bytes) plan.l1_tile = bytes;
    if (plan.l2_tile > bytes) plan.l2_tile = bytes;
    if (plan.l3_tile > bytes) plan.l3_tile = bytes;
    return plan;
}

static size_t integer_sqrt(size_t value) {
    size_t lo = 0, hi = value;
    while (lo + 1u < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (mid <= value / mid) lo = mid;
        else hi = mid;
    }
    return lo;
}

static size_t lattice_offset(size_t logical, size_t side) {
    size_t y = logical / side;
    size_t x = logical % side;
    size_t grid = side / LATTICE_SIDE;
    size_t outer_y = y / LATTICE_SIDE;
    size_t outer_x = x / LATTICE_SIDE;
    size_t inner_y = y % LATTICE_SIDE;
    size_t inner_x = x % LATTICE_SIDE;
    return ((outer_y * grid + outer_x) * LATTICE_TILE_BYTES) +
           inner_y * LATTICE_SIDE + inner_x;
}

static uint8_t input_byte(size_t index, uint32_t seed) {
    uint32_t x = (uint32_t)index ^ (seed * UINT32_C(0x9e3779b9));
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    x *= UINT32_C(0x85ebca6b);
    x ^= x >> 16;
    return (uint8_t)x;
}

static void free_data(Data *data) {
    free(data->a); free(data->b); free(data->c); free(data->d);
    free(data->sum); free(data->carry1); free(data->mixed);
    free(data->out); free(data->carry2);
    memset(data, 0, sizeof(*data));
}

static int alloc_data(Data *data, size_t bytes, int tiled) {
    uint8_t **items[ARRAY_COUNT];
    memset(data, 0, sizeof(*data));
    data->bytes = bytes;
    data->tiled = tiled;
    data->side = integer_sqrt(bytes);
    items[0] = &data->a; items[1] = &data->b;
    items[2] = &data->c; items[3] = &data->d;
    items[4] = &data->sum; items[5] = &data->carry1;
    items[6] = &data->mixed; items[7] = &data->out;
    items[8] = &data->carry2;
    for (size_t i = 0; i < ARRAY_COUNT; ++i) {
        *items[i] = (uint8_t *)aligned_alloc(64u, bytes);
        if (*items[i] == NULL) {
            free_data(data);
            return 0;
        }
    }
    return 1;
}

static void init_data(Data *data) {
    for (size_t logical = 0; logical < data->bytes; ++logical) {
        size_t p = data->tiled ? lattice_offset(logical, data->side) : logical;
        data->a[p] = input_byte(logical, 1u);
        data->b[p] = input_byte(logical, 2u);
        data->c[p] = input_byte(logical, 3u);
        data->d[p] = input_byte(logical, 4u);
    }
}

static void apply_stage(Data *data, const mf_fp4_backend *backend,
                        unsigned stage, size_t offset, size_t length) {
    if (stage == 0u) {
        backend->add_independent_lanes(data->a + offset, data->b + offset,
                                       data->sum + offset, data->carry1 + offset, length);
    } else if (stage == 1u) {
        for (size_t i = 0; i < length; ++i)
            data->mixed[offset + i] = (uint8_t)(data->sum[offset + i] ^ data->c[offset + i]);
    } else {
        backend->add_independent_lanes(data->mixed + offset, data->d + offset,
                                       data->out + offset, data->carry2 + offset, length);
    }
}

static void run_baseline(Data *data, const mf_fp4_backend *backend) {
    apply_stage(data, backend, 0u, 0u, data->bytes);
    apply_stage(data, backend, 1u, 0u, data->bytes);
    apply_stage(data, backend, 2u, 0u, data->bytes);
}

/* Three nested cache budgets. Each stage remains a separate full-dataset pass,
 * so this isolates blocking from the temporal fusion used in strategy C. */
static void run_cache_blocked(Data *data, const mf_fp4_backend *backend,
                              const TilePlan *plan) {
    for (unsigned stage = 0; stage < 3u; ++stage) {
        for (size_t l3 = 0; l3 < data->bytes; l3 += plan->l3_tile) {
            size_t l3_end = l3 + plan->l3_tile;
            if (l3_end > data->bytes) l3_end = data->bytes;
            for (size_t l2 = l3; l2 < l3_end; l2 += plan->l2_tile) {
                size_t l2_end = l2 + plan->l2_tile;
                if (l2_end > l3_end) l2_end = l3_end;
                for (size_t l1 = l2; l1 < l2_end; l1 += plan->l1_tile) {
                    size_t l1_end = l1 + plan->l1_tile;
                    if (l1_end > l2_end) l1_end = l2_end;
                    apply_stage(data, backend, stage, l1, l1_end - l1);
                }
            }
        }
    }
}

/* Strategy C executes all stages against one L2-sized tile before advancing.
 * This keeps intermediate values hot and avoids three whole-array passes. */
static void run_fused(Data *data, const mf_fp4_backend *backend, size_t tile_bytes) {
    for (size_t offset = 0; offset < data->bytes; offset += tile_bytes) {
        size_t length = tile_bytes;
        if (offset + length > data->bytes) length = data->bytes - offset;
        apply_stage(data, backend, 0u, offset, length);
        apply_stage(data, backend, 1u, offset, length);
        apply_stage(data, backend, 2u, offset, length);
    }
}

/* D uses [outer_row][outer_col][inner_row][inner_col] 4D tiled storage.
 * Each 32x32 cell is contiguous, but logical row-major elements are remapped
 * into cell-major order. The arithmetic and input values are unchanged. */
static void run_multidimensional(Data *data, const mf_fp4_backend *backend) {
    size_t grid = data->side / LATTICE_SIDE;
    for (size_t outer_y = 0; outer_y < grid; ++outer_y) {
        for (size_t outer_x = 0; outer_x < grid; ++outer_x) {
            size_t cell = (outer_y * grid + outer_x) * LATTICE_TILE_BYTES;
            apply_stage(data, backend, 0u, cell, LATTICE_TILE_BYTES);
            apply_stage(data, backend, 1u, cell, LATTICE_TILE_BYTES);
            apply_stage(data, backend, 2u, cell, LATTICE_TILE_BYTES);
        }
    }
}

static uint64_t hash_logical(const uint8_t *bytes, size_t length,
                             int tiled, size_t side) {
    uint64_t hash = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < length; ++i) {
        size_t p = tiled ? lattice_offset(i, side) : i;
        hash ^= bytes[p];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static Checksums collect_checksums(const Data *data) {
    Checksums c;
    c.sum = hash_logical(data->sum, data->bytes, data->tiled, data->side);
    c.carry1 = hash_logical(data->carry1, data->bytes, data->tiled, data->side);
    c.mixed = hash_logical(data->mixed, data->bytes, data->tiled, data->side);
    c.out = hash_logical(data->out, data->bytes, data->tiled, data->side);
    c.carry2 = hash_logical(data->carry2, data->bytes, data->tiled, data->side);
    return c;
}

static int same_checksums(const Checksums *a, const Checksums *b) {
    return a->sum == b->sum && a->carry1 == b->carry1 &&
           a->mixed == b->mixed && a->out == b->out && a->carry2 == b->carry2;
}

static void scalar_lane(uint8_t a, uint8_t b, uint8_t *sum, uint8_t *flags) {
    unsigned lo = (unsigned)(a & 15u) + (unsigned)(b & 15u);
    unsigned hi = (unsigned)(a >> 4) + (unsigned)(b >> 4);
    *sum = (uint8_t)(((hi & 15u) << 4) | (lo & 15u));
    *flags = (uint8_t)((lo >> 4) | ((hi >> 4) << 1));
}

static int verify_scalar_reference(const Data *data) {
    for (size_t logical = 0; logical < data->bytes; ++logical) {
        size_t p = data->tiled ? lattice_offset(logical, data->side) : logical;
        uint8_t sum, flags, final_sum, final_flags;
        scalar_lane(data->a[p], data->b[p], &sum, &flags);
        if (data->sum[p] != sum || data->carry1[p] != flags) return 0;
        uint8_t mixed = (uint8_t)(sum ^ data->c[p]);
        if (data->mixed[p] != mixed) return 0;
        scalar_lane(mixed, data->d[p], &final_sum, &final_flags);
        if (data->out[p] != final_sum || data->carry2[p] != final_flags) return 0;
    }
    return 1;
}

static uint32_t next_random(uint32_t *state) {
    uint32_t x = *state;
    if (x == 0u) x = UINT32_C(0x6d2b79f5);
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void shuffle_flat_order(unsigned order[3], uint32_t seed, size_t profile_bytes) {
    uint32_t state = seed ^ (uint32_t)profile_bytes ^ (uint32_t)(profile_bytes >> 32);
    for (unsigned i = 2u; i > 0u; --i) {
        unsigned j = next_random(&state) % (i + 1u);
        unsigned tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
    }
}

static double median(double *values, unsigned count) {
    for (unsigned i = 0; i < count; ++i) {
        for (unsigned j = i + 1u; j < count; ++j) {
            if (values[j] < values[i]) {
                double tmp = values[i]; values[i] = values[j]; values[j] = tmp;
            }
        }
    }
    return (count & 1u) ? values[count / 2u]
                        : (values[count / 2u - 1u] + values[count / 2u]) / 2.0;
}

typedef void (*run_fn)(Data *, const mf_fp4_backend *, const TilePlan *);

static void call_baseline(Data *d, const mf_fp4_backend *b, const TilePlan *p) {
    (void)p; run_baseline(d, b);
}
static void call_blocked(Data *d, const mf_fp4_backend *b, const TilePlan *p) {
    run_cache_blocked(d, b, p);
}
static void call_fused(Data *d, const mf_fp4_backend *b, const TilePlan *p) {
    run_fused(d, b, p->l2_tile);
}
static void call_lattice(Data *d, const mf_fp4_backend *b, const TilePlan *p) {
    (void)p; run_multidimensional(d, b);
}

static Result measure(const char *id, const char *name, Data *data,
                      const mf_fp4_backend *backend, const TilePlan *plan,
                      run_fn fn, unsigned repeats) {
    double samples[MAX_REPEATS];
    Result result;
    fn(data, backend, plan); /* warm-up */
    for (unsigned r = 0; r < repeats; ++r) {
        double start = monotonic_seconds();
        fn(data, backend, plan);
        samples[r] = monotonic_seconds() - start;
        if (samples[r] <= 0.0) samples[r] = 1e-9;
    }
    result.id = id;
    result.name = name;
    result.median_ms = median(samples, repeats) * 1000.0;
    result.logical_fp4_lane_gops =
        (4.0 * (double)data->bytes) / (result.median_ms / 1000.0) / 1e9;
    result.checksums = collect_checksums(data);
    return result;
}

static void print_checksums(const Checksums *c) {
    printf("\"checksums\":{\"sum\":\"%016" PRIx64
           "\",\"carry1\":\"%016" PRIx64
           "\",\"mixed\":\"%016" PRIx64
           "\",\"out\":\"%016" PRIx64
           "\",\"carry2\":\"%016" PRIx64 "\"}",
           c->sum, c->carry1, c->mixed, c->out, c->carry2);
}

static const char *architecture(void) {
#if defined(__aarch64__)
    return "aarch64";
#elif defined(__x86_64__)
    return "x86_64";
#else
    return "unknown";
#endif
}

int main(int argc, char **argv) {
    size_t max_bytes = 64u << 20;
    unsigned repeats = 3u;
    uint32_t order_seed = 1u;
    CacheInfo cache;
    TilePlan plan;
    mf_fp4_backend backend;
    size_t profiles_run = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--max-bytes") == 0 && i + 1 < argc)
            max_bytes = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--repeats") == 0 && i + 1 < argc)
            repeats = (unsigned)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--order-seed") == 0 && i + 1 < argc)
            order_seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else {
            fprintf(stderr, "usage: %s [--max-bytes N] [--repeats 3] [--order-seed N]\\n", argv[0]);
            return 2;
        }
    }
    if (max_bytes < profiles[0] || max_bytes > profiles[4] ||
        repeats == 0u || repeats > MAX_REPEATS) {
        fprintf(stderr, "max-bytes must be 256 KiB..64 MiB; repeats must be 1..7\\n");
        return 2;
    }

    detect_cache(&cache);
    plan = make_tile_plan(&cache, max_bytes);
    backend = mf_fp4_choose_backend();
    printf("{\"schema\":\"matrixflow-cache-compute-engine-v1\",");
    printf("\"architecture\":\"%s\",\"backend\":\"%s\",", architecture(), backend.name);
    printf("\"cache\":{\"sysfs_detected\":%s,\"l1_data_bytes\":%zu,"
           "\"l2_bytes\":%zu,\"l3_bytes\":%zu,\"line_bytes\":%zu,"
           "\"l1_shared_cpus\":\"%s\",\"l2_shared_cpus\":\"%s\","
           "\"l3_shared_cpus\":\"%s\"},",
           cache.sysfs_ok ? "true" : "false", cache.l1, cache.l2, cache.l3,
           cache.line, cache.l1_shared, cache.l2_shared, cache.l3_shared);
    printf("\"tile_plan\":{\"l1_bytes_per_array\":%zu,\"l2_bytes_per_array\":%zu,"
           "\"l3_bytes_per_array\":%zu,\"cache_fraction_target\":0.5,"
           "\"active_array_budget\":%u},",
           plan.l1_tile, plan.l2_tile, plan.l3_tile, ARRAY_COUNT);
    printf("\"repeats\":%u,\"order_seed\":%u,\"lattice_cell_side\":%u,\"profiles\":[",
           repeats, order_seed, LATTICE_SIDE);

    for (size_t profile = 0; profile < sizeof(profiles) / sizeof(profiles[0]); ++profile) {
        size_t bytes = profiles[profile];
        size_t side;
        Data flat, lattice;
        Result results[4];
        Checksums expected;
        unsigned order[3] = {0u, 1u, 2u};
        static const char *flat_ids[3] = {"A", "B", "C"};
        static const char *flat_names[3] = {
            "baseline_flat", "cache_blocked", "fused_pipeline"
        };
        static run_fn flat_functions[3] = {
            call_baseline, call_blocked, call_fused
        };
        if (bytes > max_bytes) continue;
        side = integer_sqrt(bytes);
        if (side * side != bytes || side % LATTICE_SIDE != 0u) {
            fprintf(stderr, "profile is not compatible with %ux%u lattice cells: %zu\\n", LATTICE_SIDE, LATTICE_SIDE, bytes);
            return 3;
        }
        if (!alloc_data(&flat, bytes, 0)) {
            fprintf(stderr, "flat data allocation failed for %zu bytes\\n", bytes);
            return 4;
        }
        init_data(&flat);
        /* Produce the scalar-checked reference before timing any strategy. */
        run_baseline(&flat, &backend);
        if (!verify_scalar_reference(&flat)) {
            fprintf(stderr, "scalar reference mismatch in baseline for %zu bytes\\n", bytes);
            free_data(&flat); return 5;
        }
        expected = collect_checksums(&flat);
        shuffle_flat_order(order, order_seed + (uint32_t)profiles_run, bytes);
        for (unsigned position = 0; position < 3u; ++position) {
            unsigned strategy = order[position];
            results[strategy] = measure(flat_ids[strategy], flat_names[strategy],
                                        &flat, &backend, &plan,
                                        flat_functions[strategy], repeats);
            if (!same_checksums(&expected, &results[strategy].checksums)) {
                fprintf(stderr, "%s checksum mismatch for %zu bytes\\n",
                        flat_ids[strategy], bytes);
                free_data(&flat); return 6 + (int)strategy;
            }
        }
        free_data(&flat);

        if (!alloc_data(&lattice, bytes, 1)) {
            fprintf(stderr, "lattice data allocation failed for %zu bytes\\n", bytes);
            return 8;
        }
        init_data(&lattice);
        results[3] = measure("D", "multidimensional_4d_lattice", &lattice,
                             &backend, &plan, call_lattice, repeats);
        if (!same_checksums(&expected, &results[3].checksums) ||
            !verify_scalar_reference(&lattice)) {
            fprintf(stderr, "D multidimensional checksum/reference mismatch for %zu bytes\\n", bytes);
            free_data(&lattice); return 9;
        }
        free_data(&lattice);

        printf("%s{\"bytes_per_input_array\":%zu,\"logical_matrix_side\":%zu,"
               "\"aggregate_nine_array_footprint_bytes\":%zu,\"execution_order\":["
               "\"%s\",\"%s\",\"%s\",\"D\"],\"strategies\":[",
               profiles_run ? "," : "", bytes, side, bytes * ARRAY_COUNT,
               flat_ids[order[0]], flat_ids[order[1]], flat_ids[order[2]]);
        for (unsigned s = 0; s < 4u; ++s) {
            printf("%s{\"id\":\"%s\",\"name\":\"%s\",\"median_ms\":%.6f,"
                   "\"logical_fp4_lane_gops\":%.6f,",
                   s ? "," : "", results[s].id, results[s].name,
                   results[s].median_ms, results[s].logical_fp4_lane_gops);
            print_checksums(&results[s].checksums);
            printf("}");
        }
        printf("]}");
        ++profiles_run;
    }
    if (profiles_run == 0u) {
        fprintf(stderr, "no benchmark profiles selected\\n");
        return 10;
    }
    printf("],\"correctness\":\"passed\",\"profiles_run\":%zu,"
           "\"operations_per_input_byte\":4,"
           "\"operation_definition\":\"two independent-lane FP4 adds (two lanes each) plus one XOR stage\","
           "\"timing_note\":\"median wall-clock kernel time; initialization and checksum validation excluded\"}\n",
           profiles_run);
    return 0;
}
