#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zlib.h>

/*
 * MatrixFlow Holographic Memory Lab
 *
 * The associative trace is a 4D tensor: 12 value-bit planes x 8 x 8 x 8 x 8.
 * Each stored key contributes a bipolar codeword to each value-bit plane.
 * A cue reconstructs a candidate 12-bit slot by correlation (sign decoding).
 * The candidate is ALWAYS checked against an exact tag before payload access.
 *
 * The payload tier is lossless zlib-compressed pages addressed through a sparse
 * 4D lattice: [bank][plane][row][column], with eight coordinates per axis.
 */

#define MATRIX_SIDE 8u
#define MATRIX_SLOTS (MATRIX_SIDE * MATRIX_SIDE * MATRIX_SIDE * MATRIX_SIDE)
#define TRACE_FEATURES MATRIX_SLOTS
#define VALUE_BITS 12u
#define TRACE_CELLS (VALUE_BITS * TRACE_FEATURES)
#define TRACE_BYTES (TRACE_CELLS * sizeof(int16_t))
#define DEFAULT_MAX_RECORDS 512u
#define DEFAULT_PAGE_BYTES 4096u
#define DEFAULT_REPEATS 3u
#define MAX_PAGE_BYTES (1u << 20)
#define MAX_REPEATS 9u

typedef struct {
    uint64_t key;
    uint64_t checksum;
    uint32_t offset;
    uint32_t compressed_bytes;
    uint32_t raw_bytes;
    uint8_t valid;
} CellMeta;

typedef struct {
    CellMeta *cells;
    uint8_t *blob;
    size_t blob_bytes;
} Dataset;

typedef struct {
    uint64_t candidate_hits;
    uint64_t fallback_hits;
    uint64_t failed_reads;
} RecallStats;

static double monotonic_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static uint64_t mix64(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static uint64_t make_key(size_t slot) {
    return mix64(UINT64_C(0x4d465f484f4c4f31) ^ (uint64_t)slot);
}

static int code_sign(uint64_t key, size_t feature) {
    uint64_t salt = ((uint64_t)feature + UINT64_C(1)) * UINT64_C(0xd6e8feb86659fd93);
    return (mix64(key ^ salt) & UINT64_C(1)) ? 1 : -1;
}

static size_t coords_to_slot(unsigned bank, unsigned plane,
                             unsigned row, unsigned column) {
    return (((size_t)bank * MATRIX_SIDE + plane) * MATRIX_SIDE + row)
           * MATRIX_SIDE + column;
}

static size_t slot_to_4d(size_t slot) {
    unsigned column = (unsigned)(slot & 7u);
    unsigned row = (unsigned)((slot >> 3u) & 7u);
    unsigned plane = (unsigned)((slot >> 6u) & 7u);
    unsigned bank = (unsigned)((slot >> 9u) & 7u);
    return coords_to_slot(bank, plane, row, column);
}

static int16_t *trace_create(size_t records, const uint64_t *keys) {
    int16_t *trace = (int16_t *)calloc(TRACE_CELLS, sizeof(*trace));
    if (trace == NULL) return NULL;
    for (size_t slot = 0; slot < records; ++slot) {
        for (size_t feature = 0; feature < TRACE_FEATURES; ++feature) {
            int key_value = code_sign(keys[slot], feature);
            for (unsigned bit = 0; bit < VALUE_BITS; ++bit) {
                int value_sign = ((slot >> bit) & 1u) ? 1 : -1;
                size_t index = (size_t)bit * TRACE_FEATURES + feature;
                trace[index] = (int16_t)(trace[index] + key_value * value_sign);
            }
        }
    }
    return trace;
}

static uint16_t trace_read_slot(const int16_t *trace, uint64_t key) {
    int64_t scores[VALUE_BITS] = {0};
    for (size_t feature = 0; feature < TRACE_FEATURES; ++feature) {
        int key_value = code_sign(key, feature);
        for (unsigned bit = 0; bit < VALUE_BITS; ++bit) {
            size_t index = (size_t)bit * TRACE_FEATURES + feature;
            scores[bit] += (int64_t)trace[index] * key_value;
        }
    }
    uint16_t slot = 0;
    for (unsigned bit = 0; bit < VALUE_BITS; ++bit) {
        if (scores[bit] > 0) slot = (uint16_t)(slot | (uint16_t)(1u << bit));
    }
    return slot;
}

static size_t linear_find(const CellMeta *cells, size_t records, uint64_t key) {
    for (size_t i = 0; i < records; ++i) {
        size_t slot = slot_to_4d(i);
        if (cells[slot].valid && cells[slot].key == key) return slot;
    }
    return MATRIX_SLOTS;
}

static size_t holographic_find(const int16_t *trace, const CellMeta *cells,
                               size_t records, uint64_t key, RecallStats *stats) {
    size_t candidate = slot_to_4d((size_t)trace_read_slot(trace, key));
    if (candidate < MATRIX_SLOTS && cells[candidate].valid && cells[candidate].key == key) {
        if (stats != NULL) stats->candidate_hits++;
        return candidate;
    }
    candidate = linear_find(cells, records, key);
    if (candidate < MATRIX_SLOTS) {
        if (stats != NULL) stats->fallback_hits++;
        return candidate;
    }
    if (stats != NULL) stats->failed_reads++;
    return MATRIX_SLOTS;
}

static void fill_page(uint8_t *page, size_t bytes, size_t slot, int random_data) {
    uint64_t state = make_key(slot) ^ UINT64_C(0xa0761d6478bd642f);
    if (random_data) {
        for (size_t i = 0; i < bytes; ++i) {
            state = mix64(state + (uint64_t)i + UINT64_C(0xe7037ed1a0b428db));
            page[i] = (uint8_t)(state >> 56);
        }
    } else {
        /* A repeatable, tile-structured page with a slot-specific pattern. */
        for (size_t i = 0; i < bytes; ++i) {
            size_t p = i & 127u;
            page[i] = (uint8_t)((p * 37u + (p >> 2u) * 13u + slot * 29u) & 0xffu);
        }
    }
}

static int dataset_build(Dataset *dataset, size_t records, size_t page_bytes,
                         const uint64_t *keys, int random_data) {
    uLong bound = compressBound((uLong)page_bytes);
    size_t temp_stride = (size_t)bound;
    size_t temp_bytes = temp_stride * records;
    uint8_t *temp = (uint8_t *)malloc(temp_bytes);
    uint8_t *page = (uint8_t *)malloc(page_bytes);
    CellMeta *cells = (CellMeta *)calloc(MATRIX_SLOTS, sizeof(*cells));
    size_t total = 0;
    if (temp == NULL || page == NULL || cells == NULL) {
        free(temp); free(page); free(cells); return 0;
    }
    for (size_t i = 0; i < records; ++i) {
        uLongf compressed = bound;
        size_t slot = slot_to_4d(i);
        fill_page(page, page_bytes, i, random_data);
        if (compress2(temp + i * temp_stride, &compressed, page,
                      (uLong)page_bytes, Z_BEST_SPEED) != Z_OK) {
            free(temp); free(page); free(cells); return 0;
        }
        cells[slot].key = keys[i];
        cells[slot].checksum = (uint64_t)crc32(0L, page, (uInt)page_bytes);
        cells[slot].compressed_bytes = (uint32_t)compressed;
        cells[slot].raw_bytes = (uint32_t)page_bytes;
        cells[slot].valid = 1u;
        total += (size_t)compressed;
    }
    uint8_t *blob = (uint8_t *)malloc(total ? total : 1u);
    if (blob == NULL) { free(temp); free(page); free(cells); return 0; }
    size_t offset = 0;
    for (size_t i = 0; i < records; ++i) {
        size_t slot = slot_to_4d(i);
        cells[slot].offset = (uint32_t)offset;
        memcpy(blob + offset, temp + i * temp_stride, cells[slot].compressed_bytes);
        offset += cells[slot].compressed_bytes;
    }
    free(temp);
    free(page);
    dataset->cells = cells;
    dataset->blob = blob;
    dataset->blob_bytes = total;
    return 1;
}

static void dataset_free(Dataset *dataset) {
    free(dataset->cells);
    free(dataset->blob);
    memset(dataset, 0, sizeof(*dataset));
}

static int dataset_read(const Dataset *dataset, size_t slot, uint8_t *out,
                        size_t page_bytes) {
    if (slot >= MATRIX_SLOTS || !dataset->cells[slot].valid) return 0;
    uLongf out_bytes = (uLongf)page_bytes;
    const CellMeta *meta = &dataset->cells[slot];
    if (uncompress(out, &out_bytes, dataset->blob + meta->offset,
                   (uLong)meta->compressed_bytes) != Z_OK) return 0;
    if ((size_t)out_bytes != page_bytes) return 0;
    return (uint64_t)crc32(0L, out, (uInt)page_bytes) == meta->checksum;
}

static uint64_t dataset_checksum(const Dataset *dataset, size_t records) {
    uint64_t value = 0;
    for (size_t i = 0; i < records; ++i) {
        size_t slot = slot_to_4d(i);
        value ^= mix64(dataset->cells[slot].key ^ dataset->cells[slot].checksum);
    }
    return value;
}

static int validate_all_pages(const Dataset *dataset, size_t records,
                              size_t page_bytes) {
    uint8_t *out = (uint8_t *)malloc(page_bytes);
    if (out == NULL) return 0;
    int ok = 1;
    for (size_t i = 0; i < records; ++i) {
        if (!dataset_read(dataset, slot_to_4d(i), out, page_bytes)) { ok = 0; break; }
    }
    free(out);
    return ok;
}

static uint64_t benchmark_lookup(const int16_t *trace, const CellMeta *cells,
                                 size_t records, const uint64_t *keys,
                                 unsigned repeats, int holographic,
                                 double *average_ns) {
    volatile uint64_t sink = 0;
    double start = monotonic_seconds();
    uint64_t lookups = (uint64_t)records * repeats;
    for (unsigned r = 0; r < repeats; ++r) {
        for (size_t i = 0; i < records; ++i) {
            size_t slot = holographic
                ? holographic_find(trace, cells, records, keys[i], NULL)
                : linear_find(cells, records, keys[i]);
            if (slot < MATRIX_SLOTS) sink ^= (uint64_t)slot + cells[slot].checksum;
        }
    }
    double elapsed = monotonic_seconds() - start;
    *average_ns = lookups ? (elapsed * 1e9 / (double)lookups) : 0.0;
    return sink;
}

static double benchmark_payload_reads(const Dataset *dataset, size_t records,
                                      size_t page_bytes, unsigned repeats) {
    uint8_t *out = (uint8_t *)malloc(page_bytes);
    if (out == NULL) return -1.0;
    volatile uint64_t sink = 0;
    uint64_t reads = (uint64_t)records * repeats;
    double start = monotonic_seconds();
    for (unsigned r = 0; r < repeats; ++r) {
        for (size_t i = 0; i < records; ++i) {
            size_t slot = slot_to_4d((i * 97u + r * 31u) % records);
            if (dataset_read(dataset, slot, out, page_bytes)) sink += out[(i * 13u) % page_bytes];
        }
    }
    double elapsed = monotonic_seconds() - start;
    free(out);
    (void)sink;
    return reads ? elapsed * 1e9 / (double)reads : 0.0;
}

static void print_dataset_result(const char *name, const Dataset *dataset,
                                 size_t records, size_t page_bytes,
                                 const int16_t *trace, const uint64_t *keys,
                                 unsigned repeats) {
    RecallStats stats = {0, 0, 0};
    uint8_t *out = (uint8_t *)malloc(page_bytes);
    uint64_t integrity_ok = 0;
    uint64_t checksum = dataset_checksum(dataset, records);
    double holo_ns = 0.0, linear_ns = 0.0;
    uint64_t holo_sink, linear_sink;
    if (out == NULL) { fprintf(stderr, "out of memory\n"); exit(2); }

    for (size_t i = 0; i < records; ++i) {
        size_t found = holographic_find(trace, dataset->cells, records, keys[i], &stats);
        if (found < MATRIX_SLOTS && dataset_read(dataset, found, out, page_bytes)) integrity_ok++;
    }
    holo_sink = benchmark_lookup(trace, dataset->cells, records, keys, repeats, 1, &holo_ns);
    linear_sink = benchmark_lookup(trace, dataset->cells, records, keys, repeats, 0, &linear_ns);
    double payload_ns = benchmark_payload_reads(dataset, records, page_bytes, repeats);
    free(out);

    double raw_bytes = (double)records * (double)page_bytes;
    double ratio = dataset->blob_bytes ? raw_bytes / (double)dataset->blob_bytes : 0.0;
    printf("    {\"dataset\":\"%s\",\"raw_bytes\":%.0f,\"compressed_bytes\":%zu,"
           "\"compression_ratio\":%.6f,\"payload_checksum\":\"%016" PRIx64 "\","
           "\"trace_candidate_hits\":%" PRIu64 ",\"fallback_hits\":%" PRIu64 ","
           "\"failed_reads\":%" PRIu64 ",\"exact_payload_reads\":%" PRIu64 ","
           "\"holographic_lookup_ns\":%.3f,\"linear_lookup_ns\":%.3f,"
           "\"payload_read_ns\":%.3f,\"lookup_sink\":\"%016" PRIx64 "\"}",
           name, raw_bytes, dataset->blob_bytes, ratio, checksum,
           stats.candidate_hits, stats.fallback_hits, stats.failed_reads,
           integrity_ok, holo_ns, linear_ns, payload_ns, holo_sink ^ linear_sink);
}

static void usage(const char *program) {
    fprintf(stderr, "Usage: %s [--max-records N] [--page-bytes N] [--repeats N]\n", program);
}

int main(int argc, char **argv) {
    size_t max_records = DEFAULT_MAX_RECORDS;
    size_t page_bytes = DEFAULT_PAGE_BYTES;
    unsigned repeats = DEFAULT_REPEATS;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--max-records") == 0 && i + 1 < argc) max_records = (size_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--page-bytes") == 0 && i + 1 < argc) page_bytes = (size_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) repeats = (unsigned)strtoul(argv[++i], NULL, 10);
        else { usage(argv[0]); return 2; }
    }
    if (max_records == 0 || max_records > MATRIX_SLOTS || page_bytes == 0 ||
        page_bytes > MAX_PAGE_BYTES || repeats == 0 || repeats > MAX_REPEATS) {
        usage(argv[0]); return 2;
    }

    static const size_t profile_candidates[] = {16u, 64u, 256u, 512u};
    size_t profiles[sizeof(profile_candidates) / sizeof(profile_candidates[0]) + 1u];
    size_t profile_count = 0;
    for (size_t i = 0; i < sizeof(profile_candidates) / sizeof(profile_candidates[0]); ++i) {
        if (profile_candidates[i] <= max_records) profiles[profile_count++] = profile_candidates[i];
    }
    if (profile_count == 0 || profiles[profile_count - 1u] != max_records)
        profiles[profile_count++] = max_records;

    uint64_t *keys = (uint64_t *)malloc(max_records * sizeof(*keys));
    if (keys == NULL) return 2;
    for (size_t i = 0; i < max_records; ++i) keys[i] = make_key(i);

    printf("{\"schema_version\":1,\"matrix_side\":%u,\"logical_slots\":%u,"
           "\"trace_features\":%u,\"value_bits\":%u,\"trace_bytes\":%zu,"
           "\"page_bytes\":%zu,\"repeats\":%u,\"profiles\":[\n",
           MATRIX_SIDE, MATRIX_SLOTS, TRACE_FEATURES, VALUE_BITS, TRACE_BYTES,
           page_bytes, repeats);

    for (size_t p = 0; p < profile_count; ++p) {
        size_t records = profiles[p];
        int16_t *trace = trace_create(records, keys);
        Dataset structured = {0}, random_data = {0};
        if (trace == NULL || !dataset_build(&structured, records, page_bytes, keys, 0) ||
            !dataset_build(&random_data, records, page_bytes, keys, 1)) {
            fprintf(stderr, "failed to allocate or encode profile with %zu records\n", records);
            free(trace); dataset_free(&structured); dataset_free(&random_data); free(keys);
            return 2;
        }
        int structured_ok = validate_all_pages(&structured, records, page_bytes);
        int random_ok = validate_all_pages(&random_data, records, page_bytes);
        if (!structured_ok || !random_ok) {
            fprintf(stderr, "payload round-trip integrity failure\n");
            free(trace); dataset_free(&structured); dataset_free(&random_data); free(keys);
            return 3;
        }
        printf("  {\"records\":%zu,\"active_logical_bytes\":%zu,"
               "\"trace_bytes\":%zu,\"metadata_bytes\":%zu,\"results\":[\n",
               records, records * page_bytes, TRACE_BYTES, records * sizeof(CellMeta));
        print_dataset_result("structured", &structured, records, page_bytes, trace, keys, repeats);
        printf(",\n");
        print_dataset_result("random", &random_data, records, page_bytes, trace, keys, repeats);
        printf("\n  ]}%s\n", p + 1u == profile_count ? "" : ",");
        free(trace);
        dataset_free(&structured);
        dataset_free(&random_data);
    }
    printf("]}\n");
    free(keys);
    return 0;
}
