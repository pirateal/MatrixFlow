/* S60 adapter over the existing MatrixFlow Cache Compute Engine planner.
 * This deliberately includes the engine translation unit so its existing
 * static CacheInfo/TilePlan discovery and planning routines are reused exactly.
 * It is a research adapter; a later refactor can expose those as a shared API.
 */
#define main matrixflow_cache_compute_original_main
#include "../cache_compute/cache_compute_engine.c"
#undef main

#include <inttypes.h>

#define S60_LANES 64u
#define S60_ARRAYS 5u

typedef struct {
    uint8_t *a, *b, *ci, *sum, *co;
    size_t n, side;
    int lattice;
} S60Data;

static uint8_t *alloc_aligned(size_t n) {
    size_t rounded = (n + 63u) & ~(size_t)63u;
    return (uint8_t *)aligned_alloc(64u, rounded);
}

static int s60_alloc(S60Data *d, size_t n, int lattice) {
    memset(d, 0, sizeof(*d));
    d->n = n;
    d->side = integer_sqrt(n);
    d->lattice = lattice;
    d->a = alloc_aligned(n); d->b = alloc_aligned(n);
    d->ci = alloc_aligned(n); d->sum = alloc_aligned(n);
    d->co = alloc_aligned(n);
    return d->a && d->b && d->ci && d->sum && d->co;
}

static void s60_free(S60Data *d) {
    free(d->a); free(d->b); free(d->ci); free(d->sum); free(d->co);
    memset(d, 0, sizeof(*d));
}

static size_t s60_pos(const S60Data *d, size_t logical) {
    return d->lattice ? lattice_offset(logical, d->side) : logical;
}

static void s60_init(S60Data *d) {
    for (size_t i = 0; i < d->n; ++i) {
        size_t p = s60_pos(d, i);
        d->a[p] = (uint8_t)(input_byte(i, 31u) % 60u);
        d->b[p] = (uint8_t)(input_byte(i, 47u) % 60u);
        d->ci[p] = (uint8_t)(input_byte(i, 59u) & 1u);
    }
}

static void s60_scalar_range(S60Data *d, size_t start, size_t count) {
    for (size_t i = start; i < start + count; ++i) {
        size_t p = s60_pos(d, i);
        unsigned total = (unsigned)d->a[p] + d->b[p] + d->ci[p];
        d->sum[p] = (uint8_t)(total % 60u);
        d->co[p] = (uint8_t)(total / 60u);
    }
}

static void s60_planes_in(const uint8_t *src, uint64_t p[6]) {
    memset(p, 0, 6u * sizeof(*p));
    for (unsigned lane = 0; lane < S60_LANES; ++lane)
        for (unsigned bit = 0; bit < 6; ++bit)
            p[bit] |= (uint64_t)((src[lane] >> bit) & 1u) << lane;
}

static void s60_planes_out(const uint64_t p[6], uint8_t *dst) {
    for (unsigned lane = 0; lane < S60_LANES; ++lane) {
        uint8_t value = 0;
        for (unsigned bit = 0; bit < 6; ++bit)
            value |= (uint8_t)(((p[bit] >> lane) & 1u) << bit);
        dst[lane] = value;
    }
}

static void s60_add_const7(const uint64_t in[7], uint64_t out[7]) {
    const unsigned constant = 68u;
    uint64_t carry = 0;
    for (unsigned bit = 0; bit < 7; ++bit) {
        uint64_t b = ((constant >> bit) & 1u) ? UINT64_MAX : 0;
        uint64_t a = in[bit];
        out[bit] = a ^ b ^ carry;
        carry = (a & b) | (a & carry) | (b & carry);
    }
}

static void s60_planes_add64(const uint64_t a[6], const uint64_t b[6],
                             uint64_t ci, uint64_t out[6], uint64_t *co) {
    uint64_t raw[7], corrected[7], carry = ci;
    for (unsigned bit = 0; bit < 6; ++bit) {
        uint64_t prop = a[bit] ^ b[bit];
        raw[bit] = prop ^ carry;
        carry = (a[bit] & b[bit]) | (prop & carry);
    }
    raw[6] = carry;
    uint64_t overflow = raw[6] | (raw[5] & raw[4] & raw[3] & raw[2]);
    s60_add_const7(raw, corrected);
    for (unsigned bit = 0; bit < 6; ++bit)
        out[bit] = (raw[bit] & ~overflow) | (corrected[bit] & overflow);
    *co = overflow;
}

static void s60_bitplane_range(S60Data *d, size_t start, size_t count) {
    size_t end = start + count;
    for (size_t i = start; i + S60_LANES <= end; i += S60_LANES) {
        uint8_t aa[S60_LANES], bb[S60_LANES], ss[S60_LANES];
        uint64_t ap[6], bp[6], op[6], ci = 0, co;
        for (unsigned lane = 0; lane < S60_LANES; ++lane) {
            size_t p = s60_pos(d, i + lane);
            aa[lane] = d->a[p]; bb[lane] = d->b[p];
            ci |= (uint64_t)d->ci[p] << lane;
        }
        s60_planes_in(aa, ap); s60_planes_in(bb, bp);
        s60_planes_add64(ap, bp, ci, op, &co);
        s60_planes_out(op, ss);
        for (unsigned lane = 0; lane < S60_LANES; ++lane) {
            size_t p = s60_pos(d, i + lane);
            d->sum[p] = ss[lane];
            d->co[p] = (uint8_t)((co >> lane) & 1u);
        }
    }
    for (size_t i = start + ((count / S60_LANES) * S60_LANES); i < end; ++i) {
        size_t p = s60_pos(d, i);
        unsigned total = (unsigned)d->a[p] + d->b[p] + d->ci[p];
        d->sum[p] = (uint8_t)(total % 60u);
        d->co[p] = (uint8_t)(total / 60u);
    }
}


static void s60_bitplane_physical_range(S60Data *d, size_t start, size_t count) {
    size_t end = start + count;
    for (size_t i = start; i + S60_LANES <= end; i += S60_LANES) {
        uint8_t aa[S60_LANES], bb[S60_LANES], ss[S60_LANES];
        uint64_t ap[6], bp[6], op[6], ci = 0, co;
        for (unsigned lane = 0; lane < S60_LANES; ++lane) {
            size_t p = i + lane;
            aa[lane] = d->a[p]; bb[lane] = d->b[p];
            ci |= (uint64_t)d->ci[p] << lane;
        }
        s60_planes_in(aa, ap); s60_planes_in(bb, bp);
        s60_planes_add64(ap, bp, ci, op, &co);
        s60_planes_out(op, ss);
        for (unsigned lane = 0; lane < S60_LANES; ++lane) {
            size_t p = i + lane;
            d->sum[p] = ss[lane];
            d->co[p] = (uint8_t)((co >> lane) & 1u);
        }
    }
    for (size_t i = start + ((count / S60_LANES) * S60_LANES); i < end; ++i) {
        unsigned total = (unsigned)d->a[i] + d->b[i] + d->ci[i];
        d->sum[i] = (uint8_t)(total % 60u);
        d->co[i] = (uint8_t)(total / 60u);
    }
}

static double s60_time_lattice_cells(S60Data *d) {
    const size_t cell_bytes = LATTICE_TILE_BYTES;
    size_t grid = d->side / LATTICE_SIDE;
    double t = monotonic_seconds();
    for (size_t outer_y = 0; outer_y < grid; ++outer_y) {
        for (size_t outer_x = 0; outer_x < grid; ++outer_x) {
            size_t cell = (outer_y * grid + outer_x) * cell_bytes;
            s60_bitplane_physical_range(d, cell, cell_bytes);
        }
    }
    return monotonic_seconds() - t;
}

static uint64_t s60_hash(const uint8_t *p, const S60Data *d) {
    uint64_t h = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < d->n; ++i) {
        h ^= p[s60_pos(d, i)];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static int s60_verify(const S60Data *d) {
    for (size_t i = 0; i < d->n; ++i) {
        size_t p = s60_pos(d, i);
        unsigned total = (unsigned)d->a[p] + d->b[p] + d->ci[p];
        if (d->sum[p] != total % 60u || d->co[p] != total / 60u) return 0;
    }
    return 1;
}

static double s60_time_scalar(S60Data *d, size_t tile) {
    double t = monotonic_seconds();
    for (size_t off = 0; off < d->n; off += tile) {
        size_t count = tile < d->n - off ? tile : d->n - off;
        s60_scalar_range(d, off, count);
    }
    return monotonic_seconds() - t;
}


static double s60_time_scalar_nested(S60Data *d, const TilePlan *plan) {
    double t = monotonic_seconds();
    for (size_t l3 = 0; l3 < d->n; l3 += plan->l3_tile) {
        size_t e3 = l3 + plan->l3_tile < d->n ? l3 + plan->l3_tile : d->n;
        for (size_t l2 = l3; l2 < e3; l2 += plan->l2_tile) {
            size_t e2 = l2 + plan->l2_tile < e3 ? l2 + plan->l2_tile : e3;
            for (size_t l1 = l2; l1 < e2; l1 += plan->l1_tile) {
                size_t e1 = l1 + plan->l1_tile < e2 ? l1 + plan->l1_tile : e2;
                s60_scalar_range(d, l1, e1 - l1);
            }
        }
    }
    return monotonic_seconds() - t;
}

static double s60_time_planes_nested(S60Data *d, const TilePlan *plan) {
    double t = monotonic_seconds();
    for (size_t l3 = 0; l3 < d->n; l3 += plan->l3_tile) {
        size_t e3 = l3 + plan->l3_tile < d->n ? l3 + plan->l3_tile : d->n;
        for (size_t l2 = l3; l2 < e3; l2 += plan->l2_tile) {
            size_t e2 = l2 + plan->l2_tile < e3 ? l2 + plan->l2_tile : e3;
            for (size_t l1 = l2; l1 < e2; l1 += plan->l1_tile) {
                size_t e1 = l1 + plan->l1_tile < e2 ? l1 + plan->l1_tile : e2;
                s60_bitplane_range(d, l1, e1 - l1);
            }
        }
    }
    return monotonic_seconds() - t;
}

static double s60_time_planes(S60Data *d, size_t tile) {
    double t = monotonic_seconds();
    for (size_t off = 0; off < d->n; off += tile) {
        size_t count = tile < d->n - off ? tile : d->n - off;
        s60_bitplane_range(d, off, count);
    }
    return monotonic_seconds() - t;
}

static double s60_median(double *v, unsigned n) {
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = i + 1; j < n; ++j)
            if (v[j] < v[i]) { double x = v[i]; v[i] = v[j]; v[j] = x; }
    return v[n / 2u];
}

static int s60_run_profile(size_t n, const TilePlan *plan) {
    S60Data flat, lattice;
    double flat_samples[5], blocked_samples[5], plane_samples[5], lattice_samples[5];
    const unsigned reps = 5u;
    if (!s60_alloc(&flat, n, 0)) return 0;
    s60_init(&flat);
    (void)s60_time_scalar(&flat, n);
    if (!s60_verify(&flat)) { s60_free(&flat); return 0; }
    uint64_t expected_sum = s60_hash(flat.sum, &flat);
    uint64_t expected_co = s60_hash(flat.co, &flat);

    for (unsigned r = 0; r < reps; ++r) {
        flat_samples[r] = s60_time_scalar(&flat, n);
        blocked_samples[r] = s60_time_scalar_nested(&flat, plan);
        plane_samples[r] = s60_time_planes_nested(&flat, plan);
    }
    if (!s60_verify(&flat) || s60_hash(flat.sum, &flat) != expected_sum ||
        s60_hash(flat.co, &flat) != expected_co) { s60_free(&flat); return 0; }

    if (!s60_alloc(&lattice, n, 1)) { s60_free(&flat); return 0; }
    s60_init(&lattice);
    for (unsigned r = 0; r < reps; ++r)
        lattice_samples[r] = s60_time_lattice_cells(&lattice);
    int ok = s60_verify(&lattice) &&
             s60_hash(lattice.sum, &lattice) == expected_sum &&
             s60_hash(lattice.co, &lattice) == expected_co;
    if (!ok) { s60_free(&flat); s60_free(&lattice); return 0; }

    double a = s60_median(flat_samples, reps);
    double b = s60_median(blocked_samples, reps);
    double c = s60_median(plane_samples, reps);
    double d = s60_median(lattice_samples, reps);
    printf("{\"record\":\"mcce_s60\",\"bytes_per_array\":%zu,"
           "\"l1_tile_bytes\":%zu,\"l2_tile_bytes\":%zu,\"l3_tile_bytes\":%zu,"
           "\"flat_scalar_ns_per_digit\":%.4f,\"l1_blocked_scalar_ns_per_digit\":%.4f,"
           "\"l1_blocked_bitplane_ns_per_digit\":%.4f,"
           "\"lattice_bitplane_ns_per_digit\":%.4f,"
           "\"flat_over_blocked\":%.5f,\"flat_over_bitplane\":%.5f,"
           "\"correctness\":\"passed\",\"sum_hash\":\"%016" PRIx64 "\","
           "\"carry_hash\":\"%016" PRIx64 "\"}\n",
           n, plan->l1_tile, plan->l2_tile, plan->l3_tile,
           a * 1e9 / n, b * 1e9 / n, c * 1e9 / n, d * 1e9 / n,
           a / b, a / c, expected_sum, expected_co);
    s60_free(&flat); s60_free(&lattice);
    return 1;
}

int main(void) {
    CacheInfo cache;
    TilePlan plan;
    const size_t profiles[] = {256u << 10, 1u << 20, 4u << 20, 16u << 20, 64u << 20};
    detect_cache(&cache);
    plan = make_tile_plan(&cache, profiles[4]);
    printf("{\"record\":\"mcce_s60_header\",\"cache_detected\":%s,"
           "\"l1_bytes\":%zu,\"l2_bytes\":%zu,\"l3_bytes\":%zu,"
           "\"l1_tile\":%zu,\"l2_tile\":%zu,\"l3_tile\":%zu,"
           "\"layout\":\"reuse-exact-MCCE-CacheInfo-TilePlan\"}\n",
           cache.sysfs_ok ? "true" : "false", cache.l1, cache.l2, cache.l3,
           plan.l1_tile, plan.l2_tile, plan.l3_tile);
    for (size_t i = 0; i < sizeof(profiles) / sizeof(profiles[0]); ++i) {
        if (profiles[i] % 64u != 0u || profiles[i] > (size_t)8192u * 8192u) return 2;
        if (!s60_run_profile(profiles[i], &plan)) {
            fprintf(stderr, "MCCE/S60 correctness failure at %zu bytes\n", profiles[i]);
            return 3;
        }
    }
    puts("{\"record\":\"mcce_s60_completion\",\"status\":\"passed\"}");
    return 0;
}
