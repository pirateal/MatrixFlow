#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SIDE 32u
#define CELLS (SIDE * SIDE)
#define MAX_EVENTS (2u * CELLS + 2u * SIDE)

typedef struct {
    uint16_t cell;
    uint8_t port;   /* 0 = left input, 1 = top input */
    uint8_t value;  /* FP4: 0..15 */
} event_t;

typedef struct {
    uint8_t left, top, output;
    uint8_t have_left, have_top, fired;
} tile_t;

typedef struct {
    event_t items[MAX_EVENTS];
    size_t head, tail, count, high_water;
} event_queue_t;

static uint8_t fp4_cell(uint8_t a, uint8_t b, uint8_t bias) {
    /* A small nonlinear FP4 operation; arithmetic is modulo 16. */
    return (uint8_t)((a + b + ((a ^ b) >> 1) + bias) & 15u);
}

static void push(event_queue_t *q, uint16_t cell, uint8_t port, uint8_t value) {
    if (q->count == MAX_EVENTS) {
        fprintf(stderr, "event queue overflow\n");
        exit(2);
    }
    q->items[q->tail] = (event_t){cell, port, (uint8_t)(value & 15u)};
    q->tail = (q->tail + 1u) % MAX_EVENTS;
    q->count++;
    if (q->count > q->high_water) q->high_water = q->count;
}

static event_t pop(event_queue_t *q) {
    event_t e = q->items[q->head];
    q->head = (q->head + 1u) % MAX_EVENTS;
    q->count--;
    return e;
}

static uint64_t hash_outputs(const uint8_t *out) {
    uint64_t h = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < CELLS; ++i) {
        h ^= out[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static void reference(const uint8_t *left_seed, const uint8_t *top_seed,
                      const uint8_t *bias, uint8_t *out) {
    for (unsigned r = 0; r < SIDE; ++r) {
        for (unsigned c = 0; c < SIDE; ++c) {
            uint8_t a = c ? out[r * SIDE + c - 1u] : left_seed[r];
            uint8_t b = r ? out[(r - 1u) * SIDE + c] : top_seed[c];
            out[r * SIDE + c] = fp4_cell(a, b, bias[r * SIDE + c]);
        }
    }
}

static uint64_t run_event_fabric(const uint8_t *left_seed, const uint8_t *top_seed,
                                 const uint8_t *bias, uint8_t *out,
                                 size_t *events, size_t *high_water) {
    tile_t tiles[CELLS];
    event_queue_t q;
    memset(tiles, 0, sizeof tiles);
    memset(&q, 0, sizeof q);
    memset(out, 0, CELLS);

    /* Boundary values enter as independent events, not as clocked scan cycles. */
    for (unsigned r = 0; r < SIDE; ++r) push(&q, (uint16_t)(r * SIDE), 0, left_seed[r]);
    for (unsigned c = 0; c < SIDE; ++c) push(&q, (uint16_t)c, 1, top_seed[c]);

    size_t processed = 0, fired = 0;
    while (q.count) {
        event_t e = pop(&q);
        tile_t *t = &tiles[e.cell];
        if (e.port == 0) {
            if (t->have_left) { fprintf(stderr, "duplicate left event\n"); exit(3); }
            t->left = e.value; t->have_left = 1;
        } else {
            if (t->have_top) { fprintf(stderr, "duplicate top event\n"); exit(3); }
            t->top = e.value; t->have_top = 1;
        }
        processed++;

        if (t->have_left && t->have_top && !t->fired) {
            unsigned r = e.cell / SIDE, c = e.cell % SIDE;
            t->output = fp4_cell(t->left, t->top, bias[e.cell]);
            t->fired = 1;
            out[e.cell] = t->output;
            fired++;
            if (c + 1u < SIDE) push(&q, (uint16_t)(e.cell + 1u), 0, t->output);
            if (r + 1u < SIDE) push(&q, (uint16_t)(e.cell + SIDE), 1, t->output);
        }
    }
    if (fired != CELLS) {
        fprintf(stderr, "fabric stalled: fired %zu/%u tiles\n", fired, CELLS);
        exit(4);
    }
    *events = processed;
    *high_water = q.high_water;
    return hash_outputs(out);
}

int main(int argc, char **argv) {
    unsigned trials = 128;
    if (argc == 2) {
        char *end = NULL;
        unsigned long v = strtoul(argv[1], &end, 10);
        if (!end || *end || v == 0 || v > 100000u) {
            fprintf(stderr, "usage: %s [trials:1..100000]\n", argv[0]);
            return 2;
        }
        trials = (unsigned)v;
    }

    uint8_t left[ SIDE ], top[ SIDE ], bias[ CELLS ];
    uint8_t event_out[ CELLS ], ref_out[ CELLS ];
    uint64_t aggregate = UINT64_C(0);
    size_t total_events = 0, max_queue = 0;

    for (unsigned trial = 0; trial < trials; ++trial) {
        uint32_t x = UINT32_C(0x9e3779b9) ^ (trial * UINT32_C(0x85ebca6b));
        for (unsigned i = 0; i < SIDE; ++i) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5; left[i] = (uint8_t)(x & 15u);
            x ^= x << 13; x ^= x >> 17; x ^= x << 5; top[i] = (uint8_t)(x & 15u);
        }
        for (unsigned i = 0; i < CELLS; ++i) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5; bias[i] = (uint8_t)(x & 15u);
        }

        size_t events = 0, high = 0;
        uint64_t h = run_event_fabric(left, top, bias, event_out, &events, &high);
        reference(left, top, bias, ref_out);
        if (memcmp(event_out, ref_out, CELLS) != 0 || h != hash_outputs(ref_out)) {
            fprintf(stderr, "trial %u: event/reference mismatch\n", trial);
            return 5;
        }
        total_events += events;
        if (high > max_queue) max_queue = high;
        aggregate ^= h + (uint64_t)trial * UINT64_C(0x9e3779b97f4a7c15);
    }

    printf("{\"schema\":\"matrixflow-event-fp4-fabric-v1\","
           "\"grid\":\"32x32\",\"tiles\":%u,\"trials\":%u,"
           "\"events_per_trial\":%zu,\"total_events\":%zu,"
           "\"queue_high_water_max\":%zu,\"tile_state_bytes_estimate\":%zu,"
           "\"correctness\":\"PASS\",\"global_clock_model\":\"none\","
           "\"execution_note\":\"CPU-hosted event simulation; not clockless silicon\","
           "\"aggregate_checksum\":\"%016" PRIx64 "\"}\n",
           CELLS, trials, (size_t)(2u * CELLS), total_events, max_queue,
           sizeof(tile_t) * (size_t)CELLS, aggregate);
    return 0;
}
