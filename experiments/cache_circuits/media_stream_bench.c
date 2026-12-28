/* MatrixFlow synthetic media stream benchmark: packed-nibble feature stage. */
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VIDEO_BYTES (1920u * 1080u)
#define VIDEO_FRAMES 120
#define AUDIO_SAMPLES 480u
#define AUDIO_BLOCKS 2000
#define AUDIO_DEADLINE_NS 10000000.0

typedef void (*kernel_fn)(const uint8_t *, const uint8_t *, const uint8_t *,
                          const uint8_t *, uint8_t *, size_t);

static double clock_s(clockid_t id) {
    struct timespec t;
    clock_gettime(id, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}
static double clock_ns(void) { return clock_s(CLOCK_MONOTONIC) * 1e9; }
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static uint64_t checksum(const uint8_t *p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}
static void scalar4(const uint8_t *a, const uint8_t *b, const uint8_t *c,
                    const uint8_t *d, uint8_t *o, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        unsigned lo = ((a[i] & 15u) + (b[i] & 15u) +
                       (c[i] & 15u) + (d[i] & 15u)) & 15u;
        unsigned hi = ((a[i] >> 4) + (b[i] >> 4) +
                       (c[i] >> 4) + (d[i] >> 4)) & 15u;
        o[i] = (uint8_t)((hi << 4) | lo);
    }
}
#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2")))
static void avx2_4(const uint8_t *a, const uint8_t *b, const uint8_t *c,
                   const uint8_t *d, uint8_t *o, size_t n) {
    size_t i = 0;
    const __m256i m = _mm256_set1_epi8(15);
    const __m256i hm = _mm256_set1_epi8((char)0xf0);
    for (; i + 32 <= n; i += 32) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i y = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i z = _mm256_loadu_si256((const __m256i *)(c + i));
        __m256i w = _mm256_loadu_si256((const __m256i *)(d + i));
        __m256i lo = _mm256_add_epi8(_mm256_add_epi8(_mm256_and_si256(x,m),_mm256_and_si256(y,m)),
                                     _mm256_add_epi8(_mm256_and_si256(z,m),_mm256_and_si256(w,m)));
        __m256i hi = _mm256_add_epi8(_mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(x,4),m),_mm256_and_si256(_mm256_srli_epi16(y,4),m)),
                                     _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(z,4),m),_mm256_and_si256(_mm256_srli_epi16(w,4),m)));
        _mm256_storeu_si256((__m256i *)(o + i),
            _mm256_or_si256(_mm256_and_si256(lo,m),_mm256_and_si256(_mm256_slli_epi16(hi,4),hm)));
    }
    scalar4(a+i,b+i,c+i,d+i,o+i,n-i);
}
__attribute__((target("avx512f,avx512bw")))
static void avx512_4(const uint8_t *a, const uint8_t *b, const uint8_t *c,
                     const uint8_t *d, uint8_t *o, size_t n) {
    size_t i = 0;
    const __m512i m = _mm512_set1_epi8(15);
    const __m512i hm = _mm512_set1_epi8((char)0xf0);
    for (; i + 64 <= n; i += 64) {
        __m512i x = _mm512_loadu_si512(a+i), y = _mm512_loadu_si512(b+i);
        __m512i z = _mm512_loadu_si512(c+i), w = _mm512_loadu_si512(d+i);
        __m512i lo = _mm512_add_epi8(_mm512_add_epi8(_mm512_and_si512(x,m),_mm512_and_si512(y,m)),
                                     _mm512_add_epi8(_mm512_and_si512(z,m),_mm512_and_si512(w,m)));
        __m512i hi = _mm512_add_epi8(_mm512_add_epi8(_mm512_and_si512(_mm512_srli_epi16(x,4),m),_mm512_and_si512(_mm512_srli_epi16(y,4),m)),
                                     _mm512_add_epi8(_mm512_and_si512(_mm512_srli_epi16(z,4),m),_mm512_and_si512(_mm512_srli_epi16(w,4),m)));
        _mm512_storeu_si512(o+i,
            _mm512_or_si512(_mm512_and_si512(lo,m),_mm512_and_si512(_mm512_slli_epi16(hi,4),hm)));
    }
    scalar4(a+i,b+i,c+i,d+i,o+i,n-i);
}
#endif
static kernel_fn choose_kernel(const char **name) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) {
        *name = "avx512"; return avx512_4;
    }
    if (__builtin_cpu_supports("avx2")) { *name = "avx2"; return avx2_4; }
#endif
    *name = "scalar"; return scalar4;
}
static void fill(uint8_t *p, size_t n, uint32_t *s) {
    for (size_t i=0;i<n;i++) { *s ^= *s<<13; *s ^= *s>>17; *s ^= *s<<5; p[i]=(uint8_t)*s; }
}
static void run_video(const char *backend, kernel_fn fn, uint8_t *a,uint8_t *b,
                      uint8_t *c,uint8_t *d,uint8_t *out,uint8_t *ref) {
    double *lat = malloc(VIDEO_FRAMES*sizeof(double));
    if (!lat) exit(2);
    double cpu0=clock_s(CLOCK_PROCESS_CPUTIME_ID), wall0=clock_s(CLOCK_MONOTONIC);
    uint64_t missed=0;
    for (int f=0;f<VIDEO_FRAMES;f++) {
        double t=clock_ns();
        fn(a,b,c,d,out,VIDEO_BYTES);
        lat[f]=clock_ns()-t;
        if (lat[f] > 33333333.0) missed++;
    }
    uint64_t sum=checksum(out,VIDEO_BYTES);
    double wall=clock_s(CLOCK_MONOTONIC)-wall0, cpu=clock_s(CLOCK_PROCESS_CPUTIME_ID)-cpu0;
    qsort(lat,VIDEO_FRAMES,sizeof(double),cmp_double);
    printf("{\"stream\":\"1080p_packed_video_feature\",\"backend\":\"%s\",\"frames\":%d,\"nominal_bytes_per_frame\":%u,\"nominal_GB_s\":%.3f,\"fps\":%.2f,\"frame_p50_ms\":%.3f,\"frame_p95_ms\":%.3f,\"frame_p99_ms\":%.3f,\"frame_max_ms\":%.3f,\"missed_30fps_deadlines\":%llu,\"cpu_wall_ratio\":%.4f,\"checksum\":\"%016llx\"}\n",
        backend,VIDEO_FRAMES,VIDEO_BYTES*5u,(double)VIDEO_FRAMES*VIDEO_BYTES*5.0/wall/1e9,VIDEO_FRAMES/wall,lat[VIDEO_FRAMES/2]/1e6,lat[(VIDEO_FRAMES*95)/100]/1e6,
        lat[(VIDEO_FRAMES*99)/100]/1e6,lat[VIDEO_FRAMES-1]/1e6,(unsigned long long)missed,cpu/wall,(unsigned long long)sum);
    (void)ref; free(lat);
}
static void run_audio(const char *backend, kernel_fn fn, uint8_t *a,uint8_t *b,
                      uint8_t *c,uint8_t *d,uint8_t *out,uint8_t *ref) {
    double *lat=malloc(AUDIO_BLOCKS*sizeof(double)); if(!lat)exit(2);
    double cpu0=clock_s(CLOCK_PROCESS_CPUTIME_ID),wall0=clock_s(CLOCK_MONOTONIC);
    uint64_t late=0;
    for(int k=0;k<AUDIO_BLOCKS;k++) {
        double t=clock_ns();
        fn(a,b,c,d,out,AUDIO_SAMPLES);
        lat[k]=clock_ns()-t;
        if(lat[k]>AUDIO_DEADLINE_NS)late++;
    }
    uint64_t sum=checksum(out,AUDIO_SAMPLES);
    double wall=clock_s(CLOCK_MONOTONIC)-wall0,cpu=clock_s(CLOCK_PROCESS_CPUTIME_ID)-cpu0;
    qsort(lat,AUDIO_BLOCKS,sizeof(double),cmp_double);
    printf("{\"stream\":\"48kHz_10ms_packed_audio_feature\",\"backend\":\"%s\",\"blocks\":%d,\"nominal_bytes_per_block\":%u,\"nominal_GB_s\":%.6f,\"blocks_per_second\":%.1f,\"block_p50_us\":%.3f,\"block_p95_us\":%.3f,\"block_p99_us\":%.3f,\"block_max_us\":%.3f,\"missed_10ms_deadlines\":%llu,\"cpu_wall_ratio\":%.4f,\"checksum\":\"%016llx\"}\n",
        backend,AUDIO_BLOCKS,AUDIO_SAMPLES*5u,(double)AUDIO_BLOCKS*AUDIO_SAMPLES*5.0/wall/1e9,AUDIO_BLOCKS/wall,lat[AUDIO_BLOCKS/2]/1e3,lat[(AUDIO_BLOCKS*95)/100]/1e3,
        lat[(AUDIO_BLOCKS*99)/100]/1e3,lat[AUDIO_BLOCKS-1]/1e3,(unsigned long long)late,cpu/wall,(unsigned long long)sum);
    (void)ref; free(lat);
}
int main(void) {
    uint8_t *a=aligned_alloc(64,VIDEO_BYTES),*b=aligned_alloc(64,VIDEO_BYTES),
      *c=aligned_alloc(64,VIDEO_BYTES),*d=aligned_alloc(64,VIDEO_BYTES),
      *out=aligned_alloc(64,VIDEO_BYTES),*ref=aligned_alloc(64,VIDEO_BYTES);
    if(!a||!b||!c||!d||!out||!ref)return 2;
    uint32_t seed=0x6d2b79f5u;
    fill(a,VIDEO_BYTES,&seed);fill(b,VIDEO_BYTES,&seed);fill(c,VIDEO_BYTES,&seed);fill(d,VIDEO_BYTES,&seed);
    scalar4(a,b,c,d,ref,VIDEO_BYTES);
    const char *name; kernel_fn fn=choose_kernel(&name);
    fn(a,b,c,d,out,VIDEO_BYTES);
    if(memcmp(out,ref,VIDEO_BYTES)){fprintf(stderr,"video buffer correctness mismatch\n");return 3;}
    scalar4(a,b,c,d,ref,AUDIO_SAMPLES);
    fn(a,b,c,d,out,AUDIO_SAMPLES);
    if(memcmp(out,ref,AUDIO_SAMPLES)){fprintf(stderr,"audio block correctness mismatch\\n");return 4;}
    printf("{\"schema\":\"matrixflow-media-stream-v1\",\"note\":\"Synthetic packed-nibble feature stage; not a video codec, audio decoder, or end-to-end media player\",\"video_frame_bytes_per_plane\":%u,\"video_total_working_set_bytes\":%u,\"audio_samples_per_block\":%u,\"audio_block_duration_ms\":10,\"selected_backend\":\"%s\",\"correctness\":\"PASS\"}\n",VIDEO_BYTES,VIDEO_BYTES*6,AUDIO_SAMPLES,name);
    run_video("scalar",scalar4,a,b,c,d,out,ref);
    run_video(name,fn,a,b,c,d,out,ref);
    run_audio("scalar",scalar4,a,b,c,d,out,ref);
    run_audio(name,fn,a,b,c,d,out,ref);
    free(a);free(b);free(c);free(d);free(out);free(ref);return 0;
}
