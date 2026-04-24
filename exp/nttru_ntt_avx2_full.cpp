// Phase 2 complete: AVX2 NTTRU NTT (all 7 layers, no scalar fallback)
// + rdtsc benchmark vs scalar Montgomery NTT
//
// Build: g++ -O2 -Wall -mavx2 nttru_ntt_avx2_full.cpp -o nttru_ntt_avx2_full
//        ./nttru_ntt_avx2_full

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <x86intrin.h>

typedef int16_t s16;
typedef int32_t s32;

static const int Q   = 3329;
static const int N   = 256;
static const int QINV = -3327;
static const int MONT = 2285;

// ------------------------- zeta tables -------------------------
static int bitrev7(int x) { int r=0; for (int i=0;i<7;i++){r=(r<<1)|(x&1);x>>=1;} return r; }
static int powmod(int b, int e, int m) {
    long long r=1, x=b%m; while (e>0){ if(e&1) r=r*x%m; x=x*x%m; e>>=1;} return (int)r;
}
static s16 sred(int x) { x%=Q; if(x>Q/2)x-=Q; if(x<=-Q/2)x+=Q; return (s16)x; }

static s16 zetas_mont[128];
static s16 zetas_plain[128];
static s16 zetas_twisted[128];

static void gen_zetas(void) {
    for (int i = 0; i < 128; i++) {
        int z = powmod(17, bitrev7(i), Q);
        zetas_plain[i] = sred(z);
        zetas_mont[i]  = sred(z * MONT);
        int num = (int)zetas_plain[i] * (1 << 15);
        int t = num >= 0 ? (num + Q/2)/Q : -((-num + Q/2)/Q);
        zetas_twisted[i] = (s16)t;
    }
}

// ------------------------- scalar Montgomery NTT (reference) -------------------------
static s16 mont_reduce(s32 a) {
    int16_t u = (int16_t)((int16_t)a * QINV);
    return (int16_t)((a - (s32)u * Q) >> 16);
}
static s16 fqmul_mont(s16 a, s16 b) { return mont_reduce((s32)a * b); }

static void ntt_scalar_mont(s16 r[N]) {
    unsigned k = 1;
    for (unsigned len = 128; len >= 2; len >>= 1)
        for (unsigned start = 0; start < N; start += 2*len) {
            s16 z = zetas_mont[k++];
            for (unsigned j = start; j < start + len; j++) {
                s16 t = fqmul_mont(r[j+len], z);
                r[j+len] = (s16)(r[j] - t);
                r[j]     = (s16)(r[j] + t);
            }
        }
}

// ------------------------- AVX2 NTTRU NTT -------------------------
static const __m256i V_Q = _mm256_set1_epi16((int16_t)Q);

static inline __m256i nttru_mul(__m256i b, __m256i vzc, __m256i vzt) {
    __m256i t  = _mm256_mulhrs_epi16(b, vzt);
    __m256i lo = _mm256_mullo_epi16(b, vzc);
    __m256i tq = _mm256_mullo_epi16(t, V_Q);
    return _mm256_sub_epi16(lo, tq);
}

static inline void ct_butterfly_vec(__m256i &va, __m256i &vb,
                                    __m256i vzc, __m256i vzt) {
    __m256i t = nttru_mul(vb, vzc, vzt);
    vb = _mm256_sub_epi16(va, t);
    va = _mm256_add_epi16(va, t);
}

// In-vector butterfly for layer 5 (len=8): pair low/high 128-bit halves.
// Each vector uses one zeta (16 vectors × 1 zeta = 16 zetas).
static inline __m256i butterfly_l5(__m256i v, s16 zc, s16 zt) {
    __m256i vzc = _mm256_set1_epi16(zc);
    __m256i vzt = _mm256_set1_epi16(zt);
    // Broadcast low 128 to both halves: a = [lo, lo]
    __m256i a = _mm256_permute2x128_si256(v, v, 0x00);
    // Broadcast high 128 to both halves: b = [hi, hi]
    __m256i b = _mm256_permute2x128_si256(v, v, 0x11);
    __m256i t = nttru_mul(b, vzc, vzt);
    __m256i sum = _mm256_add_epi16(a, t);   // a + t
    __m256i dif = _mm256_sub_epi16(a, t);   // a - t
    // Low half = sum, High half = dif
    return _mm256_blend_epi32(sum, dif, 0xF0);
}

// In-vector butterfly for layer 6 (len=4): each 128-bit half has its own zeta.
// 16 vectors × 2 zetas = 32 zetas.
static inline __m256i butterfly_l6(__m256i v, s16 zc1, s16 zt1,
                                              s16 zc2, s16 zt2) {
    // zetas: low 128 uses (zc1,zt1), high 128 uses (zc2,zt2)
    __m256i vzc = _mm256_setr_epi16(zc1,zc1,zc1,zc1, zc1,zc1,zc1,zc1,
                                    zc2,zc2,zc2,zc2, zc2,zc2,zc2,zc2);
    __m256i vzt = _mm256_setr_epi16(zt1,zt1,zt1,zt1, zt1,zt1,zt1,zt1,
                                    zt2,zt2,zt2,zt2, zt2,zt2,zt2,zt2);
    // Within each 128-bit half: a = low 64bits (4 lanes), b = high 64bits.
    // Shuffle to broadcast: a = [v0..v3,v0..v3, v8..v11,v8..v11]
    //                      b = [v4..v7,v4..v7, v12..v15,v12..v15]
    // Use _mm256_unpacklo_epi64 / _mm256_unpackhi_epi64 with self.
    __m256i a = _mm256_unpacklo_epi64(v, v);  // [v0..3, v0..3, v8..11, v8..11]
    __m256i b = _mm256_unpackhi_epi64(v, v);  // [v4..7, v4..7, v12..15,v12..15]
    __m256i t = nttru_mul(b, vzc, vzt);
    __m256i sum = _mm256_add_epi16(a, t);
    __m256i dif = _mm256_sub_epi16(a, t);
    // Reconstruct: take low 64 of sum and low 64 of dif as new low/high 64 of each 128-bit half
    return _mm256_unpacklo_epi64(sum, dif);   // [sum_lo64, dif_lo64, sum_hi64, dif_hi64]
}

// In-vector butterfly for layer 7 (len=2): each 64-bit quarter has its own zeta.
// 16 vectors × 4 zetas = 64 zetas.
static inline __m256i butterfly_l7(__m256i v,
                                   s16 zc0, s16 zt0, s16 zc1, s16 zt1,
                                   s16 zc2, s16 zt2, s16 zc3, s16 zt3) {
    __m256i vzc = _mm256_setr_epi16(zc0,zc0,zc0,zc0, zc1,zc1,zc1,zc1,
                                    zc2,zc2,zc2,zc2, zc3,zc3,zc3,zc3);
    __m256i vzt = _mm256_setr_epi16(zt0,zt0,zt0,zt0, zt1,zt1,zt1,zt1,
                                    zt2,zt2,zt2,zt2, zt3,zt3,zt3,zt3);
    // Each 64-bit chunk holds one len=2 group [c0,c1,c2,c3]:
    //   new c0,c1 = old c0,c1 + nttru(old c2,c3, zeta)
    //   new c2,c3 = old c0,c1 - nttru(old c2,c3, zeta)
    // Broadcast the two 32-bit halves of each 64-bit chunk across the whole chunk.
    // shuffle_epi32 imm = (3,3,1,1): per 128-bit, output epi32 = (e1,e1,e3,e3)
    //                  = (c2,c3, c2,c3, c6,c7, c6,c7)
    // imm = (2,2,0,0): output = (e0,e0,e2,e2) = (c0,c1, c0,c1, c4,c5, c4,c5)
    __m256i a = _mm256_shuffle_epi32(v, _MM_SHUFFLE(2,2,0,0));
    __m256i b = _mm256_shuffle_epi32(v, _MM_SHUFFLE(3,3,1,1));
    __m256i t = nttru_mul(b, vzc, vzt);
    __m256i sum = _mm256_add_epi16(a, t);
    __m256i dif = _mm256_sub_epi16(a, t);
    // Per 64-bit chunk: low 32 from sum, high 32 from dif.
    // mask 0xAA = 0b10101010: epi32 lanes 1,3,5,7 from dif, others from sum.
    return _mm256_blend_epi32(sum, dif, 0xAA);
}

static void ntt_avx2_nttru(s16 r[N]) {
    __m256i v[16];
    for (int i = 0; i < 16; i++)
        v[i] = _mm256_loadu_si256((const __m256i*)(r + 16*i));

    unsigned k = 1;

    // ---- Layer 1: len=128, stride=8, 1 zeta ----
    {
        __m256i vzc = _mm256_set1_epi16(zetas_plain[k]);
        __m256i vzt = _mm256_set1_epi16(zetas_twisted[k]);
        k++;
        for (int i = 0; i < 8; i++) ct_butterfly_vec(v[i], v[i+8], vzc, vzt);
    }
    // ---- Layer 2: len=64, stride=4, 2 zetas ----
    for (int g = 0; g < 2; g++) {
        __m256i vzc = _mm256_set1_epi16(zetas_plain[k]);
        __m256i vzt = _mm256_set1_epi16(zetas_twisted[k]);
        k++;
        int b = g*8;
        for (int i = 0; i < 4; i++) ct_butterfly_vec(v[b+i], v[b+i+4], vzc, vzt);
    }
    // ---- Layer 3: len=32, stride=2, 4 zetas ----
    for (int g = 0; g < 4; g++) {
        __m256i vzc = _mm256_set1_epi16(zetas_plain[k]);
        __m256i vzt = _mm256_set1_epi16(zetas_twisted[k]);
        k++;
        int b = g*4;
        for (int i = 0; i < 2; i++) ct_butterfly_vec(v[b+i], v[b+i+2], vzc, vzt);
    }
    // ---- Layer 4: len=16, stride=1, 8 zetas ----
    for (int g = 0; g < 8; g++) {
        __m256i vzc = _mm256_set1_epi16(zetas_plain[k]);
        __m256i vzt = _mm256_set1_epi16(zetas_twisted[k]);
        k++;
        ct_butterfly_vec(v[2*g], v[2*g+1], vzc, vzt);
    }
    // ---- Layer 5: len=8, in-vector half, 16 zetas ----
    for (int i = 0; i < 16; i++) {
        v[i] = butterfly_l5(v[i], zetas_plain[k], zetas_twisted[k]);
        k++;
    }
    // ---- Layer 6: len=4, in-vector quarter, 32 zetas ----
    for (int i = 0; i < 16; i++) {
        s16 zc1 = zetas_plain[k],   zt1 = zetas_twisted[k];   k++;
        s16 zc2 = zetas_plain[k],   zt2 = zetas_twisted[k];   k++;
        v[i] = butterfly_l6(v[i], zc1, zt1, zc2, zt2);
    }
    // ---- Layer 7: len=2, in-vector eighth, 64 zetas ----
    for (int i = 0; i < 16; i++) {
        s16 zc0 = zetas_plain[k],   zt0 = zetas_twisted[k];   k++;
        s16 zc1 = zetas_plain[k],   zt1 = zetas_twisted[k];   k++;
        s16 zc2 = zetas_plain[k],   zt2 = zetas_twisted[k];   k++;
        s16 zc3 = zetas_plain[k],   zt3 = zetas_twisted[k];   k++;
        v[i] = butterfly_l7(v[i], zc0,zt0, zc1,zt1, zc2,zt2, zc3,zt3);
    }

    for (int i = 0; i < 16; i++)
        _mm256_storeu_si256((__m256i*)(r + 16*i), v[i]);
}

// ------------------------- helpers -------------------------
static s16 modq(int x) { int r = x%Q; if (r<0) r+=Q; return (s16)r; }
static int max_abs(const s16 *a, int n) {
    int m=0; for (int i=0;i<n;i++){int v=a[i]<0?-a[i]:a[i]; if(v>m) m=v;} return m;
}
static int rseed = 1;
static int rnext(void) { rseed = rseed*1103515245+12345; return (rseed>>16)&0x7fff; }

// ------------------------- correctness test -------------------------
static int test_correctness(void) {
    int total_err = 0, max_a = 0, max_b = 0;
    for (int t = 0; t < 1000; t++) {
        s16 a[N], b[N];
        for (int i = 0; i < N; i++) {
            int v = (rnext() % (2*Q+1)) - Q;
            a[i] = b[i] = (s16)v;
        }
        ntt_scalar_mont(a);
        ntt_avx2_nttru(b);
        int err = 0;
        for (int i = 0; i < N; i++)
            if (modq(a[i]) != modq(b[i])) err++;
        if (err && total_err < 3)
            printf("trial %d errors=%d  sample a[0]=%d b[0]=%d (mod q: %d vs %d)\n",
                   t, err, a[0], b[0], modq(a[0]), modq(b[0]));
        total_err += err;
        int ma = max_abs(a, N), mb = max_abs(b, N);
        if (ma > max_a) max_a = ma;
        if (mb > max_b) max_b = mb;
    }
    printf("[correctness] 1000 trials, total_err=%d\n", total_err);
    printf("              max |scalar mont|    = %d\n", max_a);
    printf("              max |AVX2 nttru|  = %d  (int16 cap 32767)\n", max_b);
    return total_err;
}

// ------------------------- benchmark -------------------------
static uint64_t rdtsc(void) {
    unsigned hi, lo;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void bench(const char *name, void (*fn)(s16*), int iters) {
    s16 buf[N];
    uint64_t *samples = new uint64_t[iters];

    // Warmup
    for (int i = 0; i < N; i++) buf[i] = (s16)((rnext()%(2*Q+1))-Q);
    for (int i = 0; i < 100; i++) {
        s16 tmp[N]; memcpy(tmp, buf, sizeof(tmp));
        fn(tmp);
        __asm__ __volatile__("" :: "r"(tmp[0]) : "memory");
    }

    for (int i = 0; i < iters; i++) {
        s16 tmp[N]; memcpy(tmp, buf, sizeof(tmp));
        uint64_t a = rdtsc();
        fn(tmp);
        uint64_t b = rdtsc();
        samples[i] = b - a;
        __asm__ __volatile__("" :: "r"(tmp[0]) : "memory");
    }
    qsort(samples, iters, sizeof(uint64_t), cmp_u64);
    uint64_t med  = samples[iters/2];
    uint64_t p10  = samples[iters/10];
    uint64_t p90  = samples[iters*9/10];
    uint64_t mn   = samples[0];
    printf("[bench] %-28s  min=%6llu  p10=%6llu  median=%6llu  p90=%6llu  cycles\n",
           name,
           (unsigned long long)mn,
           (unsigned long long)p10,
           (unsigned long long)med,
           (unsigned long long)p90);
    delete[] samples;
}

int main(void) {
    gen_zetas();
    int err = test_correctness();
    if (err) { printf("CORRECTNESS FAILED\n"); return 1; }

    printf("\n[benchmark] N=256 coefficients, iters=10000\n");
    bench("ntt_scalar_mont",  ntt_scalar_mont,  10000);
    bench("ntt_avx2_nttru", ntt_avx2_nttru, 10000);
    return 0;
}
