// Phase 2: AVX2 intrinsics prototype of NTTRU NTT
// Verifies: AVX2 NTTRU NTT == scalar Montgomery NTT (mod q)
//
// Build: g++ -O2 -Wall -mavx2 nttru_ntt_avx2.cpp -o nttru_ntt_avx2
//        ./nttru_ntt_avx2

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

typedef int16_t s16;
typedef int32_t s32;

static const int Q   = 3329;
static const int N   = 256;
static const int QINV = -3327;
static const int MONT = 2285;

// ====================================================================
// Scalar reference (Montgomery) -- ground truth
// ====================================================================
static s16 mont_reduce(s32 a) {
    int16_t u = (int16_t)((int16_t)a * QINV);
    int16_t t = (int16_t)((a - (s32)u * Q) >> 16);
    return t;
}
static s16 fqmul_mont(s16 a, s16 b) { return mont_reduce((s32)a * b); }

static int bitrev7(int x) {
    int r = 0;
    for (int i = 0; i < 7; i++) { r = (r << 1) | (x & 1); x >>= 1; }
    return r;
}
static int powmod(int base, int exp, int m) {
    long long r = 1, b = base % m;
    while (exp > 0) { if (exp & 1) r = r*b%m; b = b*b%m; exp >>= 1; }
    return (int)r;
}
static s16 sred(int x) {
    x %= Q;
    if (x > Q/2)   x -= Q;
    if (x <= -Q/2) x += Q;
    return (s16)x;
}

static s16 zetas_mont[128];
static s16 zetas_plain[128];
static s16 zetas_twisted[128];

static void gen_zetas(void) {
    const int root = 17;
    for (int i = 0; i < 128; i++) {
        int z = powmod(root, bitrev7(i), Q);
        zetas_plain[i] = sred(z);
        zetas_mont[i]  = sred(z * MONT);
        int zs = zetas_plain[i];
        int num = zs * (1 << 15);
        int t;
        if (num >= 0) t = (num + Q/2) / Q;
        else          t = -((-num + Q/2) / Q);
        zetas_twisted[i] = (s16)t;
    }
}

static void ntt_scalar_mont(s16 r[N]) {
    unsigned k = 1;
    for (unsigned len = 128; len >= 2; len >>= 1) {
        for (unsigned start = 0; start < N; start += 2*len) {
            s16 z = zetas_mont[k++];
            for (unsigned j = start; j < start + len; j++) {
                s16 t = fqmul_mont(r[j+len], z);
                r[j+len] = (s16)(r[j] - t);
                r[j]     = (s16)(r[j] + t);
            }
        }
    }
}

// ====================================================================
// AVX2 NTTRU NTT
// ====================================================================
//
// Core butterfly (Cooley-Tukey, NTTRU fqmul):
//   a' = a + r,   b' = a - r
//   r  = vpmullw(b, zc) - vpmullw(vpmulhrsw(b, zt), q)
//
// Layout: 256 int16_t = 16 vectors of 16 lanes each.
// Vector register file holds vector indices 0..15 covering all coefficients.
//
// Layers 1..4 ("len >= 16"): butterflies pair vectors (v_i, v_{i+stride}).
//   layer 1: stride = 8  (len=128, 8 vector pairs)
//   layer 2: stride = 4  (len=64,  4 vector pairs per group of 8)
//   layer 3: stride = 2
//   layer 4: stride = 1  (len=16)
//
// Layers 5..7 ("len < 16"): butterflies operate within a single vector.
//   layer 5: len=8  -> permute 128-bit halves
//   layer 6: len=4  -> permute 64-bit dwords
//   layer 7: len=2  -> permute 32-bit words
//
// To keep the prototype simple/correct, layers 5-7 use scalar fallback per
// vector (still using NTTRU fqmul). This is fine for correctness check.

static const __m256i V_Q = _mm256_set1_epi16((int16_t)Q);

static inline __m256i nttru_mul(__m256i b, s16 zc, s16 zt) {
    __m256i vzc = _mm256_set1_epi16(zc);
    __m256i vzt = _mm256_set1_epi16(zt);
    __m256i t   = _mm256_mulhrs_epi16(b, vzt);   // sqrdmulh equiv
    __m256i lo  = _mm256_mullo_epi16(b, vzc);
    __m256i tq  = _mm256_mullo_epi16(t, V_Q);
    return _mm256_sub_epi16(lo, tq);
}

// CT butterfly between two whole vectors with one scalar zeta
static inline void ct_butterfly_vec(__m256i &va, __m256i &vb, s16 zc, s16 zt) {
    __m256i t = nttru_mul(vb, zc, zt);
    vb = _mm256_sub_epi16(va, t);
    va = _mm256_add_epi16(va, t);
}

// NTTRU fqmul (scalar) -- used for layers 5..7 fallback
static s16 fqmul_nttru_s(s16 b, s16 zc, s16 zt) {
    s32 prod = (s32)b * zt;
    s16 t  = (s16)((prod + (1 << 14)) >> 15);
    s16 lo = (s16)((s32)b * zc);
    return (s16)(lo - (s32)t * Q);
}

static void ntt_avx2_nttru(s16 r[N]) {
    __m256i v[16];
    for (int i = 0; i < 16; i++)
        v[i] = _mm256_loadu_si256((const __m256i*)(r + 16*i));

    unsigned k = 1;

    // ----- Layers 1..4: cross-vector butterflies -----
    // layer 1: len=128 -> stride 8 vectors, 8 pairs, ALL share zetas[1]
    {
        s16 zc = zetas_plain[k], zt = zetas_twisted[k]; k++;
        for (int i = 0; i < 8; i++) ct_butterfly_vec(v[i], v[i+8], zc, zt);
    }
    // layer 2: len=64 -> stride 4 vectors, groups of 8, 2 zetas
    for (int g = 0; g < 2; g++) {
        s16 zc = zetas_plain[k], zt = zetas_twisted[k]; k++;
        int base = g * 8;
        for (int i = 0; i < 4; i++)
            ct_butterfly_vec(v[base+i], v[base+i+4], zc, zt);
    }
    // layer 3: len=32 -> stride 2 vectors, groups of 4, 4 zetas
    for (int g = 0; g < 4; g++) {
        s16 zc = zetas_plain[k], zt = zetas_twisted[k]; k++;
        int base = g * 4;
        for (int i = 0; i < 2; i++)
            ct_butterfly_vec(v[base+i], v[base+i+2], zc, zt);
    }
    // layer 4: len=16 -> stride 1 vector, 8 zetas
    for (int g = 0; g < 8; g++) {
        s16 zc = zetas_plain[k], zt = zetas_twisted[k]; k++;
        ct_butterfly_vec(v[2*g], v[2*g+1], zc, zt);
    }

    // ----- Layers 5..7: in-vector butterflies (scalar fallback) -----
    // Store back, do scalar passes, reload not needed (we just keep scalar).
    s16 buf[N];
    for (int i = 0; i < 16; i++)
        _mm256_storeu_si256((__m256i*)(buf + 16*i), v[i]);

    // layer 5: len=8
    for (unsigned start = 0; start < N; start += 16) {
        s16 zc = zetas_plain[k], zt = zetas_twisted[k]; k++;
        for (unsigned j = start; j < start + 8; j++) {
            s16 t = fqmul_nttru_s(buf[j+8], zc, zt);
            buf[j+8] = (s16)(buf[j] - t);
            buf[j]   = (s16)(buf[j] + t);
        }
    }
    // layer 6: len=4
    for (unsigned start = 0; start < N; start += 8) {
        s16 zc = zetas_plain[k], zt = zetas_twisted[k]; k++;
        for (unsigned j = start; j < start + 4; j++) {
            s16 t = fqmul_nttru_s(buf[j+4], zc, zt);
            buf[j+4] = (s16)(buf[j] - t);
            buf[j]   = (s16)(buf[j] + t);
        }
    }
    // layer 7: len=2
    for (unsigned start = 0; start < N; start += 4) {
        s16 zc = zetas_plain[k], zt = zetas_twisted[k]; k++;
        for (unsigned j = start; j < start + 2; j++) {
            s16 t = fqmul_nttru_s(buf[j+2], zc, zt);
            buf[j+2] = (s16)(buf[j] - t);
            buf[j]   = (s16)(buf[j] + t);
        }
    }

    memcpy(r, buf, sizeof(buf));
}

// ====================================================================
// Tests
// ====================================================================
static s16 modq(int x) { int r = x % Q; if (r < 0) r += Q; return (s16)r; }

static int max_abs(const s16 *a, int n) {
    int m = 0;
    for (int i = 0; i < n; i++) { int v = a[i]<0?-a[i]:a[i]; if (v>m) m=v; }
    return m;
}

static int rseed = 1;
static int rnext(void) { rseed = rseed * 1103515245 + 12345; return (rseed >> 16) & 0x7fff; }

int main(void) {
    gen_zetas();

    int total_err = 0;
    int max_a = 0, max_b = 0;
    for (int trial = 0; trial < 200; trial++) {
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

        if (err && total_err < 3) {
            printf("trial %d errors=%d (first lanes: a[0]=%d b[0]=%d)\n",
                   trial, err, a[0], b[0]);
        }
        total_err += err;
        int ma = max_abs(a, N), mb = max_abs(b, N);
        if (ma > max_a) max_a = ma;
        if (mb > max_b) max_b = mb;
    }
    printf("trials: 200  total_err: %d\n", total_err);
    printf("max |scalar mont output|    = %d\n", max_a);
    printf("max |AVX2 nttru output|  = %d   (int16 cap 32767)\n", max_b);
    return total_err == 0 ? 0 : 1;
}
