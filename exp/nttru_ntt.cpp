// Phase 1: C reference implementation of NTTRU NTT for ML-KEM
// Verifies: NTTRU NTT == Montgomery NTT (mod q) for all inputs
//
// Build: g++ -O2 -Wall nttru_ntt.cpp -o nttru_ntt && ./nttru_ntt

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>

typedef int16_t s16;
typedef int32_t s32;

static const int Q   = 3329;
static const int N   = 256;
static const int QINV = -3327;            // q^{-1} mod 2^16  (signed)
static const int MONT = 2285;             // 2^16 mod q (= R)

// ---- Montgomery reference (mirrors mlkem-native poly.c) ----
static s16 mont_reduce(s32 a) {
    int16_t u = (int16_t)((int16_t)a * QINV);
    int16_t t = (int16_t)((a - (s32)u * Q) >> 16);
    return t;
}
static s16 fqmul_mont(s16 a, s16 b) {  // b assumed Montgomery-form (b*R mod q)
    return mont_reduce((s32)a * b);
}

// ---- NTTRU primitives ----
static s16 vpmulhrsw(s16 a, s16 b) {
    s32 prod = (s32)a * b;
    return (s16)((prod + (1 << 14)) >> 15);
}
static s16 fqmul_nttru(s16 a, s16 zeta_const, s16 zeta_twisted) {
    // returns (a * zeta) mod q,  with |result| < q + q/20 (approx)
    s16 t  = vpmulhrsw(a, zeta_twisted);  // approx round(a*zeta/q)
    s16 lo = (s16)((s32)a * zeta_const);  // a*zeta mod 2^16
    return (s16)(lo - (s32)t * Q);
}

// ---- zeta table generation ----
static int bitrev7(int x) {
    int r = 0;
    for (int i = 0; i < 7; i++) { r = (r << 1) | (x & 1); x >>= 1; }
    return r;
}
static int powmod(int base, int exp, int m) {
    long long r = 1, b = base % m;
    while (exp > 0) {
        if (exp & 1) r = r * b % m;
        b = b * b % m;
        exp >>= 1;
    }
    return (int)r;
}
// reduce into (-q/2, q/2]
static s16 sred(int x) {
    x %= Q;
    if (x > Q/2)  x -= Q;
    if (x <= -Q/2) x += Q;
    return (s16)x;
}

static s16 zetas_mont[128];      // zeta * R mod q  (matches mlk_zetas)
static s16 zetas_plain[128];     // zeta mod q
static s16 zetas_twisted[128];   // round(zeta * 2^15 / q)

static void gen_zetas(void) {
    const int root = 17;
    for (int i = 0; i < 128; i++) {
        int z = powmod(root, bitrev7(i), Q);
        zetas_plain[i]   = sred(z);
        zetas_mont[i]    = sred(z * MONT);
        // NTTRU twisted: round(z_signed * 2^15 / q)
        int zs = zetas_plain[i];
        int num = zs * (1 << 15);
        int t;
        if (num >= 0) t = (num + Q/2) / Q;
        else          t = -((-num + Q/2) / Q);
        zetas_twisted[i] = (s16)t;
    }
}

// ---- Montgomery NTT (reference, derived from mlkem-native poly.c) ----
static void ntt_mont(s16 r[N]) {
    unsigned k = 1;
    for (unsigned len = 128; len >= 2; len >>= 1) {
        for (unsigned start = 0; start < N; start += 2 * len) {
            s16 zeta = zetas_mont[k++];
            for (unsigned j = start; j < start + len; j++) {
                s16 t = fqmul_mont(r[j + len], zeta);
                r[j + len] = (s16)(r[j] - t);
                r[j]       = (s16)(r[j] + t);
            }
        }
    }
}

// ---- NTTRU NTT (proposed) ----
static void ntt_nttru(s16 r[N]) {
    unsigned k = 1;
    for (unsigned len = 128; len >= 2; len >>= 1) {
        for (unsigned start = 0; start < N; start += 2 * len) {
            s16 zc = zetas_plain[k];
            s16 zt = zetas_twisted[k];
            k++;
            for (unsigned j = start; j < start + len; j++) {
                s16 t = fqmul_nttru(r[j + len], zc, zt);
                r[j + len] = (s16)(r[j] - t);
                r[j]       = (s16)(r[j] + t);
            }
        }
    }
}

// ---- Helpers ----
static s16 modq(int x) {
    int r = x % Q;
    if (r < 0) r += Q;
    return (s16)r;
}

static int max_abs(const s16 *a, int n) {
    int m = 0;
    for (int i = 0; i < n; i++) {
        int v = a[i] < 0 ? -a[i] : a[i];
        if (v > m) m = v;
    }
    return m;
}

// ---- Tests ----
static int rand_seed = 12345;
static int rand_next(void) {
    rand_seed = rand_seed * 1103515245 + 12345;
    return (rand_seed >> 16) & 0x7fff;
}

static int run_test(int trial) {
    s16 in[N], a[N], b[N];
    for (int i = 0; i < N; i++) {
        // input bound: |x| < q
        int v = (rand_next() % (2*Q+1)) - Q;
        in[i] = (s16)v;
        a[i] = b[i] = in[i];
    }
    ntt_mont(a);
    ntt_nttru(b);

    int max_a = max_abs(a, N);
    int max_b = max_abs(b, N);

    int err = 0;
    for (int i = 0; i < N; i++) {
        if (modq(a[i]) != modq(b[i])) {
            if (err < 5) {
                printf("trial %d idx %d: mont=%d nttru=%d (mod q: %d vs %d)\n",
                       trial, i, a[i], b[i], modq(a[i]), modq(b[i]));
            }
            err++;
        }
    }
    if (trial < 3 || err) {
        printf("trial %d: |mont|<=%d  |nttru|<=%d  errors=%d\n",
               trial, max_a, max_b, err);
    }
    return err;
}

// Stack analysis: compute bound after each layer for NTTRU
static void nttru_stack_analysis(void) {
    printf("\n[NTTRU stack analysis with input |x| < q]\n");
    s16 r[N];
    int max_total = 0;
    for (int trial = 0; trial < 200; trial++) {
        for (int i = 0; i < N; i++)
            r[i] = (s16)((rand_next() % (2*Q+1)) - Q);

        unsigned k = 1;
        int layer = 1;
        for (unsigned len = 128; len >= 2; len >>= 1, layer++) {
            for (unsigned start = 0; start < N; start += 2 * len) {
                s16 zc = zetas_plain[k];
                s16 zt = zetas_twisted[k];
                k++;
                for (unsigned j = start; j < start + len; j++) {
                    s16 t = fqmul_nttru(r[j + len], zc, zt);
                    r[j + len] = (s16)(r[j] - t);
                    r[j]       = (s16)(r[j] + t);
                }
            }
        }
        int m = max_abs(r, N);
        if (m > max_total) max_total = m;
    }
    printf("max |output| over 200 random trials: %d  (int16 capacity: 32767)\n",
           max_total);
}

int main(void) {
    gen_zetas();

    printf("zetas_plain[1..4]   = %d %d %d %d\n",
           zetas_plain[1], zetas_plain[2], zetas_plain[3], zetas_plain[4]);
    printf("zetas_twisted[1..4] = %d %d %d %d\n",
           zetas_twisted[1], zetas_twisted[2], zetas_twisted[3], zetas_twisted[4]);
    printf("zetas_mont[1..4]    = %d %d %d %d\n",
           zetas_mont[1], zetas_mont[2], zetas_mont[3], zetas_mont[4]);

    int total_err = 0;
    for (int t = 0; t < 100; t++) total_err += run_test(t);
    printf("\nTotal errors over 100 random trials: %d\n", total_err);

    nttru_stack_analysis();

    return total_err == 0 ? 0 : 1;
}
