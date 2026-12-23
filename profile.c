#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static double wall_time(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

/* ---------------- 64-bit modular arithmetic & primality ---------------- */

static inline uint64_t add_mod(uint64_t a, uint64_t b, uint64_t m) {
    uint64_t s = a + b;
    return (s >= m) ? (s - m) : s;
}

static inline uint64_t sub_mod(uint64_t a, uint64_t b, uint64_t m) {
    return (a >= b) ? (a - b) : (a + m - b);
}

static inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t m) {
    return (uint64_t)(((__uint128_t)a * b) % m);
}

static uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t m) {
    uint64_t res = 1;
    base %= m;
    while (exp > 0) {
        if (exp & 1) res = mul_mod(res, base, m);
        base = mul_mod(base, base, m);
        exp >>= 1;
    }
    return res;
}

static int is_prime_u64(uint64_t n) {
    if (n < 2) return 0;
    static const uint64_t small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (size_t i = 0; i < sizeof(small)/sizeof(small[0]); i++) {
        if (n == small[i]) return 1;
        if (n % small[i] == 0) return 0;
    }
    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1) == 0) { d >>= 1; s++; }
    for (size_t i = 0; i < sizeof(small)/sizeof(small[0]); i++) {
        uint64_t a = small[i];
        uint64_t x = pow_mod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        int comp = 1;
        for (int r = 1; r < s; r++) {
            x = mul_mod(x, x, n);
            if (x == n - 1) { comp = 0; break; }
        }
        if (comp) return 0;
    }
    return 1;
}

#define NUM_PRIMES 6

static void get_primes(uint64_t primes[NUM_PRIMES]) {
    uint64_t cand = (1ULL << 61) - 1;
    int found = 0;
    while (found < NUM_PRIMES) {
        if (is_prime_u64(cand)) {
            primes[found++] = cand;
        }
        cand -= 2;
    }
}

/* ---------------- Big integer (base 10^9) for CRT output ---------------- */

#define BASE 1000000000ULL
#define MAX_LIMBS 24 /* supports up to 10^216 */

typedef struct {
    uint32_t d[MAX_LIMBS];
    int len;
} BigInt;

static void bi_zero(BigInt *a) {
    memset(a->d, 0, sizeof(a->d));
    a->len = 0;
}

static void bi_mul_add_u64(BigInt *a, uint64_t mul, uint64_t add) {
    /* Multiply a by mul (up to 2^61) and add add (up to 2^61). */
    /* Split mul/add? Easier: multiply using __uint128_t per limb. */
    __uint128_t carry = add;
    for (int i = 0; i < a->len; i++) {
        __uint128_t cur = (__uint128_t)a->d[i] * mul + carry;
        a->d[i] = (uint32_t)(cur % BASE);
        carry = cur / BASE;
    }
    while (carry > 0) {
        if (a->len >= MAX_LIMBS) {
            fprintf(stderr, "BigInt overflow!\n");
            exit(1);
        }
        a->d[a->len++] = (uint32_t)(carry % BASE);
        carry /= BASE;
    }
}

static void bi_to_str(const BigInt *a, char *buf, size_t buf_sz) {
    if (a->len == 0) {
        snprintf(buf, buf_sz, "0");
        return;
    }
    size_t pos = 0;
    pos += (size_t)snprintf(buf + pos, buf_sz - pos, "%" PRIu32, a->d[a->len - 1]);
    for (int i = a->len - 2; i >= 0; i--) {
        pos += (size_t)snprintf(buf + pos, buf_sz - pos, "%09" PRIu32, a->d[i]);
    }
}

static void crt_reconstruct(const uint64_t r[NUM_PRIMES],
                            const uint64_t p[NUM_PRIMES],
                            BigInt *out) {
    uint64_t inv[NUM_PRIMES][NUM_PRIMES];
    for (int i = 0; i < NUM_PRIMES; i++) {
        for (int j = i + 1; j < NUM_PRIMES; j++) {
            inv[i][j] = pow_mod(p[i] % p[j], p[j] - 2, p[j]);
        }
    }
    uint64_t x[NUM_PRIMES];
    for (int i = 0; i < NUM_PRIMES; i++) {
        uint64_t t = r[i] % p[i];
        for (int j = 0; j < i; j++) {
            t = sub_mod(t, x[j] % p[i], p[i]);
            t = mul_mod(t, inv[j][i], p[i]);
        }
        x[i] = t;
    }
    bi_zero(out);
    for (int i = NUM_PRIMES - 1; i >= 0; i--) {
        bi_mul_add_u64(out, p[i], x[i]);
    }
}

/* ---------------- Self-test for CRT + BigInt (> 10^40) ---------------- */

static int run_selftest(void) {
    uint64_t p[NUM_PRIMES];
    get_primes(p);

    /* Test 1: 12345678901234567890123456789012345678901234567890 (50 digits) */
    const char *test_strs[] = {
        "0",
        "1",
        "12345678901234567890123456789012345678901234567890",
        "99999999999999999999999999999999999999999999999999"
        "99999999999999999999999999999999999999999999999999", /* 10^100 - 1 */
        "10000000000000000000000000000000000000000000000000"
        "00000000000000000000000000000000000000000000000000"  /* 10^100 */
    };
    int ok = 1;
    for (size_t t = 0; t < sizeof(test_strs)/sizeof(test_strs[0]); t++) {
        const char *s = test_strs[t];
        uint64_t r[NUM_PRIMES];
        for (int i = 0; i < NUM_PRIMES; i++) {
            uint64_t rem = 0;
            for (const char *q = s; *q; q++) {
                rem = add_mod(mul_mod(rem, 10, p[i]), (uint64_t)(*q - '0'), p[i]);
            }
            r[i] = rem;
        }
        BigInt bi;
        crt_reconstruct(r, p, &bi);
        char buf[256];
        bi_to_str(&bi, buf, sizeof(buf));
        if (strcmp(buf, s) != 0) {
            fprintf(stderr, "SELFTEST FAIL:\n  got: %s\n  exp: %s\n", buf, s);
            ok = 0;
        }
    }
    if (ok) {
        printf("SELFTEST OK (6 primes, max > 10^110, verified up to 10^100)\n");
    }
    return ok ? 0 : 1;
}

/* ---------------- Broken-profile DP transitions ----------------
 * Per-frontier-cell states (2 bits each, 4 states total):
 *   0 = L0     (role L, deg 0 so far; MUST get exactly 1 future edge to a C)
 *   1 = C_need (role C, unsatisfied: deg 0, or deg 1 from a backward neighbor;
 *               MUST get >= 1 future edge to an L)
 *   2 = C_ok   (role C, satisfied: deg >= 2, or deg 1 from a future neighbor;
 *               may get >= 0 future edges to L)
 *   3 = L_done (role L, deg 1 already; MUST get 0 future edges)
 *
 * Canonical K2 tie-breaker: in row-major order, for every K2 edge (u, v)
 * with u < v, u has role C and v has role L. Equivalently, a C vertex
 * with final degree 1 must have its unique neighbor > itself (a future edge).
 */

typedef struct {
    uint8_t in;
    uint8_t out;
} Trans;

static Trans trans_c0[32];    /* r > 0, c == 0: 4 -> 4 (idx = u -> v_new) */
static int n_trans_c0 = 0;

static Trans trans_r0[64];    /* r == 0, c > 0: 4 -> 16 (idx = l -> l_new | (v_new << 2)) */
static int n_trans_r0 = 0;

static Trans trans_mid[128];  /* r > 0, c > 0: 16 -> 16 (idx = l|(u<<2) -> l_new|(v_new<<2)) */
static int n_trans_mid = 0;

static void build_transitions(void) {
    n_trans_c0 = 0;
    n_trans_r0 = 0;
    n_trans_mid = 0;

    /* r > 0, c == 0 (has_up=1, has_left=0) */
    for (int u = 0; u < 4; u++) {
        for (int eu = 0; eu <= 1; eu++) {
            for (int v_role = 0; v_role <= 1; v_role++) {
                if (eu == 0) {
                    if (u != 2 && u != 3) continue;
                } else {
                    if (v_role == 0 && (u != 1 && u != 2)) continue;
                    if (v_role == 1 && u != 0) continue;
                }
                int v_new;
                if (v_role == 0) {
                    v_new = (eu == 0) ? 0 : 3;
                } else {
                    v_new = 1; /* deg is 0 or 1 (from backward edge) */
                }
                trans_c0[n_trans_c0++] = (Trans){(uint8_t)u, (uint8_t)v_new};
            }
        }
    }

    /* r == 0, c > 0 (has_up=0, has_left=1) */
    for (int l = 0; l < 4; l++) {
        for (int el = 0; el <= 1; el++) {
            for (int v_role = 0; v_role <= 1; v_role++) {
                int l_new = l;
                if (el == 1) {
                    if (v_role == 0) {
                        if (l != 1 && l != 2) continue;
                        l_new = 2;
                    } else {
                        if (l != 0) continue;
                        l_new = 3;
                    }
                }
                int v_new;
                if (v_role == 0) {
                    v_new = (el == 0) ? 0 : 3;
                } else {
                    v_new = 1; /* deg is 0 or 1 (from backward edge) */
                }
                trans_r0[n_trans_r0++] = (Trans){(uint8_t)l, (uint8_t)(l_new | (v_new << 2))};
            }
        }
    }

    /* r > 0, c > 0 (has_up=1, has_left=1) */
    for (int l = 0; l < 4; l++) {
        for (int u = 0; u < 4; u++) {
            for (int eu = 0; eu <= 1; eu++) {
                for (int el = 0; el <= 1; el++) {
                    for (int v_role = 0; v_role <= 1; v_role++) {
                        if (eu == 0) {
                            if (u != 2 && u != 3) continue;
                        } else {
                            if (v_role == 0 && (u != 1 && u != 2)) continue;
                            if (v_role == 1 && u != 0) continue;
                        }
                        int l_new = l;
                        if (el == 1) {
                            if (v_role == 0) {
                                if (l != 1 && l != 2) continue;
                                l_new = 2;
                            } else {
                                if (l != 0) continue;
                                l_new = 3;
                            }
                        }
                        int deg = eu + el;
                        int v_new;
                        if (v_role == 0) {
                            if (deg > 1) continue;
                            v_new = (deg == 0) ? 0 : 3;
                        } else {
                            v_new = (deg == 2) ? 2 : 1;
                        }
                        trans_mid[n_trans_mid++] = (Trans){
                            (uint8_t)(l | (u << 2)),
                            (uint8_t)(l_new | (v_new << 2))
                        };
                    }
                }
            }
        }
    }
}

static uint64_t dp_solve_mod(int n, uint64_t *dp, uint64_t mod) {
    uint64_t num_states = 1ULL << (2 * n);

    /* Cell (0, 0): v can be L0 (0) or C_need (1). Only indices 0..3 are active. */
    dp[0] = 1;
    dp[1] = 1;
    dp[2] = 0;
    dp[3] = 0;

    /* Row 0, cols 1..n-1 */
    for (int c = 1; c < n; c++) {
        uint64_t lo_size = 1ULL << (2 * (c - 1));
        int shift = 2 * (c - 1);
        for (uint64_t lo = 0; lo < lo_size; lo++) {
            uint64_t in[4];
            for (int l = 0; l < 4; l++) {
                in[l] = dp[lo | ((uint64_t)l << shift)];
            }
            uint64_t out[16] = {0};
            for (int t = 0; t < n_trans_r0; t++) {
                uint64_t val = out[trans_r0[t].out] + in[trans_r0[t].in];
                if (val >= mod) val -= mod;
                out[trans_r0[t].out] = val;
            }
            for (int pair = 0; pair < 16; pair++) {
                dp[lo | ((uint64_t)pair << shift)] = out[pair];
            }
        }
    }

    /* Rows 1..n-1 */
    for (int r = 1; r < n; r++) {
        /* col 0: 4 -> 4 in-place */
        uint64_t hi_count = 1ULL << (2 * (n - 1));
        #pragma omp parallel for schedule(static) if (hi_count >= 4096)
        for (uint64_t hi = 0; hi < hi_count; hi++) {
            uint64_t base = hi << 2;
            uint64_t in0 = dp[base + 0];
            uint64_t in1 = dp[base + 1];
            uint64_t in2 = dp[base + 2];
            uint64_t in3 = dp[base + 3];
            uint64_t in[4] = {in0, in1, in2, in3};
            uint64_t out[4] = {0, 0, 0, 0};
            for (int t = 0; t < n_trans_c0; t++) {
                uint64_t val = out[trans_c0[t].out] + in[trans_c0[t].in];
                if (val >= mod) val -= mod;
                out[trans_c0[t].out] = val;
            }
            dp[base + 0] = out[0];
            dp[base + 1] = out[1];
            dp[base + 2] = out[2];
            dp[base + 3] = out[3];
        }

        /* cols 1..n-1: 16 -> 16 in-place */
        for (int c = 1; c < n; c++) {
            int shift = 2 * (c - 1);
            int hi_shift = 2 * (c + 1);
            uint64_t lo_size = 1ULL << shift;
            uint64_t hi_size = 1ULL << (2 * (n - c - 1));
            uint64_t total = lo_size * hi_size;

            if (hi_size >= lo_size) {
                #pragma omp parallel for schedule(static) if (total >= 2048)
                for (uint64_t hi = 0; hi < hi_size; hi++) {
                    uint64_t base_hi = hi << hi_shift;
                    for (uint64_t lo = 0; lo < lo_size; lo++) {
                        uint64_t base = base_hi | lo;
                        uint64_t in[16];
                        for (int p = 0; p < 16; p++) {
                            in[p] = dp[base | ((uint64_t)p << shift)];
                        }
                        uint64_t out[16] = {0};
                        for (int t = 0; t < n_trans_mid; t++) {
                            uint64_t val = out[trans_mid[t].out] + in[trans_mid[t].in];
                            if (val >= mod) val -= mod;
                            out[trans_mid[t].out] = val;
                        }
                        for (int p = 0; p < 16; p++) {
                            dp[base | ((uint64_t)p << shift)] = out[p];
                        }
                    }
                }
            } else {
                for (uint64_t hi = 0; hi < hi_size; hi++) {
                    uint64_t base_hi = hi << hi_shift;
                    #pragma omp parallel for schedule(static) if (lo_size >= 2048)
                    for (uint64_t lo = 0; lo < lo_size; lo++) {
                        uint64_t base = base_hi | lo;
                        uint64_t in[16];
                        for (int p = 0; p < 16; p++) {
                            in[p] = dp[base | ((uint64_t)p << shift)];
                        }
                        uint64_t out[16] = {0};
                        for (int t = 0; t < n_trans_mid; t++) {
                            uint64_t val = out[trans_mid[t].out] + in[trans_mid[t].in];
                            if (val >= mod) val -= mod;
                            out[trans_mid[t].out] = val;
                        }
                        for (int p = 0; p < 16; p++) {
                            dp[base | ((uint64_t)p << shift)] = out[p];
                        }
                    }
                }
            }
        }
    }

    /* Sum over all states where every vertex is in {2 (C_ok), 3 (L_done)}. */
    (void)num_states;
    uint64_t valid_count = 1ULL << n;
    uint64_t ans = 0;
    for (uint64_t b = 0; b < valid_count; b++) {
        uint64_t mask = 0;
        for (int j = 0; j < n; j++) {
            uint64_t st = ((b >> j) & 1ULL) ? 3ULL : 2ULL;
            mask |= (st << (2 * j));
        }
        ans = add_mod(ans, dp[mask], mod);
    }
    return ans;
}

/* ---------------- Brute force (n <= 4) ---------------- */

static uint64_t brute_solve(int n) {
    int V = n * n;
    int eu[64], ev[64];
    int E = 0;
    for (int r = 0; r < n; r++) {
        for (int c = 0; c < n; c++) {
            int v = r * n + c;
            if (c + 1 < n) { eu[E] = v; ev[E] = v + 1; E++; }
            if (r + 1 < n) { eu[E] = v; ev[E] = v + n; E++; }
        }
    }
    uint64_t total_subsets = 1ULL << E;
    uint64_t count = 0;
    #pragma omp parallel for reduction(+:count) schedule(static) if (total_subsets >= 4096)
    for (uint64_t mask = 0; mask < total_subsets; mask++) {
        int deg[16] = {0};
        for (int e = 0; e < E; e++) {
            if ((mask >> e) & 1ULL) {
                deg[eu[e]]++;
                deg[ev[e]]++;
            }
        }
        int ok = 1;
        for (int v = 0; v < V; v++) {
            if (deg[v] == 0) { ok = 0; break; }
        }
        if (!ok) continue;
        for (int e = 0; e < E; e++) {
            if ((mask >> e) & 1ULL) {
                if (deg[eu[e]] >= 2 && deg[ev[e]] >= 2) {
                    ok = 0;
                    break;
                }
            }
        }
        if (ok) count++;
    }
    return count;
}

/* ---------------- Main ---------------- */

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <n> [brute]\n", argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "selftest") == 0) {
        return run_selftest();
    }

    int n = atoi(argv[1]);
    if (n < 1 || n > 14) {
        fprintf(stderr, "n must be between 1 and 14 (got %d)\n", n);
        return 1;
    }

    int is_brute = (argc >= 3 && strcmp(argv[2], "brute") == 0);
    double t0 = wall_time();

    if (is_brute) {
        if (n > 4) {
            fprintf(stderr, "brute mode supports n <= 4 (got %d)\n", n);
            return 1;
        }
        uint64_t ans = brute_solve(n);
        double t1 = wall_time();
        printf("MEC n=%d count=%" PRIu64 " seconds=%.6f\n", n, ans, t1 - t0);
        return 0;
    }

    build_transitions();

    uint64_t primes[NUM_PRIMES];
    get_primes(primes);

    uint64_t num_states = 1ULL << (2 * n);
    uint64_t *dp = (uint64_t *)malloc((size_t)num_states * sizeof(uint64_t));
    if (!dp) {
        fprintf(stderr, "Failed to allocate %" PRIu64 " bytes for n=%d\n",
                num_states * sizeof(uint64_t), n);
        return 1;
    }

    /* For small n (<= 6), a single prime suffices; otherwise run all NUM_PRIMES + CRT. */
    int k_primes = (n <= 6) ? 1 : NUM_PRIMES;
    uint64_t residues[NUM_PRIMES] = {0};
    for (int i = 0; i < k_primes; i++) {
        residues[i] = dp_solve_mod(n, dp, primes[i]);
    }

    free(dp);

    char out_str[256];
    if (k_primes == 1) {
        snprintf(out_str, sizeof(out_str), "%" PRIu64, residues[0]);
    } else {
        BigInt ans;
        crt_reconstruct(residues, primes, &ans);
        bi_to_str(&ans, out_str, sizeof(out_str));
    }

    double t1 = wall_time();
    printf("MEC n=%d count=%s seconds=%.6f\n", n, out_str, t1 - t0);
    return 0;
}
