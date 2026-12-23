#include <inttypes.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* 384-bit unsigned integer (6 x 64-bit limbs, little-endian).
 * Max value: 2^384 - 1 ~= 3.94 * 10^115 (well above 10^100). */
#define NLIMBS 6

typedef struct {
    uint64_t w[NLIMBS];
} u384;

static inline void u384_zero(u384 *a) {
    for (int i = 0; i < NLIMBS; i++) a->w[i] = 0;
}

static inline void u384_set_u64(u384 *a, uint64_t v) {
    a->w[0] = v;
    for (int i = 1; i < NLIMBS; i++) a->w[i] = 0;
}

static inline bool u384_is_zero(const u384 *a) {
    uint64_t x = 0;
    for (int i = 0; i < NLIMBS; i++) x |= a->w[i];
    return x == 0;
}

/* Returns true if overflow occurred. */
static inline bool u384_add(u384 *dst, const u384 *a, const u384 *b) {
    unsigned __int128 carry = 0;
    for (int i = 0; i < NLIMBS; i++) {
        unsigned __int128 s = (unsigned __int128)a->w[i] + b->w[i] + carry;
        dst->w[i] = (uint64_t)s;
        carry = s >> 64;
    }
    return carry != 0;
}

static inline bool u384_add_inplace(u384 *dst, const u384 *b) {
    return u384_add(dst, dst, b);
}

/* dst = a * m; returns true on overflow. */
static bool u384_mul_u64(u384 *dst, const u384 *a, uint64_t m) {
    unsigned __int128 carry = 0;
    for (int i = 0; i < NLIMBS; i++) {
        unsigned __int128 p = (unsigned __int128)a->w[i] * m + carry;
        dst->w[i] = (uint64_t)p;
        carry = p >> 64;
    }
    return carry != 0;
}

/* dst = a * b; returns true on overflow. */
static bool u384_mul(u384 *dst, const u384 *a, const u384 *b) {
    unsigned __int128 res[2 * NLIMBS];
    for (int i = 0; i < 2 * NLIMBS; i++) res[i] = 0;
    for (int i = 0; i < NLIMBS; i++) {
        if (a->w[i] == 0) continue;
        unsigned __int128 carry = 0;
        for (int j = 0; j < NLIMBS; j++) {
            unsigned __int128 cur = res[i + j] + (unsigned __int128)a->w[i] * b->w[j] + carry;
            res[i + j] = (uint64_t)cur;
            carry = cur >> 64;
        }
        int k = i + NLIMBS;
        while (carry && k < 2 * NLIMBS) {
            unsigned __int128 cur = res[k] + carry;
            res[k] = (uint64_t)cur;
            carry = cur >> 64;
            k++;
        }
    }
    bool ovf = false;
    for (int i = NLIMBS; i < 2 * NLIMBS; i++) {
        if (res[i] != 0) ovf = true;
    }
    for (int i = 0; i < NLIMBS; i++) dst->w[i] = (uint64_t)res[i];
    return ovf;
}

static bool u384_from_dec(u384 *dst, const char *s) {
    u384_zero(dst);
    for (const char *p = s; *p; p++) {
        if (*p < '0' || *p > '9') return false;
        if (u384_mul_u64(dst, dst, 10)) return false;
        u384 d;
        u384_set_u64(&d, (uint64_t)(*p - '0'));
        if (u384_add_inplace(dst, &d)) return false;
    }
    return true;
}

/* Format u384 into decimal string buffer (size >= 128). */
static void u384_to_dec(const u384 *a, char *buf, size_t bufsz) {
    u384 tmp = *a;
    char rev[160];
    int len = 0;
    if (u384_is_zero(&tmp)) {
        snprintf(buf, bufsz, "0");
        return;
    }
    while (!u384_is_zero(&tmp)) {
        unsigned __int128 rem = 0;
        for (int i = NLIMBS - 1; i >= 0; i--) {
            unsigned __int128 cur = (rem << 64) | tmp.w[i];
            tmp.w[i] = (uint64_t)(cur / 1000000000ULL);
            rem = cur % 1000000000ULL;
        }
        uint32_t chunk = (uint32_t)rem;
        if (u384_is_zero(&tmp)) {
            if (chunk == 0) break;
            while (chunk > 0) {
                rev[len++] = (char)('0' + (chunk % 10));
                chunk /= 10;
            }
        } else {
            for (int k = 0; k < 9; k++) {
                rev[len++] = (char)('0' + (chunk % 10));
                chunk /= 10;
            }
        }
    }
    if ((size_t)(len + 1) > bufsz) {
        fprintf(stderr, "Buffer too small in u384_to_dec\n");
        exit(1);
    }
    for (int i = 0; i < len; i++) buf[i] = rev[len - 1 - i];
    buf[len] = '\0';
}

/* Independent base-10 schoolbook add/mul for unit testing. */
static void dec_add(const char *a, const char *b, char *out) {
    int la = (int)strlen(a);
    int lb = (int)strlen(b);
    int i = la - 1, j = lb - 1, k = 0, carry = 0;
    char rev[256];
    while (i >= 0 || j >= 0 || carry) {
        int da = (i >= 0) ? (a[i--] - '0') : 0;
        int db = (j >= 0) ? (b[j--] - '0') : 0;
        int s = da + db + carry;
        rev[k++] = (char)('0' + (s % 10));
        carry = s / 10;
    }
    while (k > 1 && rev[k - 1] == '0') k--;
    for (int t = 0; t < k; t++) out[t] = rev[k - 1 - t];
    out[k] = '\0';
}

static void dec_mul(const char *a, const char *b, char *out) {
    int la = (int)strlen(a);
    int lb = (int)strlen(b);
    int res[320];
    memset(res, 0, sizeof(res));
    for (int i = la - 1; i >= 0; i--) {
        for (int j = lb - 1; j >= 0; j--) {
            int pos = (la - 1 - i) + (lb - 1 - j);
            res[pos] += (a[i] - '0') * (b[j] - '0');
        }
    }
    int len = la + lb;
    int carry = 0;
    for (int i = 0; i < len || carry; i++) {
        int cur = res[i] + carry;
        res[i] = cur % 10;
        carry = cur / 10;
        if (i + 1 > len) len = i + 1;
    }
    while (len > 1 && res[len - 1] == 0) len--;
    for (int i = 0; i < len; i++) out[i] = (char)('0' + res[len - 1 - i]);
    out[len] = '\0';
}

static int run_bigint_tests(void) {
    const char *pairs[][2] = {
        {"12345678901234567890123456789012345678901234567890",
         "98765432109876543210987654321098765432109876543210"},
        {"99999999999999999999999999999999999999999999999999",
         "1"},
        {"31415926535897932384626433832795028841971693993751",
         "27182818284590452353602874713526624977572470936999"},
        {"18446744073709551615000000000000000000000000000000",
         "18446744073709551615"},
        {"100000000000000000000000000000000000000000000000000",
         "100000000000000000000000000000000000000000000000000"}
    };
    int npairs = (int)(sizeof(pairs) / sizeof(pairs[0]));
    for (int i = 0; i < npairs; i++) {
        u384 a, b, s, p;
        char buf[160], exp_add[256], exp_mul[320];
        if (!u384_from_dec(&a, pairs[i][0]) || !u384_from_dec(&b, pairs[i][1])) {
            fprintf(stderr, "FAIL parse case %d\n", i);
            return 1;
        }
        u384_to_dec(&a, buf, sizeof(buf));
        if (strcmp(buf, pairs[i][0]) != 0) {
            fprintf(stderr, "FAIL roundtrip a case %d: got %s\n", i, buf);
            return 1;
        }
        u384_to_dec(&b, buf, sizeof(buf));
        if (strcmp(buf, pairs[i][1]) != 0) {
            fprintf(stderr, "FAIL roundtrip b case %d: got %s\n", i, buf);
            return 1;
        }
        if (u384_add(&s, &a, &b)) {
            fprintf(stderr, "FAIL add overflow case %d\n", i);
            return 1;
        }
        u384_to_dec(&s, buf, sizeof(buf));
        dec_add(pairs[i][0], pairs[i][1], exp_add);
        if (strcmp(buf, exp_add) != 0) {
            fprintf(stderr, "FAIL add case %d: got %s exp %s\n", i, buf, exp_add);
            return 1;
        }
        if (u384_mul(&p, &a, &b)) {
            fprintf(stderr, "FAIL mul overflow case %d\n", i);
            return 1;
        }
        u384_to_dec(&p, buf, sizeof(buf));
        dec_mul(pairs[i][0], pairs[i][1], exp_mul);
        if (strcmp(buf, exp_mul) != 0) {
            fprintf(stderr, "FAIL mul case %d: got %s exp %s\n", i, buf, exp_mul);
            return 1;
        }
    }
    /* Test 2^300 and Fibonacci-like repeated doubling > 10^100 */
    u384 x;
    u384_set_u64(&x, 1);
    char dec[320];
    strcpy(dec, "1");
    for (int k = 1; k <= 340; k++) {
        char buf[160], ndec[320];
        if (u384_add(&x, &x, &x)) {
            fprintf(stderr, "FAIL 2^%d overflow\n", k);
            return 1;
        }
        dec_add(dec, dec, ndec);
        strcpy(dec, ndec);
        if (k == 140 || k == 220 || k == 333 || k == 340) {
            u384_to_dec(&x, buf, sizeof(buf));
            if (strcmp(buf, dec) != 0) {
                fprintf(stderr, "FAIL 2^%d: got %s exp %s\n", k, buf, dec);
                return 1;
            }
        }
    }
    printf("TEST u384 OK (verified add/mul/print above 10^40 and 10^100)\n");
    return 0;
}

/* Brute force: literally enumerate all 2^m edge subsets for n <= 4. */
static uint64_t count_brute(int n) {
    if (n <= 0 || n > 4) {
        fprintf(stderr, "brute supports 1 <= n <= 4\n");
        exit(1);
    }
    int vcount = n * n;
    int eu[32], ev[32];
    int m = 0;
    for (int r = 0; r < n; r++) {
        for (int c = 0; c < n; c++) {
            int u = r * n + c;
            if (c + 1 < n) {
                eu[m] = u;
                ev[m] = u + 1;
                m++;
            }
            if (r + 1 < n) {
                eu[m] = u;
                ev[m] = u + n;
                m++;
            }
        }
    }
    uint64_t total_masks = 1ULL << m;
    uint64_t ans = 0;
    for (uint64_t mask = 0; mask < total_masks; mask++) {
        uint8_t deg[16];
        for (int i = 0; i < vcount; i++) deg[i] = 0;
        for (int e = 0; e < m; e++) {
            if ((mask >> e) & 1ULL) {
                deg[eu[e]]++;
                deg[ev[e]]++;
            }
        }
        bool ok = true;
        for (int i = 0; i < vcount; i++) {
            if (deg[i] == 0) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        for (int e = 0; e < m; e++) {
            if ((mask >> e) & 1ULL) {
                if (deg[eu[e]] >= 2 && deg[ev[e]] >= 2) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) ans++;
    }
    return ans;
}

/* Full-row transfer matrix using 3-state vertical cut encoding in {0, 1, 2}^n:
 *   0: vertical edge (r-1, j) -- (r, j) NOT chosen
 *   1: vertical edge chosen AND top vertex (r-1, j) has final degree == 1
 *      (so bottom vertex (r, j) may have final degree 1 or >= 2)
 *   2: vertical edge chosen AND top vertex (r-1, j) has final degree >= 2
 *      (so bottom vertex (r, j) MUST have final degree == 1)
 *
 * For each input row state a, gen_row recursively enumerates all valid full-row
 * horizontal edge choices h[0..n-2] and downward vertical edge choices
 * down[0..n-1] (which uniquely determine the next cut state b[0..n-1]), and
 * adds cur[a] to next[b].
 */
static int g_n;
static int g_pow3[13];
static int g_is_last;

/* Recursive full-row choice enumerator for input row state a[0..n-1].
 * Parameters at column j:
 *   prev_h:   horizontal edge (j-1, j) chosen? (0 or 1)
 *   prev_d2:  if prev_h == 1, did vertex (j-1) have final degree >= 2? (0 or 1)
 *             (so if prev_h && prev_d2, vertex j MUST have final degree == 1)
 *   b_idx:    base-3 index of output row state b built for columns 0..j-1.
 */
static void gen_row(int j, const uint8_t *a, int prev_h, int prev_d2,
                    int b_idx, const u384 *val, u384 *next) {
    if (j == g_n) {
        if (u384_add_inplace(&next[b_idx], val)) {
            fprintf(stderr, "u384 overflow!\n");
            exit(2);
        }
        return;
    }

    int up = (a[j] > 0);
    int force_deg1 = (a[j] == 2) || (prev_h && prev_d2);
    int h_max = (j + 1 < g_n) ? 1 : 0;
    int d_max = g_is_last ? 0 : 1;
    int base = g_pow3[j];

    for (int right = 0; right <= h_max; right++) {
        for (int down = 0; down <= d_max; down++) {
            int deg = up + prev_h + right + down;
            if (deg == 0) continue;
            if (force_deg1 && deg != 1) continue;
            int bj = 0;
            if (down) {
                bj = (deg == 1) ? 1 : 2;
            }
            int d2 = (deg >= 2) ? 1 : 0;
            gen_row(j + 1, a, right, d2, b_idx + bj * base, val, next);
        }
    }
}

static u384 count_rows(int n) {
    if (n <= 0 || n > 12) {
        fprintf(stderr, "rows supports 1 <= n <= 12\n");
        exit(1);
    }
    g_n = n;
    g_pow3[0] = 1;
    for (int i = 1; i <= n; i++) g_pow3[i] = g_pow3[i - 1] * 3;
    int states = g_pow3[n];

    u384 *cur = (u384 *)calloc((size_t)states, sizeof(u384));
    u384 *next = (u384 *)calloc((size_t)states, sizeof(u384));
    if (!cur || !next) {
        fprintf(stderr, "Out of memory for n=%d (states=%d)\n", n, states);
        exit(1);
    }
    u384_set_u64(&cur[0], 1);

#ifdef _OPENMP
    int nthreads = omp_get_max_threads();
#else
    int nthreads = 1;
#endif
    u384 **tbuf = NULL;
#ifdef _OPENMP
    if (n >= 7 && nthreads > 1) {
        tbuf = (u384 **)malloc((size_t)nthreads * sizeof(u384 *));
        if (!tbuf) {
            fprintf(stderr, "Out of memory for thread buffers\n");
            exit(1);
        }
        for (int t = 0; t < nthreads; t++) {
            tbuf[t] = (u384 *)calloc((size_t)states, sizeof(u384));
            if (!tbuf[t]) {
                fprintf(stderr, "Out of memory for thread buffer %d\n", t);
                exit(1);
            }
        }
    }
#endif

    for (int r = 0; r < n; r++) {
        g_is_last = (r == n - 1);
#ifdef _OPENMP
        if (tbuf) {
            #pragma omp parallel
            {
                int tid = omp_get_thread_num();
                u384 *local = tbuf[tid];
                memset(local, 0, (size_t)states * sizeof(u384));

                #pragma omp for schedule(dynamic, 256)
                for (int s = 0; s < states; s++) {
                    if (u384_is_zero(&cur[s])) continue;
                    uint8_t a[12];
                    int tmp = s;
                    for (int j = 0; j < n; j++) {
                        a[j] = (uint8_t)(tmp % 3);
                        tmp /= 3;
                    }
                    gen_row(0, a, 0, 0, 0, &cur[s], local);
                }
            }
            memset(next, 0, (size_t)states * sizeof(u384));
            for (int t = 0; t < nthreads; t++) {
                u384 *local = tbuf[t];
                for (int s = 0; s < states; s++) {
                    if (!u384_is_zero(&local[s])) {
                        if (u384_add_inplace(&next[s], &local[s])) {
                            fprintf(stderr, "u384 overflow during merge!\n");
                            exit(2);
                        }
                    }
                }
            }
        } else
#endif
        {
            memset(next, 0, (size_t)states * sizeof(u384));
            for (int s = 0; s < states; s++) {
                if (u384_is_zero(&cur[s])) continue;
                uint8_t a[12];
                int tmp = s;
                for (int j = 0; j < n; j++) {
                    a[j] = (uint8_t)(tmp % 3);
                    tmp /= 3;
                }
                gen_row(0, a, 0, 0, 0, &cur[s], next);
            }
        }
        u384 *sw = cur;
        cur = next;
        next = sw;
    }

    u384 ans = cur[0];
    if (tbuf) {
        for (int t = 0; t < nthreads; t++) free(tbuf[t]);
        free(tbuf);
    }
    free(cur);
    free(next);
    return ans;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s n mode (brute|rows|test)\n", argv[0]);
        return 1;
    }
    int n = atoi(argv[1]);
    const char *mode = argv[2];
    if (strcmp(mode, "test") == 0) {
        return run_bigint_tests();
    } else if (strcmp(mode, "brute") == 0) {
        uint64_t ans = count_brute(n);
        printf("CHK n=%d mode=brute count=%" PRIu64 "\n", n, ans);
    } else if (strcmp(mode, "rows") == 0) {
        u384 ans = count_rows(n);
        char buf[160];
        u384_to_dec(&ans, buf, sizeof(buf));
        printf("CHK n=%d mode=rows count=%s\n", n, buf);
    } else {
        fprintf(stderr, "Unknown mode: %s\n", mode);
        return 1;
    }
    return 0;
}
