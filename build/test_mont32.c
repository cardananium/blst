/*
 * New in the wasm32-mont fork of supranational/blst (not an upstream file).
 * Licensed under the Apache License, Version 2.0, see LICENSE for details.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Native cross-check of the 32-bit-limb lazy-carry Montgomery
 * multiplication in src/no_asm.h (mul_mont_lazy_384 / mul_mont_lazy_256)
 * against the generic mul_mont_n in the same header, for BLS12-381's p
 * (12 limbs) and r (8 limbs).
 *
 * The 32-bit-limb configuration is selected by __BLST_NO_ASM__, but vect.h
 * picks 64-bit limbs on x86_64/aarch64 hosts BEFORE looking at that macro,
 * so the host's architecture macro is undefined on the command line:
 *
 *   clang -O2 -U__aarch64__ -U__x86_64__ -D__BLST_NO_ASM__ \
 *         -I src build/test_mont32.c -o test_mont32 && ./test_mont32
 *
 * Nothing in vect.h/no_asm.h needs the architecture once __BLST_NO_ASM__
 * is set. The test compiles exactly the header the wasm32 build compiles.
 *
 * Domain. blst's contract is inputs below the modulus, and there the two
 * agree bit for bit. The generic loop is in fact exact for every a below
 * 2^(32n) - p with ANY b below 2^(32n) (its intermediate value stays below
 * 2^(32n)); beyond that it drops a carry (the column-(n+1) carry out of
 * "tmp[n] = hi + carry" is folded back into column n by the next
 * "tmp[i] + (hi + carry)"), so its output is not the Montgomery product of
 * anything, while the lazy-carry code's is. The bit-for-bit comparison
 * therefore covers a < 2^(32n) - p (which includes every in-range input,
 * and top-limb-set values up to 0xe5feee14... for p), and the out-of-range
 * remainder is checked against the mathematically expected value instead.
 *
 * The second half of this test covers the unrolled add_mod / sub_mod /
 * mul_by_3_mod / lshift_mod / cneg_mod specialisations in the same header
 * (add_mod_unrolled_384 and friends) against add_mod_n / sub_mod_n /
 * mul_by_3_mod_n / lshift_mod_n / cneg_mod_n. There the demand is stronger,
 * and there is no domain caveat: those generic loops are EXACT for every
 * input below 2^(32n) - they are deterministic pure functions of their
 * limbs, and the specialisations perform the identical chains in the
 * identical order - so agreement is required BIT FOR BIT for ALL inputs
 * below 2^(32n), inputs above the modulus included, and including the
 * carry==1/borrow==0 corner where the generic mask is 1 and the select
 * produces a per-limb mixture rather than either operand. Every comparison
 * below is of that kind; none of them is a congruence.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vect.h"
#if LIMB_T_BITS != 32
# error "this test needs 32-bit limbs: add -U__aarch64__ -U__x86_64__ -D__BLST_NO_ASM__"
#endif
#include "bytes.h"      /* no_asm.h's byte-swapping helpers live here */
#include "no_asm.h"

/* BLS12-381 p and r, little-endian 32-bit limbs. */
static const limb_t BLS_P[12] = {
    0xffffaaab, 0xb9feffff, 0xb153ffff, 0x1eabfffe, 0xf6b0f624, 0x6730d2a0,
    0xf38512bf, 0x64774b84, 0x434bacd7, 0x4b1ba7b6, 0x397fe69a, 0x1a0111ea
};
static const limb_t BLS_R[8] = {
    0x00000001, 0xffffffff, 0xfffe5bfe, 0x53bda402, 0x09a1d805, 0x3339d808,
    0x299d7d48, 0x73eda753
};

/* -p^-1 mod 2^32 by Newton iteration; checked against blst's constants. */
static limb_t neg_inv32(limb_t p0)
{
    limb_t x = p0;               /* correct to 3 bits for odd p0 */
    int i;
    for (i = 0; i < 5; i++)
        x *= 2 - p0 * x;
    return (limb_t)0 - x;
}

/* xorshift128+, seeded; the test is deterministic. */
static unsigned long long s0 = 0x9E3779B97F4A7C15ull, s1 = 0xD1B54A32D192ED03ull;
static limb_t rnd32(void)
{
    unsigned long long x = s0, y = s1;
    s0 = y;
    x ^= x << 23;
    s1 = x ^ y ^ (x >> 17) ^ (y >> 26);
    return (limb_t)((s1 + y) >> 16);
}

static void rnd_vec(limb_t v[], size_t n)
{
    size_t i;
    for (i = 0; i < n; i++)
        v[i] = rnd32();
}

/* Uniform-ish value below p: random limbs, top limb below p's top limb. */
static void rnd_below(limb_t v[], const limb_t p[], size_t n)
{
    rnd_vec(v, n);
    v[n-1] %= p[n-1];
}

/* v -= p; returns 1 on borrow (v was < p, v is left wrapped). */
static int sub_p(limb_t v[], const limb_t p[], size_t n)
{
    llimb_t x;
    limb_t borrow = 0;
    size_t i;
    for (i = 0; i < n; i++) {
        x = v[i] - (p[i] + (llimb_t)borrow);
        v[i] = (limb_t)x;
        borrow = (limb_t)(x >> 32) & 1;
    }
    return borrow;
}

/* v mod p, for v < 2^(32n) (< 2^32 * p, so a handful of subtractions). */
static void mod_p(limb_t v[], const limb_t p[], size_t n)
{
    limb_t t[12];
    for (;;) {
        memcpy(t, v, n * sizeof(limb_t));
        if (sub_p(t, p, n))
            return;
        memcpy(v, t, n * sizeof(limb_t));
    }
}

typedef void (*lazy_fn)(limb_t[], const limb_t[], const limb_t[],
                        const limb_t[], limb_t);

static unsigned long long checked, failed;

static void check_one(const char *what, lazy_fn lazy, const limb_t a[],
                      const limb_t b[], const limb_t p[], limb_t n0, size_t n)
{
    limb_t want[12], got[12];
    size_t i;

    mul_mont_n(want, a, b, p, n0, n);
    lazy(got, a, b, p, n0);
    checked++;
    if (memcmp(want, got, n * sizeof(limb_t)) != 0) {
        if (failed < 10) {
            printf("MISMATCH (%s, n=%zu)\n  a=", what, n);
            for (i = n; i--;) printf("%08x", a[i]);
            printf("\n  b=");
            for (i = n; i--;) printf("%08x", b[i]);
            printf("\n  generic=");
            for (i = n; i--;) printf("%08x", want[i]);
            printf("\n  lazy   =");
            for (i = n; i--;) printf("%08x", got[i]);
            printf("\n");
        }
        failed++;
    }
}

/* Aliasing: ret == a, ret == b, ret == a == b, as callers do. */
static void check_alias(const char *what, lazy_fn lazy, const limb_t a[],
                        const limb_t b[], const limb_t p[], limb_t n0, size_t n)
{
    limb_t want[12], x[12], y[12];

    mul_mont_n(want, a, b, p, n0, n);

    memcpy(x, a, n * sizeof(limb_t));
    lazy(x, x, b, p, n0);
    checked++;
    if (memcmp(want, x, n * sizeof(limb_t))) { failed++; printf("ALIAS ret==a (%s)\n", what); }

    memcpy(y, b, n * sizeof(limb_t));
    lazy(y, a, y, p, n0);
    checked++;
    if (memcmp(want, y, n * sizeof(limb_t))) { failed++; printf("ALIAS ret==b (%s)\n", what); }

    mul_mont_n(want, a, a, p, n0, n);
    memcpy(x, a, n * sizeof(limb_t));
    lazy(x, x, x, p, n0);
    checked++;
    if (memcmp(want, x, n * sizeof(limb_t))) { failed++; printf("ALIAS ret==a==b (%s)\n", what); }
}

/*
 * Beyond the generic loop's exact domain: lazy(a, b) must be congruent to
 * generic(a mod p, b mod p) modulo p (both are a*b*2^(-32n) mod p), and
 * must be below 2^(32n) - which it is by construction.
 */
static void check_congruent(const char *what, lazy_fn lazy, const limb_t a[],
                            const limb_t b[], const limb_t p[], limb_t n0,
                            size_t n)
{
    limb_t ar[12], br[12], want[12], got[12];

    memcpy(ar, a, n * sizeof(limb_t)); mod_p(ar, p, n);
    memcpy(br, b, n * sizeof(limb_t)); mod_p(br, p, n);
    mul_mont_n(want, ar, br, p, n0, n);
    lazy(got, a, b, p, n0);
    mod_p(got, p, n);
    checked++;
    if (memcmp(want, got, n * sizeof(limb_t)) != 0) {
        failed++;
        if (failed < 10) printf("NOT CONGRUENT (%s, n=%zu)\n", what, n);
    }
}

static void run(const char *name, lazy_fn lazy, const limb_t p[], size_t n,
                unsigned long long rounds)
{
    limb_t n0 = neg_inv32(p[0]);
    limb_t zero[12] = {0}, one[12] = {0}, pm1[12], pp1[12], top[12], all1[12];
    limb_t rmp1[12], sq[12], a[12], b[12];
    limb_t amax;                 /* a[n-1] <= amax  <=>  a < 2^(32n) - p */
    size_t i, j;
    unsigned long long r;
    const limb_t *edge[9];
    size_t nedge = 0;

    printf("%s: n=%zu n0=0x%08x\n", name, n, n0);

    one[0] = 1;
    memcpy(pm1, p, n * sizeof(limb_t)); pm1[0] -= 1;
    memcpy(pp1, p, n * sizeof(limb_t)); pp1[0] += 1;
    memset(all1, 0xff, n * sizeof(limb_t));
    memset(top, 0, n * sizeof(limb_t)); top[n-1] = 0xffffffff; top[0] = 0x12345678;
    mul_mont_n(sq, pm1, pm1, p, n0, n);                  /* (p-1)^2 in Mont form */
    /* 2^(32n) - p - 1: the largest a for which the generic loop is exact;
     * its top limb is set high (0xe5feee14 for p, 0x8c1258ac for r). */
    memset(rmp1, 0, n * sizeof(limb_t)); (void)sub_p(rmp1, p, n); rmp1[0] -= 1;
    amax = rmp1[n-1];

    edge[nedge++] = zero; edge[nedge++] = one;  edge[nedge++] = pm1;
    edge[nedge++] = sq;   edge[nedge++] = p;    edge[nedge++] = pp1;
    edge[nedge++] = rmp1; edge[nedge++] = top;  edge[nedge++] = all1;

    /* every pair of edge cases, both orders, including out-of-range ones */
    for (i = 0; i < nedge; i++)
        for (j = 0; j < nedge; j++) {
            if (edge[i][n-1] <= amax) {
                check_one("edge", lazy, edge[i], edge[j], p, n0, n);
                check_alias("edge", lazy, edge[i], edge[j], p, n0, n);
            } else
                check_congruent("edge", lazy, edge[i], edge[j], p, n0, n);
        }

    /* edge against random reduced values */
    for (i = 0; i < nedge; i++)
        for (r = 0; r < 1000; r++) {
            rnd_below(b, p, n);
            if (edge[i][n-1] <= amax)
                check_one("edge x random", lazy, edge[i], b, p, n0, n);
            else
                check_congruent("edge x random", lazy, edge[i], b, p, n0, n);
            check_one("random x edge", lazy, b, edge[i], p, n0, n);
        }

    /* random reduced inputs: the production case */
    for (r = 0; r < rounds; r++) {
        rnd_below(a, p, n);
        rnd_below(b, p, n);
        check_one("random < p", lazy, a, b, p, n0, n);
    }
    /* a with its top limb anywhere up to amax and the lower limbs free (so a
     * few values sit just past 2^(32n)-p-1, outside the proven domain; the
     * two loops still agreed there, which the proof does not promise), b
     * anywhere below 2^(32n): exercises the carry word */
    for (r = 0; r < rounds / 4; r++) {
        rnd_vec(a, n); a[n-1] %= amax + 1;
        rnd_vec(b, n);
        check_one("random wide", lazy, a, b, p, n0, n);
        check_alias("random wide", lazy, a, b, p, n0, n);
    }
    /* beyond that domain, both full range: the lazy result is still the
     * Montgomery product (the generic loop's is not) */
    for (r = 0; r < rounds / 10; r++) {
        rnd_vec(a, n); a[n-1] |= 0xf0000000;
        rnd_vec(b, n);
        check_congruent("random beyond", lazy, a, b, p, n0, n);
    }
    /* squarings, chained: a <- a*a for many steps, from a random start */
    rnd_below(a, p, n);
    for (r = 0; r < rounds / 10; r++) {
        check_one("chained sqr", lazy, a, a, p, n0, n);
        mul_mont_n(a, a, a, p, n0, n);
    }
}

/* ------------------------------------------------------------------ *
 * add_mod / sub_mod / mul_by_3_mod / lshift_mod / cneg_mod
 *
 * Bit-for-bit against the generic loops, for every input below 2^(32n).
 * ------------------------------------------------------------------ */

static unsigned long long ab_checked, ab_failed;

typedef void (*bin_fn)(limb_t[], const limb_t[], const limb_t[],
                       const limb_t[]);
typedef void (*bin_ref)(limb_t[], const limb_t[], const limb_t[],
                        const limb_t[], size_t);
typedef void (*un_fn)(limb_t[], const limb_t[], const limb_t[]);
typedef void (*un_ref)(limb_t[], const limb_t[], const limb_t[], size_t);

static void ab_cmp(const char *what, const limb_t want[], const limb_t got[],
                   size_t n)
{
    size_t i;
    ab_checked++;
    if (memcmp(want, got, n * sizeof(limb_t)) == 0)
        return;
    if (ab_failed < 10) {
        printf("MISMATCH (%s, n=%zu)\n  generic=", what, n);
        for (i = n; i--;) printf("%08x", want[i]);
        printf("\n  unrolled=");
        for (i = n; i--;) printf("%08x", got[i]);
        printf("\n");
    }
    ab_failed++;
}

/* plain call plus the three aliasing patterns callers use */
static void bin_check(const char *what, bin_fn fn, bin_ref ref,
                      const limb_t a[], const limb_t b[], const limb_t p[],
                      size_t n)
{
    limb_t want[12], got[12], x[12];

    ref(want, a, b, p, n);
    fn(got, a, b, p);
    ab_cmp(what, want, got, n);

    memcpy(x, a, n * sizeof(limb_t));
    fn(x, x, b, p);
    ab_cmp(what, want, x, n);                       /* ret == a */

    memcpy(x, b, n * sizeof(limb_t));
    fn(x, a, x, p);
    ab_cmp(what, want, x, n);                       /* ret == b */

    ref(want, a, a, p, n);
    memcpy(x, a, n * sizeof(limb_t));
    fn(x, x, x, p);
    ab_cmp(what, want, x, n);                       /* ret == a == b */
}

static void un_check(const char *what, un_fn fn, un_ref ref,
                     const limb_t a[], const limb_t p[], size_t n)
{
    limb_t want[12], got[12], x[12];

    ref(want, a, p, n);
    fn(got, a, p);
    ab_cmp(what, want, got, n);

    memcpy(x, a, n * sizeof(limb_t));
    fn(x, x, p);
    ab_cmp(what, want, x, n);                       /* ret == a */
}

static void ls_check(const limb_t a[], size_t count, const limb_t p[],
                     size_t n, void (*fn)(limb_t[], const limb_t[], size_t,
                                          const limb_t[]))
{
    limb_t want[12], got[12], x[12];

    lshift_mod_n(want, a, count, p, n);
    fn(got, a, count, p);
    ab_cmp("lshift_mod", want, got, n);

    memcpy(x, a, n * sizeof(limb_t));
    fn(x, x, count, p);
    ab_cmp("lshift_mod", want, x, n);               /* ret == a */
}

static void cn_check(const limb_t a[], bool_t flag, const limb_t p[], size_t n,
                     void (*fn)(limb_t[], const limb_t[], bool_t,
                                const limb_t[]))
{
    limb_t want[12], got[12], x[12];

    cneg_mod_n(want, a, flag, p, n);
    fn(got, a, flag, p);
    ab_cmp("cneg_mod", want, got, n);

    memcpy(x, a, n * sizeof(limb_t));
    fn(x, x, flag, p);
    ab_cmp("cneg_mod", want, x, n);                 /* ret == a */
}

static void run_addsub(const char *name, const limb_t p[], size_t n,
                       unsigned long long rounds,
                       bin_fn add_fn, bin_fn sub_fn, un_fn m3_fn,
                       void (*ls_fn)(limb_t[], const limb_t[], size_t,
                                     const limb_t[]),
                       void (*cn_fn)(limb_t[], const limb_t[], bool_t,
                                     const limb_t[]))
{
    limb_t zero[12] = {0}, one[12] = {0}, pm1[12], pp1[12], top[12], all1[12];
    limb_t rmp1[12], hi[12], a[12], b[12];
    const limb_t *edge[9];
    size_t nedge = 0, i, j;
    unsigned long long r;
    static const size_t counts[5] = { 1, 2, 3, 7, 64 };

    printf("%s: n=%zu\n", name, n);

    one[0] = 1;
    memcpy(pm1, p, n * sizeof(limb_t)); pm1[0] -= 1;
    memcpy(pp1, p, n * sizeof(limb_t)); pp1[0] += 1;
    memset(all1, 0xff, n * sizeof(limb_t));
    memset(top, 0, n * sizeof(limb_t)); top[n-1] = 0xffffffff; top[0] = 0x12345678;
    memset(rmp1, 0, n * sizeof(limb_t)); (void)sub_p(rmp1, p, n); rmp1[0] -= 1;
    /* halfway between p and 2^(32n): forces the carry==1 corner when doubled */
    memset(hi, 0xff, n * sizeof(limb_t)); hi[n-1] = 0x80000000;

    edge[nedge++] = zero; edge[nedge++] = one;  edge[nedge++] = pm1;
    edge[nedge++] = p;    edge[nedge++] = pp1;  edge[nedge++] = rmp1;
    edge[nedge++] = top;  edge[nedge++] = all1; edge[nedge++] = hi;

    /* every ordered pair of edge cases, plain and aliased */
    for (i = 0; i < nedge; i++)
        for (j = 0; j < nedge; j++) {
            bin_check("add_mod edge", add_fn, add_mod_n, edge[i], edge[j], p, n);
            bin_check("sub_mod edge", sub_fn, sub_mod_n, edge[i], edge[j], p, n);
        }

    /* edge against random values, both full range and reduced, both orders */
    for (i = 0; i < nedge; i++)
        for (r = 0; r < 500; r++) {
            rnd_vec(b, n);
            bin_check("add_mod edge x wide", add_fn, add_mod_n, edge[i], b, p, n);
            bin_check("add_mod wide x edge", add_fn, add_mod_n, b, edge[i], p, n);
            bin_check("sub_mod edge x wide", sub_fn, sub_mod_n, edge[i], b, p, n);
            bin_check("sub_mod wide x edge", sub_fn, sub_mod_n, b, edge[i], p, n);
            rnd_below(b, p, n);
            bin_check("add_mod edge x red", add_fn, add_mod_n, edge[i], b, p, n);
            bin_check("sub_mod edge x red", sub_fn, sub_mod_n, edge[i], b, p, n);
        }

    /* the production case: both operands below p */
    for (r = 0; r < rounds; r++) {
        rnd_below(a, p, n);
        rnd_below(b, p, n);
        bin_check("add_mod < p", add_fn, add_mod_n, a, b, p, n);
        bin_check("sub_mod < p", sub_fn, sub_mod_n, a, b, p, n);
    }

    /* the whole domain: both operands anywhere below 2^(32n) */
    for (r = 0; r < rounds; r++) {
        rnd_vec(a, n);
        rnd_vec(b, n);
        bin_check("add_mod wide", add_fn, add_mod_n, a, b, p, n);
        bin_check("sub_mod wide", sub_fn, sub_mod_n, a, b, p, n);
    }

    /* near-boundary operands: a + b straddling p and 2^(32n) */
    for (r = 0; r < rounds / 2; r++) {
        rnd_vec(a, n); a[n-1] |= 0x80000000;
        rnd_vec(b, n); b[n-1] |= 0x80000000;
        bin_check("add_mod carry-out", add_fn, add_mod_n, a, b, p, n);
        bin_check("sub_mod carry-out", sub_fn, sub_mod_n, a, b, p, n);
    }

    /* mul_by_3_mod */
    for (i = 0; i < nedge; i++)
        un_check("mul_by_3_mod edge", m3_fn, mul_by_3_mod_n, edge[i], p, n);
    for (r = 0; r < rounds; r++) {
        rnd_below(a, p, n);
        un_check("mul_by_3_mod < p", m3_fn, mul_by_3_mod_n, a, p, n);
        rnd_vec(a, n);
        un_check("mul_by_3_mod wide", m3_fn, mul_by_3_mod_n, a, p, n);
    }

    /* lshift_mod, several counts */
    for (j = 0; j < sizeof(counts)/sizeof(counts[0]); j++) {
        for (i = 0; i < nedge; i++)
            ls_check(edge[i], counts[j], p, n, ls_fn);
        for (r = 0; r < rounds / 20; r++) {
            rnd_below(a, p, n);
            ls_check(a, counts[j], p, n, ls_fn);
            rnd_vec(a, n);
            ls_check(a, counts[j], p, n, ls_fn);
        }
    }

    /* cneg_mod, both flags */
    for (j = 0; j < 2; j++) {
        for (i = 0; i < nedge; i++)
            cn_check(edge[i], (bool_t)j, p, n, cn_fn);
        for (r = 0; r < rounds / 2; r++) {
            rnd_below(a, p, n);
            cn_check(a, (bool_t)j, p, n, cn_fn);
            rnd_vec(a, n);
            cn_check(a, (bool_t)j, p, n, cn_fn);
        }
    }
}

int main(int argc, char *argv[])
{
    unsigned long long rounds = argc > 1 ? strtoull(argv[1], NULL, 0) : 100000;

    if (neg_inv32(BLS_P[0]) != 0xfffcfffd || neg_inv32(BLS_R[0]) != 0xffffffff) {
        printf("n0 mismatch against blst's constants\n");
        return 1;
    }
    run("BLS12-381 p (mul_mont_lazy_384)", mul_mont_lazy_384, BLS_P, 12, rounds);
    run("BLS12-381 r (mul_mont_lazy_256)", mul_mont_lazy_256, BLS_R, 8, rounds);

    printf("%llu comparisons, %llu mismatches: %s\n", checked, failed,
           failed ? "FAIL" : "OK");

    run_addsub("BLS12-381 p (add_mod_unrolled_384 & co)", BLS_P, 12, rounds,
               add_mod_unrolled_384, sub_mod_unrolled_384,
               mul_by_3_mod_unrolled_384, lshift_mod_unrolled_384,
               cneg_mod_unrolled_384);
    run_addsub("BLS12-381 r (add_mod_unrolled_256 & co)", BLS_R, 8, rounds,
               add_mod_unrolled_256, sub_mod_unrolled_256,
               mul_by_3_mod_unrolled_256, lshift_mod_unrolled_256,
               cneg_mod_unrolled_256);

    printf("%llu add/sub-family comparisons (all bit-for-bit, all inputs "
           "below 2^(32n)), %llu mismatches: %s\n",
           ab_checked, ab_failed, ab_failed ? "FAIL" : "OK");

    return (failed || ab_failed) ? 1 : 0;
}
