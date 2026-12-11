# Changes in this fork (branch `wasm32-mont`)

This is a fork of [supranational/blst](https://github.com/supranational/blst)
on `master` at `de54cd4` (v0.3.17 plus three unreleased commits; the Rust
crate is 0.3.17). blst is licensed under the Apache License, Version 2.0 (see
`LICENSE`); this file is the notice of modification that licence asks for
(section 4(b)). Everything not listed here is upstream, unchanged.

## src/no_asm.h — lazy-carry Montgomery multiplication for 32-bit limbs

On targets without assembly and with 32-bit limbs — wasm32 above all —
`mul_mont_384`, `sqr_mont_384`, `mul_mont_sparse_256` and
`sqr_mont_sparse_256` were thin wrappers over one generic `mul_mont_n(...,
n)` with the limb count a run-time argument: a CIOS loop whose 32-bit carry
chain serialises every limb of every row. On a Chrome CPU profile of a
Halo2/KZG prover (BLS12-381, k = 13 and 15) that one function was 89–90 % of
the proof time, and `-O3 -funroll-loops` did not move it.

Under `#if LIMB_T_BITS == 32` the four functions now expand to unrolled
specialisations (`mul_mont_lazy_384`, n = 12, and `mul_mont_lazy_256`,
n = 8) that accumulate each row into 64-bit digits with no carry chain and
normalise depth-one (`lo32(own) + hi32(below)`), twice per row: once after
the `a * b_i` products and once after the `m * p` products (row 0 is peeled,
since it starts from an empty accumulator; fully unrolling the row loop as
well was measured slower in V8 and is not done). Two products
cannot share a 64-bit column, so the accumulation is split per row; the
overflow bound (a digit is at most 2^33 − 2, a digit plus one product is at
most 2^64 − 1) is written out above the code. The integer represented at
every row boundary is identical to CIOS's, so the Montgomery form and the
final branch-free conditional subtraction (`launder(mask)`, as upstream) are
unchanged and the output is bit-identical to `mul_mont_n` for every input
in blst's contract (and for every `a < 2^(32n) − p`; beyond that the
generic loop drops a carry and is not exact, the new code is).

The direct `mul_mont_n(..., NLIMBS(384))` calls in `mul_mont_384x` and
`sqr_n_mul_mont_383` go through `mul_mont_384` so they take the fast path
on 32-bit limbs. `mul_mont_n` itself is untouched and still serves every
other limb count and every 64-bit-limb build; assembly targets (x86_64,
aarch64) are not affected at all.

Constant time: no data-dependent branches or memory indices; the only
conditional is the masked select with a laundered mask, as before.

### Verification

`build/test_mont32.c` compiles the header natively with 32-bit limbs
(`clang -O2 -U__aarch64__ -U__x86_64__ -D__BLST_NO_ASM__ -I src
build/test_mont32.c`) and compares the specialisations against
`mul_mont_n` for BLS12-381's p (12 limbs) and r (8 limbs): 100 000 random
in-range products each, 25 000 with `a`'s top limb anywhere up to that of
`2^(32n) − p − 1` (the lower limbs free) and `b` anywhere below `2^(32n)`, 10 000 chained squarings, and the edge cases
0, 1, p−1, (p−1)², p, p+1, 2^(32n)−p−1, top-limb-set values and all-ones
in every pair and order, with the aliasing patterns callers use (ret == a,
ret == b, ret == a == b). 476 540 checks (452 504 bit-for-bit, the rest congruence checks past the
generic loop's exact domain), 0 mismatches. Under
`-fsanitize=unsigned-integer-overflow` no 64-bit addition in the new code
wraps; the reports it raises from `no_asm.h` are the intentional 32-bit
ones (`m = v0 * n0`, the borrow subtraction, `mask = carry - borrow`), the
same as in the generic loop (the test's own helpers wrap by design too).
`mul_mont_n` is marked `__attribute__((unused))` under 32-bit limbs on
GCC-compatible compilers, since nothing calls it there any more (clang does
not warn for an unused static function in a header; gcc does).

In the browser prover this was written for (Apple M3 Max, the machine idle
above 80 % before every run, 2026-09-04): `blst_fp_mul` went from 179.6 to
100.5 ns per dependent multiplication in Node 24 / V8 (median of 7; 94.1 ns
across four independent chains), a 2^13 MSM through blst's Pippenger from
447 to 253.3 ms, and a single-threaded k = 13 proof from 25 129 to 15 179 ms
in Node (median of 3) and from 24 950 to 14 781 ms in Chrome 152 (median of
3, s.d. 69); a k = 15 proof from 91 299 to 54 617 ms in Chrome. The proof
bytes are identical to the committed native goldens in every run. A CPU
profile of the Chrome worker afterwards puts the two specialisations at
82 % of the proof (72 % for n = 12, 10 % for n = 8), down from 90 % for
`mul_mont_n` before.

## src/no_asm.h — unrolled add/sub/cneg/lshift/mul_by_3 for 32-bit limbs

After the multiplication above, a Chrome CPU profile of a k = 13 proof
(2026-09-04) put the rest of the field arithmetic at about a tenth of the
proof: `sub_mod_384` 4.5 %, `add_mod_384` 1.6 %, `add_mod_256` 1.4 %,
`sub_mod_256` 0.9 %, `mul_by_3_mod_n` 0.7 %, `lshift_mod_384` 0.5 %,
`cneg_mod_384` 0.5 %. Each of those was the generic run-time-`n` loop
(`add_mod_n` and its four siblings): VLAs on the stack, and an intermediate
pass that stores through `ret`, which may alias `a`, `b` or `p`, so the pass
after it has to reload them.

Under `#if LIMB_T_BITS == 32` `add_mod_384/256`, `sub_mod_384/256`,
`mul_by_3_mod_384/256`, `lshift_mod_384/256` and `cneg_mod_384/256` now
expand to unrolled specialisations for n = 12 and n = 8
(`add_mod_unrolled_384` and friends). There is no lazy-carry trick to play
here — the carry chain is the operation — and the one structural
alternative, running the two chains of an addition independently (a + b in
one, a + b − p in another biased by 2^32 per limb so it stays unsigned,
selecting on the second chain's carry-out) was priced in Rust references
first (`add_fused` / `sub_fused` in a Rust reference implementation) and
came out slower in V8 than the plain unrolled
shape: 12.0 vs 10.3 ns per dependent addition, 9.2 vs 8.9 ns per
subtraction. It carries two bits per limb instead of one, and the two chains
do not overlap the way the plain shape's passes already pipeline. So the
specialisations keep the generic loops' three-pass (add) and two-pass (sub)
shape, and what they buy is structural: a constant trip count, so the limbs
live in wasm locals; fixed-size intermediates instead of VLAs; and `ret`
stored exactly once, at the end, so nothing is reloaded.

The arithmetic is the generic loops' step for step — the same chains in the
same order over the same 64-bit `limbx`, the same `mask = carry − borrow`
(including the carry = 1, borrow = 0 corner, where that mask is 1 and the
select is a per-limb mixture: reproduced, not repaired), the same laundered
select — so the output is bit-identical to the generic loop's for EVERY
input below 2^(32n), a stronger statement than the multiplication's, with
no domain caveat. Constant time as before: no data-dependent branches or
indices, the only conditional is the masked select with a laundered mask.

The direct `add_mod_n` / `sub_mod_n` calls in `mul_mont_384x` go through
`add_mod_384` / `sub_mod_384` so they take the same path.
`add_n_check_mod_n` / `sub_n_check_mod_n` keep the generic loops, as does
every other limb count and every 64-bit-limb build; assembly targets are not
affected. `mul_by_3_mod_n`, `lshift_mod_n` and `cneg_mod_n`, which nothing
calls under 32-bit limbs any more, are marked `__attribute__((unused))` on
GCC-compatible compilers as `mul_mont_n` is (upstream's `point.h` already
silences `-Wunused-function` for the rest of the translation unit, so this
is belt and braces; they stay as the references the test runs against).

### Verification

The second half of `build/test_mont32.c` (same compile line as above)
compares each specialisation against its generic loop for p (n = 12) and r
(n = 8), demanding bit-for-bit agreement for all inputs below 2^(32n): every
ordered pair of the edge cases 0, 1, p−1, p, p+1, 2^(32n)−p−1, a
top-limb-set value, all-ones and 2^(32n−1) + 2^(32(n−1)) − 1 (which carries
out when doubled); each edge against 500 random full-range and 500 random
reduced operands, both orders; `rounds` random pairs below p, `rounds` pairs
anywhere below 2^(32n), `rounds`/2 pairs with both top bits set (a + b
straddling 2^(32n)); the same for `mul_by_3_mod`; `lshift_mod` at counts 1,
2, 3, 7 and 64; `cneg_mod` with both flags; and for every call the aliasing
patterns callers use (ret == a, ret == b, ret == a == b). 6 017 584
comparisons, 0 mismatches at the default 100 000 rounds; 58 217 584, 0
mismatches at 1 000 000 (the multiplication half alongside: 476 540 and
4 436 540, 0 mismatches). Negative control: with `mask = carry` in place of
`carry − borrow` in `add_mod_unrolled` alone, the test reports 37 953
mismatches of 229 184 at 200 rounds and exits 1, so the comparison is live.
`-Wall -Wextra -Werror` clean with clang for wasm32, for a native
32-bit-limb build and for the 64-bit one.

### Measurements

Per operation, in the project's `web/node/fp-bench.mjs` (Node 24 / V8,
Apple M3 Max, the machine idle above 80 % before every run, median of 7;
dependent chain, then four independent chains), before → after:
`blst_fp_add` 13.8 → 12.1 ns (1.14x) and 10.7 → 8.9; `blst_fp_sub` 13.0 →
10.3 (1.26x) and 11.1 → 8.7; `blst_fr_add` 9.3 → 9.3 (1.00x) and 7.4 → 6.3;
`blst_fr_sub` 9.3 → 7.7 (1.21x) and 6.7 → 4.7. Nothing else moved:
`blst_fp_mul` 99.7 → 98.8 ns, the 2^13 MSM 249.9 → 244.8 ms.

The number that decides is the proof. A single-threaded k = 13 proof in
Node (`web/node/quotient-ab.mjs 3 24`, class-major, three runs per arm, the
two arms back to back on the same box, 2026-09-04): the fork at dfb5a33,
idle 91.9 %, median 14 776 ms (mean 14 791.3, min 14 773, max 14 825); with
this change, idle 93.5 %, median 14 365 (mean 14 364.0, min 14 332, max
14 395). That is −411 ms, 2.78 %, the two run sets disjoint by 378 ms —
about 6.5x the ~60 ms within-arm spread. Index-major 14 819 → 14 420.
Re-taken on the tree as committed (2026-09-05, idle 89.9 %): median 14 400
(mean 14 372.7, min 14 262, max 14 456), index-major 14 489 (mean 14 515.3,
14 460–14 597), still disjoint from the clean run set, by 317 ms. The proof
bytes matched the committed goldens in every run, and `web/node/gate.mjs`
passes on the module.

The per-operation figures understate the in-situ effect, and are reported
to explain the proof number, not to gate it: fp-bench reaches each
operation through a non-inlined FFI call from Rust into blst's C, while
blst's own hot paths (the point arithmetic under the MSM above all) have
these functions inlined into their callers, where what the unrolling
removes — the VLA set-up, the reload after the aliased store, the loop
overhead — is a larger share of the cost. A ~10 % profile share at
1.14–1.26x per operation predicts under 2 %; the proof gave 2.78 %.

## Measured and not carried

Two further changes were written, tested to the same standard, measured
and left out of this branch, so that a reader does not repeat them:

- **A dedicated 384-bit Montgomery squaring** on the same lazy digits,
  with the operand doubled as a multi-limb number so every product stays
  32×32→64 (89 square products instead of 144; the reduction half
  unchanged; bound invariant written out). Bit-identical to
  `mul_mont_lazy_384(a, a)` for every `a` below 2^384 (9 040 626
  comparisons, 0 mismatches). 1.11x per operation (`blst_fp_sqr` 98.0 →
  88.3 ns in Node 24 / V8) but inside the run-to-run spread on a whole
  proof where squarings are a fifth of the time (arms alternated without
  rebuilds: 14 588 / 14 600 ms against 14 421 / 14 603). The lazy scheme
  spends its time in the reduction half and the normalisation passes, not
  in the product count. Kept on the `wasm32-sqr-declined` branch of this
  repository with the numbers.
- **`-O3 -funroll-loops -finline-functions`** for the wasm32 C: no
  measurable change on the specialised code (14 518 ms against 14 435 /
  14 624 with the default flags), as there was none on the generic loops.

## bindings/rust

Unchanged. When the crate is built as a path dependency from this repository
layout (`blst = { path = ".../blst/bindings/rust" }`), `build.rs` finds the
C sources two directories up, so no copy of `src/` needs to live inside the
crate directory.
