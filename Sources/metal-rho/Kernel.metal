#include <metal_stdlib>
using namespace metal;

// Field element of F_p, p = 2^80 - 65, as three base-2^32 limbs (LSB
// first). The host oracle (MetalRhoCore.FE) still uses base-2^16 limbs;
// the host packs/unpacks at the GPU boundary. Metal has no 128-bit
// integer type, but a product of two 32-bit limbs fits in uint64, so
// fe_mul needs only nine limb products (see the hi/lo diagonal
// accumulation there).
struct FE {
    uint32_t c[3];
};

constant uint32_t P_LIMBS[3] = { 0xFFFFFFBFu, 0xFFFFFFFFu, 0x0000FFFFu };
constant uint32_t N_LIMBS[3] = { 0x0EF79BABu, 0xFFFFFE82u, 0x0000FFFFu };

FE fe_zero() { FE r; for (int i = 0; i < 3; i++) r.c[i] = 0; return r; }
FE fe_one()  { FE r = fe_zero(); r.c[0] = 1; return r; }
FE fe_from_u32(uint32_t v) { FE r = fe_zero(); r.c[0] = v; return r; }
FE fe_from_u64(uint64_t v) {
    FE r = fe_zero();
    r.c[0] = uint32_t(v & 0xFFFFFFFFu); r.c[1] = uint32_t(v >> 32);
    return r;
}

bool fe_is_zero(FE a) {
    for (int i = 0; i < 3; i++) if (a.c[i] != 0) return false;
    return true;
}
bool fe_eq(FE a, FE b) {
    for (int i = 0; i < 3; i++) if (a.c[i] != b.c[i]) return false;
    return true;
}
bool fe_ge_p(FE a) {
    if (a.c[2] != P_LIMBS[2]) return a.c[2] > P_LIMBS[2];
    if (a.c[1] != P_LIMBS[1]) return a.c[1] > P_LIMBS[1];
    return a.c[0] >= P_LIMBS[0];
}
FE fe_sub_p(FE a) {
    FE r;
    uint64_t v0 = uint64_t(a.c[0]) - uint64_t(P_LIMBS[0]);
    r.c[0] = uint32_t(v0);
    uint64_t v1 = uint64_t(a.c[1]) - uint64_t(P_LIMBS[1]) - (v0 >> 63);
    r.c[1] = uint32_t(v1);
    r.c[2] = uint32_t(uint64_t(a.c[2]) - uint64_t(P_LIMBS[2]) - (v1 >> 63));
    return r;
}

FE fe_add(FE a, FE b) {
    // Unrolled over the three limbs (no loop, no bounds checks).
    FE r;
    uint64_t v0 = uint64_t(a.c[0]) + uint64_t(b.c[0]);
    r.c[0] = uint32_t(v0);
    uint64_t v1 = uint64_t(a.c[1]) + uint64_t(b.c[1]) + (v0 >> 32);
    r.c[1] = uint32_t(v1);
    uint64_t v2 = uint64_t(a.c[2]) + uint64_t(b.c[2]) + (v1 >> 32);
    r.c[2] = uint32_t(v2);
    // Canonical inputs are < p, so the sum is < 2p and no carry out
    // of limb 2 occurs; one subtraction of p reduces it.
    (void)v2;
    if (fe_ge_p(r)) r = fe_sub_p(r);
    return r;
}

FE fe_sub(FE a, FE b) {
    // Unrolled over the three limbs (no loops, no bounds checks).
    FE r;
    uint64_t v0 = uint64_t(a.c[0]) - uint64_t(b.c[0]);
    r.c[0] = uint32_t(v0);
    uint64_t v1 = uint64_t(a.c[1]) - uint64_t(b.c[1]) - (v0 >> 63);
    r.c[1] = uint32_t(v1);
    uint64_t v2 = uint64_t(a.c[2]) - uint64_t(b.c[2]) - (v1 >> 63);
    r.c[2] = uint32_t(v2);
    if ((v2 >> 63) != 0) {
        // r == a - b + 2^96 (mod 2^96); want a - b + p, so add p
        // (propagating carries) and drop any carry out of limb 2
        // (that carry is 2^96 ≡ 0 here).
        uint64_t w0 = uint64_t(r.c[0]) + uint64_t(P_LIMBS[0]);
        r.c[0] = uint32_t(w0);
        uint64_t w1 = uint64_t(r.c[1]) + uint64_t(P_LIMBS[1]) + (w0 >> 32);
        r.c[1] = uint32_t(w1);
        r.c[2] = uint32_t(uint64_t(r.c[2]) + uint64_t(P_LIMBS[2]) + (w1 >> 32));
    }
    return r;
}

// Reduce a five-limb product (< 2^160, inputs reduced mod p) using
// 2^80 ≡ 65: split at 2^80, fold the high part twice, then subtract
// p once if needed. After the first fold the value is < 2^87 (the
// high part is < 2^80, times 65), so the second fold leaves a value
// < 2^80 + 2^29, which needs at most one subtraction of p.
FE fe_reduce5(uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t t4) {
    // Unrolled over the three limbs with scalar locals (no arrays,
    // no loops): this runs once per fe_mul/fe_sq, so the loop form
    // left every reduction doing dynamic-GEP local-memory traffic.
    // Split at 2^80: limb 2 straddles the boundary and limb 3
    // contributes its low half to high limb 0, etc.
    uint32_t low0 = t0;
    uint32_t low1 = t1;
    uint32_t low2 = t2 & 0xFFFFu;
    uint32_t hi0 = (t2 >> 16) | ((t3 & 0xFFFFu) << 16);
    uint32_t hi1 = (t3 >> 16) | ((t4 & 0xFFFFu) << 16);
    uint32_t hi2 = t4 >> 16;
    uint64_t v0 = uint64_t(low0) + 65ull * uint64_t(hi0);
    uint32_t u0 = uint32_t(v0);
    uint64_t v1 = uint64_t(low1) + 65ull * uint64_t(hi1) + (v0 >> 32);
    uint32_t u1 = uint32_t(v1);
    uint64_t v2 = uint64_t(low2) + 65ull * uint64_t(hi2) + (v1 >> 32);
    uint32_t u2 = uint32_t(v2);
    uint32_t carry = uint32_t(v2 >> 32); // <= 65
    uint32_t high2 = (u2 >> 16) + (carry << 16);
    FE r;
    r.c[0] = u0;
    r.c[1] = u1;
    r.c[2] = u2 & 0xFFFFu;
    // 2^80 * high2 ≡ 65 * high2 as a plain small integer: add it
    // starting at limb 0, then reduce mod p (at most a couple of
    // subtractions, since the sum is < 2^80 + 2^23).
    uint64_t add = 65ull * uint64_t(high2);
    uint64_t w0 = uint64_t(r.c[0]) + add;
    r.c[0] = uint32_t(w0);
    uint64_t w1 = uint64_t(r.c[1]) + (w0 >> 32);
    r.c[1] = uint32_t(w1);
    r.c[2] = uint32_t(uint64_t(r.c[2]) + (w1 >> 32));
    // r < 2^80 + 2^28 here, so one subtraction of p (leaving a
    // value < 2^28 + 65 < p) always suffices.
    if (fe_ge_p(r)) r = fe_sub_p(r);
    return r;
}

FE fe_mul(FE a, FE b) {
    // Fully unrolled: nine limb products, then the five diagonal
    // accumulations and carry propagation written out (no loops, no
    // bounds checks, no array indexing). The compiler does not unroll
    // the loop form of this, leaving a single `mul` inside nested
    // loops with runtime bounds checks and stack spills; written out,
    // the nine products are explicit and the function inlines.
    // Diagonals are accumulated by hi/lo split (see below); inputs
    // are reduced, so c[2] < 2^16 and the final diagonal cannot
    // carry out of limb 4.
    uint64_t p00 = uint64_t(a.c[0]) * uint64_t(b.c[0]);
    uint64_t p01 = uint64_t(a.c[0]) * uint64_t(b.c[1]);
    uint64_t p02 = uint64_t(a.c[0]) * uint64_t(b.c[2]);
    uint64_t p10 = uint64_t(a.c[1]) * uint64_t(b.c[0]);
    uint64_t p11 = uint64_t(a.c[1]) * uint64_t(b.c[1]);
    uint64_t p12 = uint64_t(a.c[1]) * uint64_t(b.c[2]);
    uint64_t p20 = uint64_t(a.c[2]) * uint64_t(b.c[0]);
    uint64_t p21 = uint64_t(a.c[2]) * uint64_t(b.c[1]);
    uint64_t p22 = uint64_t(a.c[2]) * uint64_t(b.c[2]);
    // Diagonal accumulation via hi/lo split: each diagonal D_k is
    // kept as hi_k * 2^32 + lo_k, summing the low and high halves
    // of the products separately. Each sum fits in a uint64 (at
    // most three 32-bit halves), so no overflow counting or
    // comparisons are needed. Carry propagation then folds the
    // hi parts into the next limb exactly as before.
    uint64_t lo0 = p00 & 0xFFFFFFFFull;
    uint64_t hi0 = p00 >> 32;
    uint64_t lo1 = (p01 & 0xFFFFFFFFull) + (p10 & 0xFFFFFFFFull);
    uint64_t hi1 = (p01 >> 32) + (p10 >> 32);
    uint64_t lo2 = (p11 & 0xFFFFFFFFull) + (p02 & 0xFFFFFFFFull)
                 + (p20 & 0xFFFFFFFFull);
    uint64_t hi2 = (p11 >> 32) + (p02 >> 32) + (p20 >> 32);
    uint64_t lo3 = (p12 & 0xFFFFFFFFull) + (p21 & 0xFFFFFFFFull);
    uint64_t hi3 = (p12 >> 32) + (p21 >> 32);
    uint64_t lo4 = p22 & 0xFFFFFFFFull;
    uint64_t s0 = lo0;
    uint64_t carry = hi0 + (s0 >> 32);
    uint64_t s1 = lo1 + carry;
    carry = hi1 + (s1 >> 32);
    uint64_t s2 = lo2 + carry;
    carry = hi2 + (s2 >> 32);
    uint64_t s3 = lo3 + carry;
    carry = hi3 + (s3 >> 32);
    // The final carry (hi4 + (s4 >> 32)) is 0: the product is
    // < 2^160, so it fits in the five limbs exactly.
    uint64_t s4 = lo4 + carry;
    return fe_reduce5(uint32_t(s0), uint32_t(s1), uint32_t(s2),
                      uint32_t(s3), uint32_t(s4));
}

// Double a reduced element. 2a < 2p, so one subtraction of p
// suffices to reduce.
FE fe_double(FE a) {
    FE r;
    uint64_t v0 = uint64_t(a.c[0]) * 2u;
    r.c[0] = uint32_t(v0);
    uint64_t v1 = uint64_t(a.c[1]) * 2u + (v0 >> 32);
    r.c[1] = uint32_t(v1);
    uint64_t v2 = uint64_t(a.c[2]) * 2u + (v1 >> 32);
    r.c[2] = uint32_t(v2);
    // 2a < 2p, so one subtraction of p suffices to reduce.
    if (fe_ge_p(r)) r = fe_sub_p(r);
    return r;
}

FE fe_mul_small(FE a, uint32_t k) {
    // Every call site uses k in {2, 3, 4, 8} on a reduced input, so
    // build those from doubling (each step reduced, hence a single
    // subtraction suffices) instead of a general multiply.
    switch (k) {
    case 1: return a;
    case 2: return fe_double(a);
    case 3: return fe_add(a, fe_double(a));
    case 4: return fe_double(fe_double(a));
    case 8: return fe_double(fe_double(fe_double(a)));
    }
    FE r;
    uint64_t v0 = uint64_t(a.c[0]) * uint64_t(k);
    r.c[0] = uint32_t(v0);
    uint64_t v1 = uint64_t(a.c[1]) * uint64_t(k) + (v0 >> 32);
    r.c[1] = uint32_t(v1);
    uint64_t v2 = uint64_t(a.c[2]) * uint64_t(k) + (v1 >> 32);
    r.c[2] = uint32_t(v2);
    uint64_t carry = v2 >> 32;
    // carry * 2^96 ≡ carry * 65 * 2^16 (only reached for k <= 8, so
    // carry <= 8 and the fold is a single small addition).
    if (carry != 0) {
        FE addend = fe_from_u64(carry * 65ull * 65536ull);
        r = fe_add(r, addend);
    }
    while (fe_ge_p(r)) r = fe_sub_p(r);
    return r;
}

// Square with only the six distinct limb products (p02 etc. appear
// twice by symmetry), instead of fe_mul's nine. Same hi/lo diagonal
// accumulation and reduction as fe_mul.
FE fe_sq(FE a) {
    uint64_t p00 = uint64_t(a.c[0]) * uint64_t(a.c[0]);
    uint64_t p01 = uint64_t(a.c[0]) * uint64_t(a.c[1]);
    uint64_t p02 = uint64_t(a.c[0]) * uint64_t(a.c[2]);
    uint64_t p11 = uint64_t(a.c[1]) * uint64_t(a.c[1]);
    uint64_t p12 = uint64_t(a.c[1]) * uint64_t(a.c[2]);
    uint64_t p22 = uint64_t(a.c[2]) * uint64_t(a.c[2]);
    // Hi/lo diagonal accumulation as in fe_mul: D1 = 2*p01 and
    // D2 = p11 + 2*p02 split the low/high halves first, then carry
    // propagation folds the high halves into the next limb.
    uint64_t lo0 = p00 & 0xFFFFFFFFull;
    uint64_t hi0 = p00 >> 32;
    uint64_t lo1 = 2 * (p01 & 0xFFFFFFFFull);
    uint64_t hi1 = 2 * (p01 >> 32);
    uint64_t lo2 = (p11 & 0xFFFFFFFFull) + 2 * (p02 & 0xFFFFFFFFull);
    uint64_t hi2 = (p11 >> 32) + 2 * (p02 >> 32);
    uint64_t lo3 = 2 * (p12 & 0xFFFFFFFFull);
    uint64_t hi3 = 2 * (p12 >> 32);
    uint64_t lo4 = p22 & 0xFFFFFFFFull;
    uint64_t s0 = lo0;
    uint64_t carry = hi0 + (s0 >> 32);
    uint64_t s1 = lo1 + carry;
    carry = hi1 + (s1 >> 32);
    uint64_t s2 = lo2 + carry;
    carry = hi2 + (s2 >> 32);
    uint64_t s3 = lo3 + carry;
    carry = hi3 + (s3 >> 32);
    // The final carry is 0: the square is < 2^160.
    uint64_t s4 = lo4 + carry;
    return fe_reduce5(uint32_t(s0), uint32_t(s1), uint32_t(s2),
                      uint32_t(s3), uint32_t(s4));
}

// The w-bit window of `exp` starting at bit `bitPos` (LSB = bit 0).
uint32_t exp_window(FE exp, int bitPos) {
    int limb = bitPos / 32;
    int shift = bitPos % 32;
    uint32_t v = exp.c[limb] >> shift;
    if (shift + 4 > 32 && limb + 1 < 3) v |= exp.c[limb + 1] << (32 - shift);
    return v & 0xFu;
}

// Windowed exponentiation with window size 4, for 80-bit exponents.
// Precomputes base^1..base^15 in a 16-entry table (14 muls), then
// consumes the exponent in 20 nibbles: 76 squarings + 19 window
// muls, 109 muls total vs. 174 for square-and-multiply over 96
// bits. Larger windows lose: building the table costs 2^w - 1
// muls, which outweighs the saved window muls past w = 4.
FE fe_pow_windowed(FE base, FE exp) {
    FE table[15]; // table[i] = base^(i+1)
    table[0] = base;
    for (int i = 1; i < 15; i++) table[i] = fe_mul(table[i - 1], base);
    uint32_t top = exp_window(exp, 76);
    FE result = (top == 0) ? fe_one() : table[top - 1];
    for (int bitPos = 72; bitPos >= 0; bitPos -= 4) {
        for (int s = 0; s < 4; s++) result = fe_sq(result);
        uint32_t v = exp_window(exp, bitPos);
        if (v != 0) result = fe_mul(result, table[v - 1]);
    }
    return result;
}

FE fe_inv(FE a) {
    FE exp; // p - 2 = 2^80 - 67
    exp.c[0] = 0xFFFFFFBDu; exp.c[1] = 0xFFFFFFFFu; exp.c[2] = 0x0000FFFFu;
    return fe_pow_windowed(a, exp);
}

// ---- mod-n coefficient arithmetic (add 1 / double only) ----
bool mn_ge_n(FE a) {
    if (a.c[2] != N_LIMBS[2]) return a.c[2] > N_LIMBS[2];
    if (a.c[1] != N_LIMBS[1]) return a.c[1] > N_LIMBS[1];
    return a.c[0] >= N_LIMBS[0];
}
FE mn_sub_n(FE a) {
    FE r;
    uint64_t v0 = uint64_t(a.c[0]) - uint64_t(N_LIMBS[0]);
    r.c[0] = uint32_t(v0);
    uint64_t v1 = uint64_t(a.c[1]) - uint64_t(N_LIMBS[1]) - (v0 >> 63);
    r.c[1] = uint32_t(v1);
    r.c[2] = uint32_t(uint64_t(a.c[2]) - uint64_t(N_LIMBS[2]) - (v1 >> 63));
    return r;
}
FE mn_add_one(FE a) {
    FE r;
    uint64_t v0 = uint64_t(a.c[0]) + 1u;
    r.c[0] = uint32_t(v0);
    uint64_t v1 = uint64_t(a.c[1]) + (v0 >> 32);
    r.c[1] = uint32_t(v1);
    uint64_t v2 = uint64_t(a.c[2]) + (v1 >> 32);
    r.c[2] = uint32_t(v2);
    if ((v2 >> 32) != 0 || mn_ge_n(r)) r = mn_sub_n(r);
    return r;
}
FE mn_double(FE a) {
    FE r;
    uint64_t v0 = uint64_t(a.c[0]) * 2u;
    r.c[0] = uint32_t(v0);
    uint64_t v1 = uint64_t(a.c[1]) * 2u + (v0 >> 32);
    r.c[1] = uint32_t(v1);
    uint64_t v2 = uint64_t(a.c[2]) * 2u + (v1 >> 32);
    r.c[2] = uint32_t(v2);
    if ((v2 >> 32) != 0 || mn_ge_n(r)) r = mn_sub_n(r);
    return r;
}

// ---- Jacobian points, curve y^2 = x^3 - 3x + 5 ----
struct JPoint { FE X, Y, Z; };

JPoint j_identity() { JPoint r; r.X = fe_zero(); r.Y = fe_zero(); r.Z = fe_zero(); return r; }
bool j_is_inf(JPoint p) { return fe_is_zero(p.Z); }

JPoint j_double(JPoint p) {
    if (j_is_inf(p) || fe_is_zero(p.Y)) return j_identity();
    FE delta = fe_sq(p.Z);
    FE gamma = fe_sq(p.Y);
    FE beta = fe_mul(p.X, gamma);
    // alpha = 3*X^2 + a*Z^4 with a = -3, factored to one small
    // multiply instead of two.
    FE alpha = fe_mul_small(fe_sub(fe_sq(p.X), fe_sq(delta)), 3);
    FE x3 = fe_sub(fe_sq(alpha), fe_mul_small(beta, 8));
    FE y3 = fe_sub(fe_mul(alpha, fe_sub(fe_mul_small(beta, 4), x3)),
                   fe_mul_small(fe_sq(gamma), 8));
    return JPoint{ x3, y3, fe_mul_small(fe_mul(p.Y, p.Z), 2) };
}

JPoint j_add(JPoint p, JPoint q) {
    if (j_is_inf(p)) return q;
    if (j_is_inf(q)) return p;
    FE z1z1 = fe_sq(p.Z);
    FE z2z2 = fe_sq(q.Z);
    FE u1 = fe_mul(p.X, z2z2);
    FE u2 = fe_mul(q.X, z1z1);
    FE s1 = fe_mul(fe_mul(p.Y, q.Z), z2z2);
    FE s2 = fe_mul(fe_mul(q.Y, p.Z), z1z1);
    if (fe_eq(u1, u2)) {
        if (!fe_eq(s1, s2)) return j_identity();
        return j_double(p);
    }
    FE h = fe_sub(u2, u1);
    FE i = fe_sq(fe_mul_small(h, 2));
    FE j = fe_mul(h, i);
    FE r = fe_mul_small(fe_sub(s2, s1), 2);
    FE v = fe_mul(u1, i);
    FE x3 = fe_sub(fe_sub(fe_sq(r), j), fe_mul_small(v, 2));
    FE y3 = fe_sub(fe_mul(r, fe_sub(v, x3)), fe_mul_small(fe_mul(s1, j), 2));
    FE z3 = fe_mul_small(fe_mul(fe_mul(p.Z, q.Z), h), 2);
    return JPoint{ x3, y3, z3 };
}

JPoint j_from_affine(FE x, FE y) { return JPoint{ x, y, fe_one() }; }

/// Add an affine point (Z = 1), specialized from j_add with Z2 = 1:
/// u1 = X1, u2 = X2*Z1^2, s1 = Y1, s2 = Y2*Z1^3, z3 = 2*Z1*H.
/// 11 field muls vs. 16 for the generic addition.
JPoint j_add_affine(JPoint p, FE qx, FE qy) {
    if (j_is_inf(p)) return j_from_affine(qx, qy);
    FE z1z1 = fe_sq(p.Z);
    FE u1 = p.X;
    FE u2 = fe_mul(qx, z1z1);
    FE s1 = p.Y;
    FE s2 = fe_mul(fe_mul(qy, p.Z), z1z1);
    if (fe_eq(u1, u2)) {
        if (!fe_eq(s1, s2)) return j_identity();
        return j_double(p);
    }
    FE h = fe_sub(u2, u1);
    FE i = fe_sq(fe_mul_small(h, 2));
    FE j = fe_mul(h, i);
    FE r = fe_mul_small(fe_sub(s2, s1), 2);
    FE v = fe_mul(u1, i);
    FE x3 = fe_sub(fe_sub(fe_sq(r), j), fe_mul_small(v, 2));
    FE y3 = fe_sub(fe_mul(r, fe_sub(v, x3)), fe_mul_small(fe_mul(s1, j), 2));
    FE z3 = fe_mul_small(fe_mul(p.Z, h), 2);
    return JPoint{ x3, y3, z3 };
}

FE affine_x(JPoint p) {
    FE zinv = fe_inv(p.Z);
    return fe_mul(p.X, fe_sq(zinv));
}

// Double-and-add over a UInt64 scalar.
JPoint scalar_mul_u64(uint64_t k, JPoint p) {
    JPoint result = j_identity();
    for (int bit = 63; bit >= 0; bit--) {
        result = j_double(result);
        if (((k >> bit) & 1u) != 0) result = j_add(result, p);
    }
    return result;
}

JPoint make_start(uint64_t s, JPoint g, JPoint target) {
    return j_add(scalar_mul_u64(s, g), scalar_mul_u64(s, target));
}

// SplitMix64: deterministic restart seeds per (seed, thread, segment).
struct SMResult { uint64_t next; uint64_t value; };
SMResult splitmix64(uint64_t state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return SMResult{ state, z ^ (z >> 31) };
}

struct RestartResult { JPoint p; FE a, b; uint32_t seg; };
RestartResult make_restart(uint64_t seed, uint index, uint32_t seg,
                           FE gx, FE gy, FE qx, FE qy) {
    uint64_t state = seed ^ (uint64_t(index + 1) * 0x9E3779B97F4A7C15ull)
                     ^ (uint64_t(seg + 1) * 0xD1B54A32D192ED03ull);
    uint64_t s = splitmix64(state).value;
    if (s == 0) s = 1;
    return RestartResult{ make_start(s, j_from_affine(gx, gy),
                                     j_from_affine(qx, qy)),
                          fe_from_u64(s), fe_from_u64(s), seg + 1 };
}

// ---- test kernels ----

kernel void test_field_mul(device const uint32_t* inA [[buffer(0)]],
                           device const uint32_t* inB [[buffer(1)]],
                           device uint32_t* out [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    FE a, b;
    for (int i = 0; i < 3; i++) { a.c[i] = inA[gid * 3 + i]; b.c[i] = inB[gid * 3 + i]; }
    FE r = fe_mul(a, b);
    for (int i = 0; i < 3; i++) out[gid * 3 + i] = r.c[i];
}

kernel void test_field_inv(device const uint32_t* inA [[buffer(0)]],
                           device uint32_t* out [[buffer(1)]],
                           uint gid [[thread_position_in_grid]]) {
    FE a;
    for (int i = 0; i < 3; i++) a.c[i] = inA[gid * 3 + i];
    FE r = fe_inv(a);
    for (int i = 0; i < 3; i++) out[gid * 3 + i] = r.c[i];
}

kernel void test_scalar_mul(device const uint64_t* scalars [[buffer(0)]],
                            device const uint32_t* point [[buffer(1)]],
                            device uint32_t* out [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    FE x, y;
    for (int i = 0; i < 3; i++) { x.c[i] = point[i]; y.c[i] = point[3 + i]; }
    JPoint r = scalar_mul_u64(scalars[gid], j_from_affine(x, y));
    FE zinv = fe_inv(r.Z);
    FE zinv2 = fe_sq(zinv);
    FE ax = fe_mul(r.X, zinv2);
    FE ay = fe_mul(r.Y, fe_mul(zinv2, zinv));
    for (int i = 0; i < 3; i++) { out[gid * 6 + i] = ax.c[i]; out[gid * 6 + 3 + i] = ay.c[i]; }
}

// Input per thread: Jacobian p (3 FE = 9 uint32) at buffer 0, affine q
// (2 FE = 6 uint32) at buffer 1. Output: affine x (3), y (3), and an
// infinity flag at buffer 2 (7 uint32).
kernel void test_add_affine(device const uint32_t* pin [[buffer(0)]],
                            device const uint32_t* qin [[buffer(1)]],
                            device uint32_t* out [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    FE px, py, pz, qx, qy;
    for (int i = 0; i < 3; i++) {
        px.c[i] = pin[gid * 9 + i];
        py.c[i] = pin[gid * 9 + 3 + i];
        pz.c[i] = pin[gid * 9 + 6 + i];
        qx.c[i] = qin[gid * 6 + i];
        qy.c[i] = qin[gid * 6 + 3 + i];
    }
    JPoint r = j_add_affine(JPoint{ px, py, pz }, qx, qy);
    if (j_is_inf(r)) {
        for (int i = 0; i < 6; i++) out[gid * 7 + i] = 0;
        out[gid * 7 + 6] = 1;
        return;
    }
    FE zinv = fe_inv(r.Z);
    FE zinv2 = fe_sq(zinv);
    FE ax = fe_mul(r.X, zinv2);
    FE ay = fe_mul(r.Y, fe_mul(zinv2, zinv));
    for (int i = 0; i < 3; i++) {
        out[gid * 7 + i] = ax.c[i];
        out[gid * 7 + 3 + i] = ay.c[i];
    }
    out[gid * 7 + 6] = 0;
}

// ---- rho walk ----

struct WalkState {
    FE X, Y, Z;   // Jacobian point
    FE a, b;      // representation P = a*G + b*Q (mod n)
    uint32_t seg; // restart counter
};

struct DPEntry {
    FE x, y;      // affine distinguished point
    FE a, b;      // its representation
};

kernel void init_walks(device WalkState* states [[buffer(0)]],
                       device const uint32_t* gLimbs [[buffer(1)]],
                       device const uint32_t* qLimbs [[buffer(2)]],
                       constant uint64_t& seed [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    FE gx, gy, qx, qy;
    for (int i = 0; i < 3; i++) {
        gx.c[i] = gLimbs[i]; gy.c[i] = gLimbs[3 + i];
        qx.c[i] = qLimbs[i]; qy.c[i] = qLimbs[3 + i];
    }
    uint64_t state = seed ^ (uint64_t(gid + 1) * 0x9E3779B97F4A7C15ull);
    uint64_t s = splitmix64(state).value;
    if (s == 0) s = 1;
    JPoint start = make_start(s, j_from_affine(gx, gy), j_from_affine(qx, qy));
    states[gid].X = start.X;
    states[gid].Y = start.Y;
    states[gid].Z = start.Z;
    states[gid].a = fe_from_u64(s);
    states[gid].b = fe_from_u64(s);
    states[gid].seg = 0;
}

bool is_distinguished(FE x, uint32_t k) {
    // True iff x < 2^(80-k): the top k bits are zero.
    uint32_t remaining = 80 - k;
    for (int i = 2; i >= 0; i--) {
        int base = i * 32;
        if (base >= int(remaining)) {
            if (x.c[i] != 0) return false;
        } else if (base + 32 > int(remaining)) {
            uint32_t mask = (1u << (remaining - uint32_t(base))) - 1u;
            if ((x.c[i] & ~mask) != 0) return false;
        }
    }
    return true;
}

// One hundred twenty-eight walks per thread: each step batch-inverts the
// one hundred twenty-eight
// Z values with Montgomery's trick (prefix/suffix products, one
// fe_inv of the product), instead of one fe_inv per walk. No
// threadgroup barriers are needed -- the batch is entirely within
// one thread.
kernel void walk(device WalkState* states [[buffer(0)]],
                 device const uint32_t* gLimbs [[buffer(1)]],
                 device const uint32_t* qLimbs [[buffer(2)]],
                 device DPEntry* staging [[buffer(3)]],
                 device atomic_uint* counter [[buffer(4)]],
                 constant uint64_t& seed [[buffer(5)]],
                 constant uint32_t& stepsPerLaunch [[buffer(6)]],
                 constant uint32_t& kBits [[buffer(7)]],
                 constant uint32_t& stagingCapacity [[buffer(8)]],
                 uint gid [[thread_position_in_grid]]) {
    FE gx, gy, qx, qy;
    for (int i = 0; i < 3; i++) {
        gx.c[i] = gLimbs[i]; gy.c[i] = gLimbs[3 + i];
        qx.c[i] = qLimbs[i]; qy.c[i] = qLimbs[3 + i];
    }
    const uint base = gid * 128;
    JPoint cur[128];
    FE a[128], b[128];
    uint32_t seg[128];
    for (uint i = 0; i < 128; i++) {
        cur[i] = JPoint{ states[base + i].X, states[base + i].Y, states[base + i].Z };
        a[i] = states[base + i].a;
        b[i] = states[base + i].b;
        seg[i] = states[base + i].seg;
    }

    for (uint32_t step = 0; step < stepsPerLaunch; step++) {
        // Restart infinities first so every Z below is nonzero.
        for (uint i = 0; i < 128; i++) {
            while (j_is_inf(cur[i])) {
                RestartResult r = make_restart(seed, base + i, seg[i], gx, gy, qx, qy);
                cur[i] = r.p; a[i] = r.a; b[i] = r.b; seg[i] = r.seg;
            }
        }
        // Montgomery batch inversion of the one hundred twenty-eight Z values, with
        // a prefix-only scan: build pref[] forward, then walk
        // backward carrying the running suffix product, converting
        // and stepping each walk as its inverse comes out. Same
        // 2*128 - 2 muls as prefix+suffix arrays, but only pref[]
        // (plus scalars) stays live.
        FE pref[128];
        pref[0] = cur[0].Z;
        for (uint i = 1; i < 128; i++) pref[i] = fe_mul(pref[i - 1], cur[i].Z);
        FE invTotal = fe_inv(pref[127]);
        FE suff = fe_one(); // product of Z[i+1..127] for the current i
        for (int i = 127; i >= 0; i--) {
            FE prefEx = (i == 0) ? fe_one() : pref[i - 1];
            FE zinv = fe_mul(fe_mul(invTotal, prefEx), suff);
            FE zinv2 = fe_sq(zinv);
            FE x = fe_mul(cur[i].X, zinv2);
            FE zi = cur[i].Z; // batch Z, before any restart below
            if (is_distinguished(x, kBits)) {
                uint32_t idx = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
                if (idx < stagingCapacity) {
                    staging[idx].x = x;
                    staging[idx].y = fe_mul(cur[i].Y, fe_mul(zinv2, zinv));
                    staging[idx].a = a[i];
                    staging[idx].b = b[i];
                }
                RestartResult r = make_restart(seed, base + i, seg[i], gx, gy, qx, qy);
                cur[i] = r.p; a[i] = r.a; b[i] = r.b; seg[i] = r.seg;
            } else {
                uint32_t mod3 = 0;
                for (int j = 0; j < 3; j++) mod3 = (mod3 + (x.c[j] % 3u)) % 3u;
                if (mod3 == 0) {
                    cur[i] = j_add_affine(cur[i], gx, gy);
                    a[i] = mn_add_one(a[i]);
                } else if (mod3 == 1) {
                    cur[i] = j_add_affine(cur[i], qx, qy);
                    b[i] = mn_add_one(b[i]);
                } else {
                    cur[i] = j_double(cur[i]);
                    a[i] = mn_double(a[i]);
                    b[i] = mn_double(b[i]);
                }
            }
            suff = fe_mul(suff, zi);
        }
    }
    for (uint i = 0; i < 128; i++) {
        states[base + i].X = cur[i].X;
        states[base + i].Y = cur[i].Y;
        states[base + i].Z = cur[i].Z;
        states[base + i].a = a[i];
        states[base + i].b = b[i];
        states[base + i].seg = seg[i];
    }
}
