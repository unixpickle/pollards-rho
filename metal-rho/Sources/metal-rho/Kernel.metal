#include <metal_stdlib>
using namespace metal;

// Field element of F_p, p = 2^80 - 65, as five base-2^16 limbs (LSB first).
// Mirrors MetalRhoCore.FE exactly; Metal has no 128-bit integer type.
struct FE {
    uint32_t c[5];
};

constant uint32_t P_LIMBS[5] = { 0xFFBFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu };
constant uint32_t N_LIMBS[5] = { 0x9BABu, 0x0EF7u, 0xFE82u, 0xFFFFu, 0xFFFFu };

FE fe_zero() { FE r; for (int i = 0; i < 5; i++) r.c[i] = 0; return r; }
FE fe_one()  { FE r = fe_zero(); r.c[0] = 1; return r; }
FE fe_from_u32(uint32_t v) { FE r = fe_zero(); r.c[0] = v & 0xFFFFu; r.c[1] = (v >> 16) & 0xFFFFu; return r; }
FE fe_from_u64(uint64_t v) {
    FE r = fe_zero();
    r.c[0] = uint32_t(v & 0xFFFFu); r.c[1] = uint32_t((v >> 16) & 0xFFFFu);
    r.c[2] = uint32_t((v >> 32) & 0xFFFFu); r.c[3] = uint32_t((v >> 48) & 0xFFFFu);
    return r;
}

bool fe_is_zero(FE a) {
    for (int i = 0; i < 5; i++) if (a.c[i] != 0) return false;
    return true;
}
bool fe_eq(FE a, FE b) {
    for (int i = 0; i < 5; i++) if (a.c[i] != b.c[i]) return false;
    return true;
}
bool fe_ge_p(FE a) {
    for (int i = 4; i >= 0; i--) {
        if (a.c[i] != P_LIMBS[i]) return a.c[i] > P_LIMBS[i];
    }
    return true;
}
FE fe_sub_p(FE a) {
    FE r = a; uint64_t borrow = 0;
    for (int i = 0; i < 5; i++) {
        uint64_t v = uint64_t(r.c[i]) - uint64_t(P_LIMBS[i]) - borrow;
        r.c[i] = uint32_t(v & 0xFFFFu);
        borrow = v >> 63;
    }
    return r;
}

FE fe_add(FE a, FE b) {
    FE r; uint64_t carry = 0;
    for (int i = 0; i < 5; i++) {
        uint64_t v = uint64_t(a.c[i]) + uint64_t(b.c[i]) + carry;
        r.c[i] = uint32_t(v & 0xFFFFu);
        carry = v >> 16;
    }
    if (carry != 0) {
        // Carry out of the top limb is carry * 2^80 ≡ carry * 65.
        uint64_t small = carry * 65u;
        uint64_t c2 = small;
        for (int i = 0; i < 5; i++) {
            uint64_t v = uint64_t(r.c[i]) + c2;
            r.c[i] = uint32_t(v & 0xFFFFu);
            c2 = v >> 16;
        }
        if (c2 != 0) {
            uint64_t c3 = 65u;
            for (int i = 0; i < 5; i++) {
                uint64_t v = uint64_t(r.c[i]) + c3;
                r.c[i] = uint32_t(v & 0xFFFFu);
                c3 = v >> 16;
            }
        }
    }
    while (fe_ge_p(r)) r = fe_sub_p(r);
    return r;
}

FE fe_sub(FE a, FE b) {
    FE r; uint64_t borrow = 0;
    for (int i = 0; i < 5; i++) {
        uint64_t v = uint64_t(a.c[i]) - uint64_t(b.c[i]) - borrow;
        r.c[i] = uint32_t(v & 0xFFFFu);
        borrow = v >> 63;
    }
    if (borrow != 0) {
        // r == a - b + 2^80; want a - b + p == r - 65 (r >= 66 always).
        uint64_t sub65 = 65u;
        for (int i = 0; i < 5; i++) {
            uint64_t v = uint64_t(r.c[i]) - sub65;
            r.c[i] = uint32_t(v & 0xFFFFu);
            sub65 = v >> 63;
        }
    }
    return r;
}

FE fe_reduce10(uint32_t inLimbs[10]) {
    uint32_t limbs[10];
    for (int i = 0; i < 10; i++) limbs[i] = inLimbs[i];
    for (int fold = 0; fold < 4; fold++) {
        bool highZero = true;
        for (int i = 5; i < 10; i++) if (limbs[i] != 0) highZero = false;
        if (highZero) break;
        uint32_t high65[5]; uint64_t carry = 0;
        for (int i = 0; i < 5; i++) {
            uint64_t v = uint64_t(limbs[5 + i]) * 65u + carry;
            high65[i] = uint32_t(v & 0xFFFFu);
            carry = v >> 16;
        }
        // Overflow of 65*high (up to 65) is carry * 2^80: fold next pass.
        uint64_t highCarry = carry;
        uint32_t out[5]; carry = 0;
        for (int i = 0; i < 5; i++) {
            uint64_t v = uint64_t(limbs[i]) + uint64_t(high65[i]) + carry;
            out[i] = uint32_t(v & 0xFFFFu);
            carry = v >> 16;
        }
        for (int i = 0; i < 5; i++) limbs[i] = out[i];
        limbs[5] = uint32_t((carry + highCarry) & 0xFFFFu);
        limbs[6] = limbs[7] = limbs[8] = limbs[9] = 0;
    }
    FE r;
    for (int i = 0; i < 5; i++) r.c[i] = limbs[i];
    while (fe_ge_p(r)) r = fe_sub_p(r);
    return r;
}

FE fe_mul(FE a, FE b) {
    uint64_t t[10];
    for (int i = 0; i < 10; i++) t[i] = 0;
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 5; j++)
            t[i + j] += uint64_t(a.c[i]) * uint64_t(b.c[j]);
    uint32_t r[10]; uint64_t carry = 0;
    for (int i = 0; i < 10; i++) {
        uint64_t v = t[i] + carry;
        r[i] = uint32_t(v & 0xFFFFu);
        carry = v >> 16;
    }
    return fe_reduce10(r);
}

FE fe_mul_small(FE a, uint32_t k) {
    FE r; uint64_t carry = 0;
    for (int i = 0; i < 5; i++) {
        uint64_t v = uint64_t(a.c[i]) * uint64_t(k) + carry;
        r.c[i] = uint32_t(v & 0xFFFFu);
        carry = v >> 16;
    }
    if (carry != 0) {
        // carry * 2^80 ≡ carry * 65 (only reached for k <= 8).
        FE addend = fe_from_u32(uint32_t(carry * 65u));
        r = fe_add(r, addend);
    }
    while (fe_ge_p(r)) r = fe_sub_p(r);
    return r;
}

FE fe_sq(FE a) { return fe_mul(a, a); }

FE fe_pow(FE base, FE exp) {
    FE result = fe_one();
    for (int i = 4; i >= 0; i--) {
        for (int bit = 15; bit >= 0; bit--) {
            result = fe_sq(result);
            if (((exp.c[i] >> bit) & 1u) != 0) result = fe_mul(result, base);
        }
    }
    return result;
}

FE fe_inv(FE a) {
    FE exp; // p - 2 = 2^80 - 67
    exp.c[0] = 0xFFBDu; exp.c[1] = exp.c[2] = exp.c[3] = exp.c[4] = 0xFFFFu;
    return fe_pow(a, exp);
}

// ---- mod-n coefficient arithmetic (add 1 / double only) ----
bool mn_ge_n(FE a) {
    for (int i = 4; i >= 0; i--) {
        if (a.c[i] != N_LIMBS[i]) return a.c[i] > N_LIMBS[i];
    }
    return true;
}
FE mn_sub_n(FE a) {
    FE r = a; uint64_t borrow = 0;
    for (int i = 0; i < 5; i++) {
        uint64_t v = uint64_t(r.c[i]) - uint64_t(N_LIMBS[i]) - borrow;
        r.c[i] = uint32_t(v & 0xFFFFu);
        borrow = v >> 63;
    }
    return r;
}
FE mn_add_one(FE a) {
    FE r = a; uint64_t carry = 1;
    for (int i = 0; i < 5; i++) {
        uint64_t v = uint64_t(r.c[i]) + carry;
        r.c[i] = uint32_t(v & 0xFFFFu);
        carry = v >> 16;
    }
    if (carry != 0 || mn_ge_n(r)) r = mn_sub_n(r);
    return r;
}
FE mn_double(FE a) {
    FE r; uint64_t carry = 0;
    for (int i = 0; i < 5; i++) {
        uint64_t v = uint64_t(a.c[i]) * 2u + carry;
        r.c[i] = uint32_t(v & 0xFFFFu);
        carry = v >> 16;
    }
    if (carry != 0 || mn_ge_n(r)) r = mn_sub_n(r);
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
    // alpha = 3*X^2 + a*Z^4 with a = -3
    FE alpha = fe_sub(fe_mul_small(fe_sq(p.X), 3), fe_mul_small(fe_sq(delta), 3));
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
/// About 9 field muls vs. 16 for the generic addition.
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

// ---- test kernels ----

kernel void test_field_mul(device const uint32_t* inA [[buffer(0)]],
                           device const uint32_t* inB [[buffer(1)]],
                           device uint32_t* out [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    FE a, b;
    for (int i = 0; i < 5; i++) { a.c[i] = inA[gid * 5 + i]; b.c[i] = inB[gid * 5 + i]; }
    FE r = fe_mul(a, b);
    for (int i = 0; i < 5; i++) out[gid * 5 + i] = r.c[i];
}

kernel void test_field_inv(device const uint32_t* inA [[buffer(0)]],
                           device uint32_t* out [[buffer(1)]],
                           uint gid [[thread_position_in_grid]]) {
    FE a;
    for (int i = 0; i < 5; i++) a.c[i] = inA[gid * 5 + i];
    FE r = fe_inv(a);
    for (int i = 0; i < 5; i++) out[gid * 5 + i] = r.c[i];
}

kernel void test_scalar_mul(device const uint64_t* scalars [[buffer(0)]],
                            device const uint32_t* point [[buffer(1)]],
                            device uint32_t* out [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    FE x, y;
    for (int i = 0; i < 5; i++) { x.c[i] = point[i]; y.c[i] = point[5 + i]; }
    JPoint r = scalar_mul_u64(scalars[gid], j_from_affine(x, y));
    FE zinv = fe_inv(r.Z);
    FE zinv2 = fe_sq(zinv);
    FE ax = fe_mul(r.X, zinv2);
    FE ay = fe_mul(r.Y, fe_mul(zinv2, zinv));
    for (int i = 0; i < 5; i++) { out[gid * 10 + i] = ax.c[i]; out[gid * 10 + 5 + i] = ay.c[i]; }
}

// Input per thread: Jacobian p (3 FE = 15 uint32) at buffer 0, affine q
// (2 FE = 10 uint32) at buffer 1. Output: affine x (5), y (5), and an
// infinity flag at buffer 2 (11 uint32).
kernel void test_add_affine(device const uint32_t* pin [[buffer(0)]],
                            device const uint32_t* qin [[buffer(1)]],
                            device uint32_t* out [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    FE px, py, pz, qx, qy;
    for (int i = 0; i < 5; i++) {
        px.c[i] = pin[gid * 15 + i];
        py.c[i] = pin[gid * 15 + 5 + i];
        pz.c[i] = pin[gid * 15 + 10 + i];
        qx.c[i] = qin[gid * 10 + i];
        qy.c[i] = qin[gid * 10 + 5 + i];
    }
    JPoint r = j_add_affine(JPoint{ px, py, pz }, qx, qy);
    if (j_is_inf(r)) {
        for (int i = 0; i < 10; i++) out[gid * 11 + i] = 0;
        out[gid * 11 + 10] = 1;
        return;
    }
    FE zinv = fe_inv(r.Z);
    FE zinv2 = fe_sq(zinv);
    FE ax = fe_mul(r.X, zinv2);
    FE ay = fe_mul(r.Y, fe_mul(zinv2, zinv));
    for (int i = 0; i < 5; i++) {
        out[gid * 11 + i] = ax.c[i];
        out[gid * 11 + 5 + i] = ay.c[i];
    }
    out[gid * 11 + 10] = 0;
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
    for (int i = 0; i < 5; i++) {
        gx.c[i] = gLimbs[i]; gy.c[i] = gLimbs[5 + i];
        qx.c[i] = qLimbs[i]; qy.c[i] = qLimbs[5 + i];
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
    for (int i = 4; i >= 0; i--) {
        int base = i * 16;
        if (base >= int(remaining)) {
            if (x.c[i] != 0) return false;
        } else if (base + 16 > int(remaining)) {
            uint32_t mask = (remaining - uint32_t(base) >= 16)
                ? 0xFFFFu : ((1u << (remaining - uint32_t(base))) - 1u);
            if ((x.c[i] & ~mask) != 0) return false;
        }
    }
    return true;
}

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
    for (int i = 0; i < 5; i++) {
        gx.c[i] = gLimbs[i]; gy.c[i] = gLimbs[5 + i];
        qx.c[i] = qLimbs[i]; qy.c[i] = qLimbs[5 + i];
    }
    JPoint g = j_from_affine(gx, gy);
    JPoint target = j_from_affine(qx, qy);
    JPoint cur = JPoint{ states[gid].X, states[gid].Y, states[gid].Z };
    FE a = states[gid].a;
    FE b = states[gid].b;
    uint32_t seg = states[gid].seg;

    for (uint32_t step = 0; step < stepsPerLaunch; step++) {
        // Restart on infinity instead of dying: a thread that breaks
        // here would stay at infinity for every later launch.
        while (j_is_inf(cur)) {
            uint64_t state = seed ^ (uint64_t(gid + 1) * 0x9E3779B97F4A7C15ull)
                             ^ (uint64_t(seg + 1) * 0xD1B54A32D192ED03ull);
            uint64_t s = splitmix64(state).value;
            if (s == 0) s = 1;
            cur = make_start(s, g, target);
            a = fe_from_u64(s);
            b = fe_from_u64(s);
            seg++;
        }
        // One inversion per step: this affine x serves both the
        // distinguished-point test and the partition below. A point
        // produced by the previous step is tested here, before it is
        // advanced, so the post-step point needs no second inversion.
        FE x = affine_x(cur);
        if (is_distinguished(x, kBits)) {
            uint32_t idx = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
            if (idx < stagingCapacity) {
                FE zinv = fe_inv(cur.Z);
                FE ay = fe_mul(cur.Y, fe_mul(fe_sq(zinv), zinv));
                staging[idx].x = x;
                staging[idx].y = ay;
                staging[idx].a = a;
                staging[idx].b = b;
            }
            // Restart from a fresh deterministic start and let the
            // next iteration compute its x (sacrificing one step).
            uint64_t state = seed ^ (uint64_t(gid + 1) * 0x9E3779B97F4A7C15ull)
                             ^ (uint64_t(seg + 1) * 0xD1B54A32D192ED03ull);
            uint64_t s = splitmix64(state).value;
            if (s == 0) s = 1;
            cur = make_start(s, g, target);
            a = fe_from_u64(s);
            b = fe_from_u64(s);
            seg++;
            continue;
        }
        // x mod 3 from the affine x: x = sum c[i] * 2^(16i); 2^16 ≡ 1 (mod 3).
        uint32_t mod3 = 0;
        for (int i = 0; i < 5; i++) mod3 = (mod3 + (x.c[i] % 3u)) % 3u;
        if (mod3 == 0) {
            cur = j_add_affine(cur, gx, gy);
            a = mn_add_one(a);
        } else if (mod3 == 1) {
            cur = j_add_affine(cur, qx, qy);
            b = mn_add_one(b);
        } else {
            cur = j_double(cur);
            a = mn_double(a);
            b = mn_double(b);
        }
    }
    states[gid].X = cur.X;
    states[gid].Y = cur.Y;
    states[gid].Z = cur.Z;
    states[gid].a = a;
    states[gid].b = b;
    states[gid].seg = seg;
}

// Batch-inversion walk: one threadgroup step at a time. All threadgroup
// members' Z values are inverted together with one Fermat inversion and
// parallel prefix/suffix scans, so per-step cost is ~2 extra field muls
// plus barriers instead of a ~158-mul inversion per thread.
kernel void walk_batch(device WalkState* states [[buffer(0)]],
                       device const uint32_t* gLimbs [[buffer(1)]],
                       device const uint32_t* qLimbs [[buffer(2)]],
                       device DPEntry* staging [[buffer(3)]],
                       device atomic_uint* counter [[buffer(4)]],
                       constant uint64_t& seed [[buffer(5)]],
                       constant uint32_t& stepsPerLaunch [[buffer(6)]],
                       constant uint32_t& kBits [[buffer(7)]],
                       constant uint32_t& stagingCapacity [[buffer(8)]],
                       constant uint32_t& tgSize [[buffer(9)]],
                       uint gid [[thread_position_in_grid]],
                       uint tid [[thread_position_in_threadgroup]]) {
    FE gx, gy, qx, qy;
    for (int i = 0; i < 5; i++) {
        gx.c[i] = gLimbs[i]; gy.c[i] = gLimbs[5 + i];
        qx.c[i] = qLimbs[i]; qy.c[i] = qLimbs[5 + i];
    }
    JPoint cur = JPoint{ states[gid].X, states[gid].Y, states[gid].Z };
    FE a = states[gid].a;
    FE b = states[gid].b;
    uint32_t seg = states[gid].seg;

    threadgroup FE zs[256], pref[256], suff[256];
    threadgroup FE invTotal;

    for (uint32_t step = 0; step < stepsPerLaunch; step++) {
        // Restart on infinity without skipping the threadgroup
        // barriers below (a `continue` here would hang the group).
        // make_start is only ever infinity when Q == -G, which
        // runMetalRho rejects, so this terminates immediately.
        while (j_is_inf(cur)) {
            uint64_t state = seed ^ (uint64_t(gid + 1) * 0x9E3779B97F4A7C15ull)
                             ^ (uint64_t(seg + 1) * 0xD1B54A32D192ED03ull);
            uint64_t s = splitmix64(state).value;
            if (s == 0) s = 1;
            cur = make_start(s, j_from_affine(gx, gy), j_from_affine(qx, qy));
            a = fe_from_u64(s);
            b = fe_from_u64(s);
            seg++;
        }
        // Batch-invert every member's Z (Montgomery's trick).
        zs[tid] = cur.Z;
        pref[tid] = zs[tid];
        suff[tid] = zs[tid];
        // Inclusive scans. Two barriers per iteration: one so all
        // reads see the previous iteration's writes, one so all
        // reads in this iteration complete before any write. (A
        // single barrier between read and write would let a fast
        // thread's next read race a slow thread's previous write.)
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint32_t offset = 1; offset < tgSize; offset <<= 1) {
            FE addend = (tid >= offset) ? pref[tid - offset] : fe_one();
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid >= offset) pref[tid] = fe_mul(pref[tid], addend);
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        for (uint32_t offset = 1; offset < tgSize; offset <<= 1) {
            FE addend = (tid + offset < tgSize) ? suff[tid + offset] : fe_one();
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid + offset < tgSize) suff[tid] = fe_mul(suff[tid], addend);
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (tid == 0) invTotal = fe_inv(pref[tgSize - 1]);
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        FE prefEx = (tid == 0) ? fe_one() : pref[tid - 1];
        FE suffEx = (tid + 1 == tgSize) ? fe_one() : suff[tid + 1];
        FE zinv = fe_mul(fe_mul(invTotal, prefEx), suffEx);
        FE zinv2 = fe_sq(zinv);
        FE x = fe_mul(cur.X, zinv2);

        if (is_distinguished(x, kBits)) {
            uint32_t idx = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
            if (idx < stagingCapacity) {
                FE ay = fe_mul(cur.Y, fe_mul(zinv2, zinv));
                staging[idx].x = x;
                staging[idx].y = ay;
                staging[idx].a = a;
                staging[idx].b = b;
            }
            uint64_t state = seed ^ (uint64_t(gid + 1) * 0x9E3779B97F4A7C15ull)
                             ^ (uint64_t(seg + 1) * 0xD1B54A32D192ED03ull);
            uint64_t s = splitmix64(state).value;
            if (s == 0) s = 1;
            cur = make_start(s, j_from_affine(gx, gy), j_from_affine(qx, qy));
            a = fe_from_u64(s);
            b = fe_from_u64(s);
            seg++;
            continue;
        }
        uint32_t mod3 = 0;
        for (int i = 0; i < 5; i++) mod3 = (mod3 + (x.c[i] % 3u)) % 3u;
        if (mod3 == 0) {
            cur = j_add_affine(cur, gx, gy);
            a = mn_add_one(a);
        } else if (mod3 == 1) {
            cur = j_add_affine(cur, qx, qy);
            b = mn_add_one(b);
        } else {
            cur = j_double(cur);
            a = mn_double(a);
            b = mn_double(b);
        }
    }
    states[gid].X = cur.X;
    states[gid].Y = cur.Y;
    states[gid].Z = cur.Z;
    states[gid].a = a;
    states[gid].b = b;
    states[gid].seg = seg;
}
