#include <metal_stdlib>
using namespace metal;

// Small test curve: y^2 = x^3 + x + 9 over F_p, p = 2^40 + 15.
// Field elements fit in uint64. Multiplication splits operands into
// 20-bit halves and folds 2^40 ≡ -15 (mod p).
constant uint64_t SP = 1099511627791ull;
constant uint64_t SQ = 2334416537ull; // subgroup order

uint64_t s_mul(uint64_t a, uint64_t b) {
    const uint64_t mask = (1ull << 20) - 1;
    int64_t t0 = int64_t(a & mask) * int64_t(b & mask);
    int64_t t1 = int64_t(a & mask) * int64_t(b >> 20) + int64_t(a >> 20) * int64_t(b & mask);
    int64_t t2 = int64_t(a >> 20) * int64_t(b >> 20);
    int64_t v = t0 + (t1 << 20) - 15 * t2;
    int64_t r = (v & int64_t((1ull << 40) - 1)) - 15 * (v >> 40);
    if (r >= int64_t(SP)) r -= int64_t(SP);
    if (r < 0) r += int64_t(SP);
    return uint64_t(r);
}
uint64_t s_sq(uint64_t a) { return s_mul(a, a); }
uint64_t s_add(uint64_t a, uint64_t b) { uint64_t s = a + b; return s >= SP ? s - SP : s; }
uint64_t s_sub(uint64_t a, uint64_t b) { return a >= b ? a - b : a + SP - b; }
uint64_t s_mul_small(uint64_t a, uint64_t k) { uint64_t r = 0; for (uint64_t i = 0; i < k; i++) r = s_add(r, a); return r; }
uint64_t s_pow(uint64_t base, uint64_t exp) {
    uint64_t result = 1;
    while (exp != 0) {
        if ((exp & 1) != 0) result = s_mul(result, base);
        base = s_mul(base, base);
        exp >>= 1;
    }
    return result;
}
uint64_t s_inv(uint64_t a) { return s_pow(a, SP - 2); }

// mod-q coefficient arithmetic (add 1 / double only)
uint64_t q_add_one(uint64_t a) { uint64_t r = a + 1; return r >= SQ ? r - SQ : r; }
uint64_t q_double(uint64_t a) { uint64_t r = a * 2; return r >= SQ ? r - SQ : r; }

struct SJPoint { uint64_t x, y, z; };
SJPoint s_identity() { return SJPoint{0, 0, 0}; }
bool s_is_inf(SJPoint p) { return p.z == 0; }

SJPoint s_double(SJPoint p) {
    if (s_is_inf(p) || p.y == 0) return s_identity();
    uint64_t delta = s_sq(p.z);
    uint64_t gamma = s_sq(p.y);
    uint64_t beta = s_mul(p.x, gamma);
    uint64_t alpha = s_add(s_mul_small(s_sq(p.x), 3), s_mul(1, s_sq(delta)));
    uint64_t x3 = s_sub(s_sq(alpha), s_mul_small(beta, 8));
    uint64_t y3 = s_sub(s_mul(alpha, s_sub(s_mul_small(beta, 4), x3)),
                        s_mul_small(s_sq(gamma), 8));
    return SJPoint{ x3, y3, s_mul_small(s_mul(p.y, p.z), 2) };
}

SJPoint s_add(SJPoint p, SJPoint q) {
    if (s_is_inf(p)) return q;
    if (s_is_inf(q)) return p;
    uint64_t z1z1 = s_sq(p.z), z2z2 = s_sq(q.z);
    uint64_t u1 = s_mul(p.x, z2z2), u2 = s_mul(q.x, z1z1);
    uint64_t s1 = s_mul(s_mul(p.y, q.z), z2z2);
    uint64_t s2 = s_mul(s_mul(q.y, p.z), z1z1);
    if (u1 == u2) {
        if (s1 != s2) return s_identity();
        return s_double(p);
    }
    uint64_t h = s_sub(u2, u1);
    uint64_t i = s_sq(s_add(h, h));
    uint64_t j = s_mul(h, i);
    uint64_t r = s_mul_small(s_sub(s2, s1), 2);
    uint64_t v = s_mul(u1, i);
    uint64_t x3 = s_sub(s_sub(s_sq(r), j), s_mul_small(v, 2));
    uint64_t y3 = s_sub(s_mul(r, s_sub(v, x3)), s_mul_small(s_mul(s1, j), 2));
    uint64_t z3 = s_mul_small(s_mul(s_mul(p.z, q.z), h), 2);
    return SJPoint{ x3, y3, z3 };
}

// Add an affine point (z = 1), specialized from the generic addition
// with Z2 = 1: u1 = X1, u2 = X2*Z1^2, s1 = Y1, s2 = Y2*Z1^3.
SJPoint s_add_affine(SJPoint p, uint64_t qx, uint64_t qy) {
    if (s_is_inf(p)) return SJPoint{ qx, qy, 1 };
    uint64_t z1z1 = s_sq(p.z);
    uint64_t u1 = p.x;
    uint64_t u2 = s_mul(qx, z1z1);
    uint64_t s1 = p.y;
    uint64_t s2 = s_mul(s_mul(qy, p.z), z1z1);
    if (u1 == u2) {
        if (s1 != s2) return s_identity();
        return s_double(p);
    }
    uint64_t h = s_sub(u2, u1);
    uint64_t i = s_sq(s_add(h, h));
    uint64_t j = s_mul(h, i);
    uint64_t r = s_mul_small(s_sub(s2, s1), 2);
    uint64_t v = s_mul(u1, i);
    uint64_t x3 = s_sub(s_sub(s_sq(r), j), s_mul_small(v, 2));
    uint64_t y3 = s_sub(s_mul(r, s_sub(v, x3)), s_mul_small(s_mul(s1, j), 2));
    uint64_t z3 = s_mul_small(s_mul(p.z, h), 2);
    return SJPoint{ x3, y3, z3 };
}

SJPoint s_scalar_mul_u64(uint64_t k, SJPoint p) {
    SJPoint result = s_identity();
    for (int bit = 63; bit >= 0; bit--) {
        result = s_double(result);
        if (((k >> bit) & 1) != 0) result = s_add(result, p);
    }
    return result;
}
SJPoint s_make_start(uint64_t s, SJPoint g, SJPoint target) {
    return s_add(s_scalar_mul_u64(s, g), s_scalar_mul_u64(s, target));
}

struct SMResult { uint64_t next; uint64_t value; };
SMResult splitmix64(uint64_t state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return SMResult{ state, z ^ (z >> 31) };
}

kernel void test_field_mul(device const uint64_t* inA [[buffer(0)]],
                           device const uint64_t* inB [[buffer(1)]],
                           device uint64_t* out [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    out[gid] = s_mul(inA[gid], inB[gid]);
}

// Input per thread: Jacobian p (3 uint64) at buffer 0, affine q (2 uint64)
// at buffer 1. Output: affine x, y, isInfinity at buffer 2 (3 uint64).
kernel void test_add_affine(device const uint64_t* pin [[buffer(0)]],
                            device const uint64_t* qin [[buffer(1)]],
                            device uint64_t* out [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    SJPoint p{ pin[gid * 3], pin[gid * 3 + 1], pin[gid * 3 + 2] };
    SJPoint r = s_add_affine(p, qin[gid * 2], qin[gid * 2 + 1]);
    if (s_is_inf(r)) { out[gid * 3] = 0; out[gid * 3 + 1] = 0; out[gid * 3 + 2] = 1; return; }
    uint64_t zinv = s_inv(r.z), zinv2 = s_sq(zinv);
    out[gid * 3] = s_mul(r.x, zinv2);
    out[gid * 3 + 1] = s_mul(r.y, s_mul(zinv2, zinv));
    out[gid * 3 + 2] = 0;
}

// WalkState layout (6 uint64): X, Y, Z, a, b, seg.
kernel void init_walks(device uint64_t* states [[buffer(0)]],
                       device const uint64_t* gLimbs [[buffer(1)]],
                       device const uint64_t* qLimbs [[buffer(2)]],
                       constant uint64_t& seed [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    SJPoint g{ gLimbs[0], gLimbs[1], 1 };
    SJPoint target{ qLimbs[0], qLimbs[1], 1 };
    uint64_t state = seed ^ (uint64_t(gid + 1) * 0x9E3779B97F4A7C15ull);
    uint64_t s = splitmix64(state).value;
    if (s == 0) s = 1;
    SJPoint start = s_make_start(s, g, target);
    device uint64_t* st = states + gid * 6;
    st[0] = start.x; st[1] = start.y; st[2] = start.z;
    st[3] = s % SQ; st[4] = s % SQ; st[5] = 0;
}

bool s_is_distinguished(uint64_t x, uint32_t k) {
    // Top k bits of the 41-bit field representation are zero.
    return x < (1ull << (41 - k));
}

uint32_t s_mod3(uint64_t x) {
    return uint32_t(((x & 0xFFFFull) % 3 + ((x >> 16) & 0xFFFFull) % 3 +
                     ((x >> 32) & 0xFFFFull) % 3) % 3);
}

uint64_t s_affine_x(SJPoint p) {
    uint64_t zinv = s_inv(p.z);
    return s_mul(p.x, s_sq(zinv));
}

// Restart from a fresh deterministic start; shared by both walk kernels.
struct SRestart { SJPoint p; uint64_t a; uint64_t b; };
SRestart s_restart(uint64_t seed, uint gid, uint32_t seg, SJPoint g, SJPoint target) {
    uint64_t state = seed ^ (uint64_t(gid + 1) * 0x9E3779B97F4A7C15ull)
                     ^ (uint64_t(seg + 1) * 0xD1B54A32D192ED03ull);
    uint64_t s = splitmix64(state).value;
    if (s == 0) s = 1;
    return SRestart{ s_make_start(s, g, target), s % SQ, s % SQ };
}

// Single-inversion walk: affine x cached for the DP test and partition.
// DPEntry layout (4 uint64): x, y, a, b.
kernel void walk(device uint64_t* states [[buffer(0)]],
                 device const uint64_t* gLimbs [[buffer(1)]],
                 device const uint64_t* qLimbs [[buffer(2)]],
                 device uint64_t* staging [[buffer(3)]],
                 device atomic_uint* counter [[buffer(4)]],
                 constant uint64_t& seed [[buffer(5)]],
                 constant uint32_t& stepsPerLaunch [[buffer(6)]],
                 constant uint32_t& kBits [[buffer(7)]],
                 constant uint32_t& stagingCapacity [[buffer(8)]],
                 uint gid [[thread_position_in_grid]]) {
    SJPoint g{ gLimbs[0], gLimbs[1], 1 };
    SJPoint target{ qLimbs[0], qLimbs[1], 1 };
    device uint64_t* st = states + gid * 6;
    SJPoint cur{ st[0], st[1], st[2] };
    uint64_t a = st[3], b = st[4];
    uint32_t seg = uint32_t(st[5]);

    for (uint32_t step = 0; step < stepsPerLaunch; step++) {
        if (s_is_inf(cur)) {
            SRestart rr = s_restart(seed, gid, seg, g, target); cur = rr.p; a = rr.a; b = rr.b;
            seg++;
            continue;
        }
        uint64_t x = s_affine_x(cur);
        if (s_is_distinguished(x, kBits)) {
            uint32_t idx = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
            if (idx < stagingCapacity) {
                uint64_t zinv = s_inv(cur.z);
                uint64_t ay = s_mul(cur.y, s_mul(s_sq(zinv), zinv));
                device uint64_t* e = staging + idx * 4;
                e[0] = x; e[1] = ay; e[2] = a; e[3] = b;
            }
            SRestart rr = s_restart(seed, gid, seg, g, target); cur = rr.p; a = rr.a; b = rr.b;
            seg++;
            continue;
        }
        uint32_t mod3 = s_mod3(x);
        if (mod3 == 0) {
            cur = s_add_affine(cur, g.x, g.y);
            a = q_add_one(a);
        } else if (mod3 == 1) {
            cur = s_add_affine(cur, target.x, target.y);
            b = q_add_one(b);
        } else {
            cur = s_double(cur);
            a = q_double(a);
            b = q_double(b);
        }
    }
    st[0] = cur.x; st[1] = cur.y; st[2] = cur.z;
    st[3] = a; st[4] = b; st[5] = seg;
}

// Batch-inversion walk: one threadgroup step at a time. All threadgroup
// members' Z values are inverted together with one Fermat inversion and
// parallel prefix/suffix scans, so per-step cost is ~2 extra muls plus
// barriers instead of ~80 muls per thread.
kernel void walk_batch(device uint64_t* states [[buffer(0)]],
                       device const uint64_t* gLimbs [[buffer(1)]],
                       device const uint64_t* qLimbs [[buffer(2)]],
                       device uint64_t* staging [[buffer(3)]],
                       device atomic_uint* counter [[buffer(4)]],
                       constant uint64_t& seed [[buffer(5)]],
                       constant uint32_t& stepsPerLaunch [[buffer(6)]],
                       constant uint32_t& kBits [[buffer(7)]],
                       constant uint32_t& stagingCapacity [[buffer(8)]],
                       constant uint32_t& tgSize [[buffer(9)]],
                       uint gid [[thread_position_in_grid]],
                       uint tid [[thread_position_in_threadgroup]]) {
    SJPoint g{ gLimbs[0], gLimbs[1], 1 };
    SJPoint target{ qLimbs[0], qLimbs[1], 1 };
    device uint64_t* st = states + gid * 6;
    SJPoint cur{ st[0], st[1], st[2] };
    uint64_t a = st[3], b = st[4];
    uint32_t seg = uint32_t(st[5]);

    threadgroup uint64_t zs[256], pref[256], suff[256];
    threadgroup uint64_t invTotal;

    for (uint32_t step = 0; step < stepsPerLaunch; step++) {
        // While (not if): a restart that yields infinity again must
        // not fall through to inverting Z == 0.
        while (s_is_inf(cur)) {
            SRestart rr = s_restart(seed, gid, seg, g, target); cur = rr.p; a = rr.a; b = rr.b;
            seg++;
        }
        // Batch-invert every member's Z.
        zs[tid] = cur.z;
        pref[tid] = zs[tid];
        suff[tid] = zs[tid];
        // Two barriers per scan iteration: one so all reads see the
        // previous iteration's writes, one so all reads in this
        // iteration complete before any write.
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint32_t offset = 1; offset < tgSize; offset <<= 1) {
            uint64_t addend = (tid >= offset) ? pref[tid - offset] : 1;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid >= offset) pref[tid] = s_mul(pref[tid], addend);
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        for (uint32_t offset = 1; offset < tgSize; offset <<= 1) {
            uint64_t addend = (tid + offset < tgSize) ? suff[tid + offset] : 1;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid + offset < tgSize) suff[tid] = s_mul(suff[tid], addend);
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        if (tid == 0) invTotal = s_inv(pref[tgSize - 1]);
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        uint64_t prefEx = (tid == 0) ? 1 : pref[tid - 1];
        uint64_t suffEx = (tid + 1 == tgSize) ? 1 : suff[tid + 1];
        uint64_t zinv = s_mul(s_mul(invTotal, prefEx), suffEx);
        uint64_t zinv2 = s_sq(zinv);
        uint64_t x = s_mul(cur.x, zinv2);

        if (s_is_distinguished(x, kBits)) {
            uint32_t idx = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
            if (idx < stagingCapacity) {
                uint64_t ay = s_mul(cur.y, s_mul(zinv2, zinv));
                device uint64_t* e = staging + idx * 4;
                e[0] = x; e[1] = ay; e[2] = a; e[3] = b;
            }
            SRestart rr = s_restart(seed, gid, seg, g, target); cur = rr.p; a = rr.a; b = rr.b;
            seg++;
            continue;
        }
        uint32_t mod3 = s_mod3(x);
        if (mod3 == 0) {
            cur = s_add_affine(cur, g.x, g.y);
            a = q_add_one(a);
        } else if (mod3 == 1) {
            cur = s_add_affine(cur, target.x, target.y);
            b = q_add_one(b);
        } else {
            cur = s_double(cur);
            a = q_double(a);
            b = q_double(b);
        }
    }
    st[0] = cur.x; st[1] = cur.y; st[2] = cur.z;
    st[3] = a; st[4] = b; st[5] = seg;
}
