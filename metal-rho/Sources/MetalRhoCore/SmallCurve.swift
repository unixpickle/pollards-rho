import Foundation

/// Small test curve, mirroring the Go reference: y^2 = x^3 + x + 9 over
/// F_p, p = 2^40 + 15 (41 bits). Full group order N = 471 * q with q
/// prime; rho is run in the order-q subgroup. Used to exercise the GPU
/// walk end-to-end (expected ~48k steps) in seconds instead of hours.
///
/// Field multiplication splits operands into 20-bit halves and folds
/// 2^40 ≡ -15 (mod p), so no 128-bit arithmetic is needed.
public enum SmallCurve {
    public static let p: UInt64 = 1099511627791
    public static let a: UInt64 = 1
    public static let b: UInt64 = 9
    public static let groupOrder: UInt64 = 1099510188927 // |E(F_p)|
    public static let subgroupOrder: UInt64 = 2334416537 // q, prime
    public static let cofactor: UInt64 = 471

    public static func mul(_ a: UInt64, _ b: UInt64) -> UInt64 {
        let mask: UInt64 = (1 << 20) - 1
        let a0 = a & mask, a1 = a >> 20
        let b0 = b & mask, b1 = b >> 20
        let t0: Int64 = Int64(a0 * b0)
        let t1: Int64 = Int64(a0 * b1) + Int64(a1 * b0)
        let t2: Int64 = Int64(a1 * b1)
        // Value = t0 + t1*2^20 + t2*2^40 ≡ t0 + t1*2^20 - 15*t2.
        var v: Int64 = t0 + (t1 << 20) - 15 * t2
        // Fold once more at 2^40: v = low + high*2^40 ≡ low - 15*high.
        var r: Int64 = (v & Int64((1 << 40) - 1)) - 15 * (v >> 40)
        if r >= Int64(p) { r -= Int64(p) }
        if r < 0 { r += Int64(p) }
        return UInt64(r)
    }

    public static func sq(_ a: UInt64) -> UInt64 { mul(a, a) }
    public static func add(_ a: UInt64, _ b: UInt64) -> UInt64 {
        let s = a + b
        return s >= p ? s - p : s
    }
    public static func sub(_ a: UInt64, _ b: UInt64) -> UInt64 {
        a >= b ? a - b : a + p - b
    }
    public static func neg(_ a: UInt64) -> UInt64 { a == 0 ? 0 : p - a }
    public static func mulSmall(_ a: UInt64, _ k: UInt64) -> UInt64 {
        var r: UInt64 = 0
        for _ in 0..<k { r = add(r, a) }
        return r
    }

    public static func pow(_ base: UInt64, _ exp: UInt64) -> UInt64 {
        var result: UInt64 = 1
        var b = base
        var e = exp
        while e != 0 {
            if e & 1 != 0 { result = mul(result, b) }
            b = mul(b, b)
            e >>= 1
        }
        return result
    }
    public static func inv(_ a: UInt64) -> UInt64 { pow(a, p - 2) }
}

/// Affine point on the small test curve; `isInfinity` marks O.
public struct SmallPoint: Equatable, CustomStringConvertible {
    public var x: UInt64
    public var y: UInt64
    public var isInfinity: Bool
    public init(x: UInt64, y: UInt64, isInfinity: Bool = false) {
        self.x = x; self.y = y; self.isInfinity = isInfinity
    }
    public static let infinity = SmallPoint(x: 0, y: 0, isInfinity: true)
    public var description: String {
        isInfinity ? "O" : "(\(x), \(y))"
    }
    public func onCurve() -> Bool {
        isInfinity || SmallCurve.sq(y) ==
            SmallCurve.add(SmallCurve.add(SmallCurve.mul(SmallCurve.sq(x), x),
                                          SmallCurve.mul(SmallCurve.a, x)),
                           SmallCurve.b)
    }
    public static func add(_ p: SmallPoint, _ q: SmallPoint) -> SmallPoint {
        if p.isInfinity { return q }
        if q.isInfinity { return p }
        if p.x == q.x && SmallCurve.add(p.y, q.y) == 0 { return .infinity }
        let m: UInt64
        if p == q {
            m = SmallCurve.mul(SmallCurve.add(SmallCurve.mulSmall(SmallCurve.sq(p.x), 3), SmallCurve.a),
                               SmallCurve.inv(SmallCurve.mulSmall(p.y, 2)))
        } else {
            m = SmallCurve.mul(SmallCurve.sub(q.y, p.y), SmallCurve.inv(SmallCurve.sub(q.x, p.x)))
        }
        let x3 = SmallCurve.sub(SmallCurve.sub(SmallCurve.sq(m), p.x), q.x)
        return SmallPoint(x: x3, y: SmallCurve.sub(SmallCurve.mul(m, SmallCurve.sub(p.x, x3)), p.y))
    }
    public static func scalarMul(_ k: UInt64, _ p: SmallPoint) -> SmallPoint {
        var result = SmallJPoint.identity
        var addend = SmallJPoint(x: p.x, y: p.y, z: 1)
        var kk = k
        while kk != 0 {
            if kk & 1 != 0 { result = SmallJPoint.add(result, addend) }
            kk >>= 1
            if kk != 0 { addend = SmallJPoint.dbl(addend) }
        }
        return result.toAffine()
    }
    /// First point on the curve with x >= start (p ≡ 3 mod 4).
    public static func findPoint(start: UInt64) -> SmallPoint {
        var x = start
        while true {
            let rhs = SmallCurve.add(SmallCurve.add(SmallCurve.mul(SmallCurve.sq(x), x),
                                                    SmallCurve.mul(SmallCurve.a, x)),
                                     SmallCurve.b)
            let y = SmallCurve.pow(rhs, (SmallCurve.p + 1) / 4)
            if SmallCurve.sq(y) == rhs { return SmallPoint(x: x, y: y) }
            x += 1
        }
    }
    /// Generator of the order-q subgroup, as in the Go reference.
    public static func generator() -> SmallPoint {
        var start: UInt64 = 1
        while true {
            let base = findPoint(start: start)
            let g = scalarMul(SmallCurve.cofactor, base)
            if g.isInfinity { start = base.x + 1; continue }
            precondition(g.onCurve() && scalarMul(SmallCurve.subgroupOrder, g).isInfinity
                         && scalarMul(SmallCurve.groupOrder, base).isInfinity)
            return g
        }
    }
}

public struct SmallJPoint {
    public var x: UInt64, y: UInt64, z: UInt64
    public init(x: UInt64, y: UInt64, z: UInt64) { self.x = x; self.y = y; self.z = z }
    public static let identity = SmallJPoint(x: 0, y: 0, z: 0)
    public var isInfinity: Bool { z == 0 }

    public static func dbl(_ p: SmallJPoint) -> SmallJPoint {
        if p.isInfinity || p.y == 0 { return .identity }
        let delta = SmallCurve.sq(p.z)
        let gamma = SmallCurve.sq(p.y)
        let beta = SmallCurve.mul(p.x, gamma)
        let alpha = SmallCurve.add(SmallCurve.mulSmall(SmallCurve.sq(p.x), 3),
                                   SmallCurve.mul(SmallCurve.a, SmallCurve.sq(delta)))
        let x3 = SmallCurve.sub(SmallCurve.sq(alpha), SmallCurve.mulSmall(beta, 8))
        let y3 = SmallCurve.sub(
            SmallCurve.mul(alpha, SmallCurve.sub(SmallCurve.mulSmall(beta, 4), x3)),
            SmallCurve.mulSmall(SmallCurve.sq(gamma), 8))
        return SmallJPoint(x: x3, y: y3, z: SmallCurve.mulSmall(SmallCurve.mul(p.y, p.z), 2))
    }

    public static func add(_ p: SmallJPoint, _ q: SmallJPoint) -> SmallJPoint {
        if p.isInfinity { return q }
        if q.isInfinity { return p }
        let z1z1 = SmallCurve.sq(p.z)
        let z2z2 = SmallCurve.sq(q.z)
        let u1 = SmallCurve.mul(p.x, z2z2)
        let u2 = SmallCurve.mul(q.x, z1z1)
        let s1 = SmallCurve.mul(SmallCurve.mul(p.y, q.z), z2z2)
        let s2 = SmallCurve.mul(SmallCurve.mul(q.y, p.z), z1z1)
        if u1 == u2 {
            if s1 != s2 { return .identity }
            return dbl(p)
        }
        let h = SmallCurve.sub(u2, u1)
        let i = SmallCurve.sq(SmallCurve.add(h, h))
        let j = SmallCurve.mul(h, i)
        let r = SmallCurve.mulSmall(SmallCurve.sub(s2, s1), 2)
        let v = SmallCurve.mul(u1, i)
        let x3 = SmallCurve.sub(SmallCurve.sub(SmallCurve.sq(r), j), SmallCurve.mulSmall(v, 2))
        let y3 = SmallCurve.sub(SmallCurve.mul(r, SmallCurve.sub(v, x3)),
                                SmallCurve.mulSmall(SmallCurve.mul(s1, j), 2))
        let z3 = SmallCurve.mulSmall(SmallCurve.mul(SmallCurve.mul(p.z, q.z), h), 2)
        return SmallJPoint(x: x3, y: y3, z: z3)
    }

    /// Add an affine point (z = 1) to a Jacobian point, specialized from
    /// the generic addition with Z2 = 1: u1 = X1, u2 = X2*Z1^2, s1 = Y1,
    /// s2 = Y2*Z1^3.
    public static func addAffine(_ p: SmallJPoint, _ qx: UInt64, _ qy: UInt64) -> SmallJPoint {
        if p.isInfinity { return SmallJPoint(x: qx, y: qy, z: 1) }
        let z1z1 = SmallCurve.sq(p.z)
        let u1 = p.x
        let u2 = SmallCurve.mul(qx, z1z1)
        let s1 = p.y
        let s2 = SmallCurve.mul(SmallCurve.mul(qy, p.z), z1z1)
        if u1 == u2 {
            if s1 != s2 { return .identity }
            return dbl(p)
        }
        let h = SmallCurve.sub(u2, u1)
        let i = SmallCurve.sq(SmallCurve.add(h, h))
        let j = SmallCurve.mul(h, i)
        let r = SmallCurve.mulSmall(SmallCurve.sub(s2, s1), 2)
        let v = SmallCurve.mul(u1, i)
        let x3 = SmallCurve.sub(SmallCurve.sub(SmallCurve.sq(r), j), SmallCurve.mulSmall(v, 2))
        let y3 = SmallCurve.sub(SmallCurve.mul(r, SmallCurve.sub(v, x3)),
                                SmallCurve.mulSmall(SmallCurve.mul(s1, j), 2))
        let z3 = SmallCurve.mulSmall(SmallCurve.mul(p.z, h), 2)
        return SmallJPoint(x: x3, y: y3, z: z3)
    }

    public func toAffine() -> SmallPoint {
        if isInfinity { return .infinity }
        let zinv = SmallCurve.inv(z)
        let zinv2 = SmallCurve.sq(zinv)
        return SmallPoint(x: SmallCurve.mul(x, zinv2),
                          y: SmallCurve.mul(y, SmallCurve.mul(zinv2, zinv)))
    }
}
