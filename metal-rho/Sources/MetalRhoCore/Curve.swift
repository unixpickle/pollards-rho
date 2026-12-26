import Foundation

/// Affine point on y^2 = x^3 - 3x + 5 over F_p (ecdlp-80).
public struct AffinePoint: Equatable, CustomStringConvertible {
    public var x: FE
    public var y: FE
    public var isInfinity: Bool

    public init(x: FE, y: FE) {
        self.x = x
        self.y = y
        self.isInfinity = false
    }

    public static let infinity = AffinePoint(x: .zero, y: .zero, isInfinity: true)
    public init(x: FE, y: FE, isInfinity: Bool) {
        self.x = x
        self.y = y
        self.isInfinity = isInfinity
    }

    public var description: String {
        isInfinity ? "O" : "(\(x), \(y))"
    }

    public func onCurve() -> Bool {
        if isInfinity { return true }
        return FE.sq(y) == FE.add(
            FE.add(FE.mul(FE.sq(x), x), FE.mul(MetalRhoCore.aCoeff, x)),
            MetalRhoCore.bCoeff)
    }

    /// Affine addition, one field inversion. Used for host-side checks.
    public static func add(_ p: AffinePoint, _ q: AffinePoint) -> AffinePoint {
        if p.isInfinity { return q }
        if q.isInfinity { return p }
        if p.x == q.x && FE.add(p.y, q.y).isZero() { return .infinity }
        let m: FE
        if p == q {
            m = FE.mul(
                FE.add(FE.mulSmall(FE.sq(p.x), 3), MetalRhoCore.aCoeff),
                FE.inv(FE.mulSmall(p.y, 2)))
        } else {
            m = FE.mul(FE.sub(q.y, p.y), FE.inv(FE.sub(q.x, p.x)))
        }
        let x3 = FE.sub(FE.sub(FE.sq(m), p.x), q.x)
        return AffinePoint(x: x3, y: FE.sub(FE.mul(m, FE.sub(p.x, x3)), p.y))
    }
}

/// Jacobian point (X/Z^2, Y/Z^3); Z == 0 is the identity.
public struct JPoint {
    public var x: FE
    public var y: FE
    public var z: FE

    public init(x: FE, y: FE, z: FE) {
        self.x = x
        self.y = y
        self.z = z
    }

    public static let identity = JPoint(x: .zero, y: .zero, z: .zero)

    public var isInfinity: Bool { z.isZero() }

    /// Doubling for a = -3: alpha = 3*X^2 - 3*Z^4.
    public static func dbl(_ p: JPoint) -> JPoint {
        if p.isInfinity || p.y.isZero() { return .identity }
        let delta = FE.sq(p.z)
        let gamma = FE.sq(p.y)
        let beta = FE.mul(p.x, gamma)
        let alpha = FE.sub(FE.mulSmall(FE.sq(p.x), 3), FE.mulSmall(FE.sq(delta), 3))
        let x3 = FE.sub(FE.sq(alpha), FE.mulSmall(beta, 8))
        let y3 = FE.sub(
            FE.mul(alpha, FE.sub(FE.mulSmall(beta, 4), x3)),
            FE.mulSmall(FE.sq(gamma), 8))
        return JPoint(x: x3, y: y3, z: FE.mulSmall(FE.mul(p.y, p.z), 2))
    }

    /// General addition (add-2007-bl), as in the Go reference.
    public static func add(_ p: JPoint, _ q: JPoint) -> JPoint {
        if p.isInfinity { return q }
        if q.isInfinity { return p }
        let z1z1 = FE.sq(p.z)
        let z2z2 = FE.sq(q.z)
        let u1 = FE.mul(p.x, z2z2)
        let u2 = FE.mul(q.x, z1z1)
        let s1 = FE.mul(FE.mul(p.y, q.z), z2z2)
        let s2 = FE.mul(FE.mul(q.y, p.z), z1z1)
        if u1 == u2 {
            if s1 != s2 { return .identity }
            return dbl(p)
        }
        let h = FE.sub(u2, u1)
        let i = FE.sq(FE.mulSmall(h, 2))
        let j = FE.mul(h, i)
        let r = FE.mulSmall(FE.sub(s2, s1), 2)
        let v = FE.mul(u1, i)
        let x3 = FE.sub(FE.sub(FE.sq(r), j), FE.mulSmall(v, 2))
        let y3 = FE.sub(FE.mul(r, FE.sub(v, x3)), FE.mulSmall(FE.mul(s1, j), 2))
        let z3 = FE.mulSmall(FE.mul(FE.mul(p.z, q.z), h), 2)
        return JPoint(x: x3, y: y3, z: z3)
    }

    /// Add an affine point (z = 1), specialized from `add` with Z2 = 1:
    /// u1 = X1, u2 = X2*Z1^2, s1 = Y1, s2 = Y2*Z1^3, z3 = 2*Z1*H.
    public static func addAffine(_ p: JPoint, _ qx: FE, _ qy: FE) -> JPoint {
        if p.isInfinity { return JPoint(x: qx, y: qy, z: .one) }
        let z1z1 = FE.sq(p.z)
        let u1 = p.x
        let u2 = FE.mul(qx, z1z1)
        let s1 = p.y
        let s2 = FE.mul(FE.mul(qy, p.z), z1z1)
        if u1 == u2 {
            if s1 != s2 { return .identity }
            return dbl(p)
        }
        let h = FE.sub(u2, u1)
        let i = FE.sq(FE.mulSmall(h, 2))
        let j = FE.mul(h, i)
        let r = FE.mulSmall(FE.sub(s2, s1), 2)
        let v = FE.mul(u1, i)
        let x3 = FE.sub(FE.sub(FE.sq(r), j), FE.mulSmall(v, 2))
        let y3 = FE.sub(FE.mul(r, FE.sub(v, x3)), FE.mulSmall(FE.mul(s1, j), 2))
        let z3 = FE.mulSmall(FE.mul(p.z, h), 2)
        return JPoint(x: x3, y: y3, z: z3)
    }

    public func toAffine() -> AffinePoint {
        if isInfinity { return .infinity }
        let zinv = FE.inv(z)
        let zinv2 = FE.sq(zinv)
        return AffinePoint(x: FE.mul(x, zinv2), y: FE.mul(y, FE.mul(zinv2, zinv)))
    }
}

public extension AffinePoint {
    /// Double-and-add over an 80-bit scalar given as FE limbs.
    static func scalarMul(_ k: FE, _ p: AffinePoint) -> AffinePoint {
        if p.isInfinity || k.isZero() { return .infinity }
        var result = JPoint.identity
        let addend = JPoint(x: p.x, y: p.y, z: .one)
        for i in stride(from: 4, through: 0, by: -1) {
            for bit in stride(from: 15, through: 0, by: -1) {
                result = JPoint.dbl(result)
                if (k.c[i] >> bit) & 1 == 1 {
                    result = JPoint.add(result, addend)
                }
            }
        }
        return result.toAffine()
    }

    /// Double-and-add over a UInt64 scalar.
    static func scalarMul(_ k: UInt64, _ p: AffinePoint) -> AffinePoint {
        scalarMul(FE(k), p)
    }
}

/// Arithmetic modulo the prime group order n, for rho coefficients.
/// Uses base-2^16 schoolbook multiplication and long division.
public struct ModN: Equatable, Hashable, CustomStringConvertible {
    public var c: [UInt32] // 5 limbs

    public static let modulus: [UInt32] = [0x9BAB, 0x0EF7, 0xFE82, 0xFFFF, 0xFFFF]

    public init(_ limbs: [UInt32]) {
        precondition(limbs.count == 5)
        self.c = limbs
    }

    public init(hex: String) {
        var v = hex
        if v.hasPrefix("0x") { v.removeFirst(2) }
        var limbs = [UInt32](repeating: 0, count: 5)
        var shift = 0
        while !v.isEmpty {
            let chunk = String(v.suffix(4))
            v.removeLast(chunk.count)
            limbs[shift] = UInt32(chunk, radix: 16) ?? 0
            shift += 1
        }
        self.init(limbs)
    }

    public init(_ v: UInt64) {
        self.c = [
            UInt32(v & 0xFFFF),
            UInt32((v >> 16) & 0xFFFF),
            UInt32((v >> 32) & 0xFFFF),
            UInt32((v >> 48) & 0xFFFF),
            0,
        ]
    }

    public static let zero = ModN([0, 0, 0, 0, 0])
    public static let one = ModN([1, 0, 0, 0, 0])

    public var description: String {
        var s = "0x"
        var leading = true
        for i in stride(from: 4, through: 0, by: -1) {
            if leading && c[i] == 0 && i != 0 { continue }
            s += leading ? String(c[i], radix: 16) : String(format: "%04x", c[i])
            leading = false
        }
        return s
    }

    private func geModulus() -> Bool {
        for i in stride(from: 4, through: 0, by: -1) {
            if c[i] != Self.modulus[i] { return c[i] > Self.modulus[i] }
        }
        return true
    }

    private func subtractModulus() -> ModN {
        var out = c
        var borrow: UInt64 = 0
        for i in 0..<5 {
            let v = UInt64(out[i]) &- UInt64(Self.modulus[i]) &- borrow
            out[i] = UInt32(v & 0xFFFF)
            borrow = v >> 63
        }
        return ModN(out)
    }

    public static func add(_ a: ModN, _ b: ModN) -> ModN {
        var out = [UInt32](repeating: 0, count: 5)
        var carry: UInt64 = 0
        for i in 0..<5 {
            let v = UInt64(a.c[i]) + UInt64(b.c[i]) + carry
            out[i] = UInt32(v & 0xFFFF)
            carry = v >> 16
        }
        var r = ModN(out)
        if carry != 0 || r.geModulus() { r = r.subtractModulus() }
        return r
    }

    public static func sub(_ a: ModN, _ b: ModN) -> ModN {
        var out = [UInt32](repeating: 0, count: 5)
        var borrow: UInt64 = 0
        for i in 0..<5 {
            let v = UInt64(a.c[i]) &- UInt64(b.c[i]) &- borrow
            out[i] = UInt32(v & 0xFFFF)
            borrow = v >> 63
        }
        if borrow != 0 {
            // Add the modulus back (result was in [-n, 0)).
            var carry: UInt64 = 0
            for i in 0..<5 {
                let v = UInt64(out[i]) + UInt64(Self.modulus[i]) + carry
                out[i] = UInt32(v & 0xFFFF)
                carry = v >> 16
            }
        }
        return ModN(out)
    }

    /// Multiply by 2 modulo n (kernel uses the same rule).
    public static func dbl(_ a: ModN) -> ModN { add(a, a) }

    public static func addOne(_ a: ModN) -> ModN { add(a, .one) }

    /// Multiply via schoolbook product (10 limbs) and long division by n.
    public static func mul(_ a: ModN, _ b: ModN) -> ModN {
        var t = [UInt64](repeating: 0, count: 10)
        for i in 0..<5 {
            for j in 0..<5 {
                t[i + j] += UInt64(a.c[i]) * UInt64(b.c[j])
            }
        }
        // Convert partial sums to base-2^16 digits with carry propagation.
        var digits = [UInt64](repeating: 0, count: 10)
        var carry: UInt64 = 0
        for i in 0..<10 {
            let v = t[i] + carry
            digits[i] = v & 0xFFFF
            carry = v >> 16
        }
        // Long division: walk from the top, maintaining a remainder
        // as a base-2^16 integer (at most 6 limbs). For each digit,
        // remainder = remainder * 2^16 + digit; subtract n while >= n.
        var rem = [UInt64](repeating: 0, count: 6)
        for i in stride(from: 9, through: 0, by: -1) {
            // rem <<= 16, insert digit at the bottom.
            for j in stride(from: 5, through: 1, by: -1) {
                rem[j] = rem[j - 1]
            }
            rem[0] = digits[i]
            // rem < n * 2^16 + 2^16, so rem[5] (the part above
            // 2^80) is a good quotient estimate: subtract n * rem[5]
            // once, leaving rem < 2n, then subtract n at most once
            // more. (Subtracting n one at a time here took up to
            // 65536 iterations per digit -- ~150 ms per multiply.)
            if rem[5] != 0 {
                var sub = [UInt64](repeating: 0, count: 6)
                var carry: UInt64 = 0
                for j in 0..<5 {
                    let v = UInt64(Self.modulus[j]) * rem[5] + carry
                    sub[j] = v & 0xFFFF
                    carry = v >> 16
                }
                sub[5] = carry
                var borrow: UInt64 = 0
                for j in 0..<6 {
                    let v = rem[j] &- sub[j] &- borrow
                    rem[j] = v & 0xFFFF
                    borrow = v >> 63
                }
                // n * rem[5] <= rem[5] * 2^80 <= rem, so no borrow.
                precondition(borrow == 0)
            }
            while remGe(rem, Self.modulus) {
                var borrow: UInt64 = 0
                for j in 0..<5 {
                    let v = rem[j] &- UInt64(Self.modulus[j]) &- borrow
                    rem[j] = v & 0xFFFF
                    borrow = v >> 63
                }
                rem[5] = (rem[5] &- borrow) & 0xFFFF
            }
        }
        return ModN(rem.prefix(5).map { UInt32($0) })
    }

    private static func remGe(_ rem: [UInt64], _ mod: [UInt32]) -> Bool {
        if rem[5] != 0 { return true }
        for i in stride(from: 4, through: 0, by: -1) {
            if rem[i] != UInt64(mod[i]) { return rem[i] > UInt64(mod[i]) }
        }
        return true
    }

    public static func pow(_ base: ModN, _ exp: ModN) -> ModN {
        var result = ModN.one
        for i in stride(from: 4, through: 0, by: -1) {
            for bit in stride(from: 15, through: 0, by: -1) {
                result = mul(result, result)
                if (exp.c[i] >> bit) & 1 == 1 {
                    result = mul(result, base)
                }
            }
        }
        return result
    }

    /// Inverse via Fermat (n is prime): a^(n-2) mod n.
    public static func inv(_ a: ModN) -> ModN {
        precondition(a != .zero, "inverse of zero")
        // Subtract 2 from the modulus limbs to get n - 2.
        var exp = Self.modulus
        var borrow: UInt64 = 0
        for i in 0..<5 {
            let v = UInt64(exp[i]) &- (i == 0 ? 2 : 0) &- borrow
            exp[i] = UInt32(v & 0xFFFF)
            borrow = v >> 63
        }
        return pow(a, ModN(exp))
    }

    /// Convert a field element's limbs to a ModN (values < p, and n < p,
    /// so the kernel's mod-n reduced coefficients are already < n).
    public init(fe: FE) { self.c = fe.c }
}
