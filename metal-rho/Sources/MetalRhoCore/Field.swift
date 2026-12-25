import Foundation

/// Field element of F_p for the ecdlp-80 curve, p = 2^80 - 65.
///
/// Stored as five base-2^16 limbs, least significant first. This mirrors
/// the Metal kernel exactly (Metal has no 128-bit integer type, and
/// 16-bit limbs keep every schoolbook partial product inside UInt64).
/// Reduction exploits 2^80 ≡ 65 (mod p).
public struct FE: Equatable, Hashable, CustomStringConvertible {
    public var c: [UInt32] // exactly 5 limbs, each < 65536

    public init(_ limbs: [UInt32]) {
        precondition(limbs.count == 5, "FE needs exactly 5 limbs")
        self.c = limbs
    }

    public init() { self.c = [0, 0, 0, 0, 0] }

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

    /// Build from a UInt64 (value must be < 2^64).
    public init(_ v: UInt64) {
        self.c = [
            UInt32(v & 0xFFFF),
            UInt32((v >> 16) & 0xFFFF),
            UInt32((v >> 32) & 0xFFFF),
            UInt32((v >> 48) & 0xFFFF),
            0,
        ]
    }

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

    public static let modulus = FE([0xFFBF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF])
    public static let zero = FE()
    public static let one = FE([1, 0, 0, 0, 0])
    /// p - 2 = 2^80 - 67, exponent for Fermat inversion.
    public static let pMinus2 = FE([0xFFBD, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF])

    public func isZero() -> Bool { c.allSatisfy { $0 == 0 } }

    /// Lexicographic >= against the modulus.
    public func geModulus() -> Bool {
        for i in stride(from: 4, through: 0, by: -1) {
            if c[i] != MetalRhoCore.modulusLimbs[i] {
                return c[i] > MetalRhoCore.modulusLimbs[i]
            }
        }
        return true // equal
    }

    func subtractModulus() -> FE {
        var out = c
        var borrow: UInt64 = 0
        for i in 0..<5 {
            let v = UInt64(out[i]) &- UInt64(MetalRhoCore.modulusLimbs[i]) &- borrow
            out[i] = UInt32(v & 0xFFFF)
            borrow = v >> 63 // 1 when the subtraction underflowed
        }
        return FE(out)
    }

    public static func add(_ a: FE, _ b: FE) -> FE {
        var out = [UInt32](repeating: 0, count: 5)
        var carry: UInt64 = 0
        for i in 0..<5 {
            let v = UInt64(a.c[i]) + UInt64(b.c[i]) + carry
            out[i] = UInt32(v & 0xFFFF)
            carry = v >> 16
        }
        if carry != 0 {
            // Carry out of the top limb is carry * 2^80 ≡ carry * 65.
            var c2: UInt64 = carry * 65
            for i in 0..<5 {
                let v = UInt64(out[i]) + c2
                out[i] = UInt32(v & 0xFFFF)
                c2 = v >> 16
            }
            // c2 can only be 0 or 1 here (carry <= 1, value < 2^80 + 65).
            if c2 != 0 {
                // Add 2^80 ≡ 65 once more; loop below reduces mod p.
                var c3: UInt64 = 65
                for i in 0..<5 {
                    let v = UInt64(out[i]) + c3
                    out[i] = UInt32(v & 0xFFFF)
                    c3 = v >> 16
                }
            }
        }
        var r = FE(out)
        while r.geModulus() { r = r.subtractModulus() }
        return r
    }

    public static func sub(_ a: FE, _ b: FE) -> FE {
        var out = [UInt32](repeating: 0, count: 5)
        var borrow: UInt64 = 0
        var underflow = false
        for i in 0..<5 {
            let v = UInt64(a.c[i]) &- UInt64(b.c[i]) &- borrow
            out[i] = UInt32(v & 0xFFFF)
            borrow = v >> 63
            if i == 4 { underflow = borrow == 1 }
        }
        var r = FE(out)
        if underflow {
            // out == a - b + 2^80; want a - b + p == out - 65.
            // out >= 2^80 - p + 1 == 66, so this never underflows.
            var borrow65: UInt64 = 65
            for i in 0..<5 {
                let v = UInt64(r.c[i]) &- borrow65
                r.c[i] = UInt32(v & 0xFFFF)
                borrow65 = v >> 63
            }
        }
        return r
    }

    public static func neg(_ a: FE) -> FE {
        if a.isZero() { return a }
        return sub(modulus, a)
    }

    /// Reduce a 160-bit value given as 10 base-2^16 limbs.
    public static func reduce10(_ inLimbs: [UInt32]) -> FE {
        var limbs = inLimbs // 10 limbs
        // Fold bits >= 80 repeatedly: value = low + 65 * high.
        for _ in 0..<4 {
            if limbs[5..<10].allSatisfy({ $0 == 0 }) { break }
            var high65 = [UInt32](repeating: 0, count: 5)
            var carry: UInt64 = 0
            for i in 0..<5 {
                let v = UInt64(limbs[5 + i]) * 65 + carry
                high65[i] = UInt32(v & 0xFFFF)
                carry = v >> 16
            }
            // `carry` still holds the overflow of 65*high (up to 65);
            // it represents carry * 2^80 and must be folded on the
            // next pass, not dropped.
            let highCarry = carry
            var out = [UInt32](repeating: 0, count: 5)
            carry = 0
            for i in 0..<5 {
                let v = UInt64(limbs[i]) + UInt64(high65[i]) + carry
                out[i] = UInt32(v & 0xFFFF)
                carry = v >> 16
            }
            limbs = out + [UInt32((carry + highCarry) & 0xFFFF), 0, 0, 0, 0]
        }
        var r = FE(Array(limbs.prefix(5)))
        while r.geModulus() { r = r.subtractModulus() }
        return r
    }

    public static func mul(_ a: FE, _ b: FE) -> FE {
        var t = [UInt64](repeating: 0, count: 10)
        for i in 0..<5 {
            for j in 0..<5 {
                t[i + j] += UInt64(a.c[i]) * UInt64(b.c[j])
            }
        }
        var r = [UInt32](repeating: 0, count: 10)
        var carry: UInt64 = 0
        for i in 0..<10 {
            let v = t[i] + carry
            r[i] = UInt32(v & 0xFFFF)
            carry = v >> 16
        }
        return reduce10(r)
    }

    public static func mulSmall(_ a: FE, _ k: UInt32) -> FE {
        var r = [UInt32](repeating: 0, count: 5)
        var carry: UInt64 = 0
        for i in 0..<5 {
            let v = UInt64(a.c[i]) * UInt64(k) + carry
            r[i] = UInt32(v & 0xFFFF)
            carry = v >> 16
        }
        var out = FE(r)
        // carry can be nonzero only for k <= 8 here (carry < 512); fold it
        // back as carry * 2^80 ≡ carry * 65.
        if carry != 0 {
            out = FE.add(out, FE(UInt64(carry * 65)))
        }
        while out.geModulus() { out = out.subtractModulus() }
        return out
    }

    public static func sq(_ a: FE) -> FE { mul(a, a) }

    /// Raise to an 80-bit exponent given as FE limbs, MSB first.
    public static func pow(_ base: FE, _ exp: FE) -> FE {
        var result = FE.one
        for i in stride(from: 4, through: 0, by: -1) {
            for bit in stride(from: 15, through: 0, by: -1) {
                result = sq(result)
                if (exp.c[i] >> bit) & 1 == 1 {
                    result = mul(result, base)
                }
            }
        }
        return result
    }

    public static func inv(_ a: FE) -> FE {
        precondition(!a.isZero(), "inverse of zero")
        return pow(a, pMinus2)
    }
}

public enum MetalRhoCore {
    public static let modulusLimbs: [UInt32] = [0xFFBF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF]
    public static let groupOrder = FE(hex: "fffffffffe820ef79bab")
    public static let aCoeff = FE([0xFFBC, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF]) // -3 mod p
    public static let bCoeff = FE(UInt64(5))
    public static let generatorX = FE(UInt64(7))
    public static let generatorY = FE(hex: "1112b53010172edf2664")
}
