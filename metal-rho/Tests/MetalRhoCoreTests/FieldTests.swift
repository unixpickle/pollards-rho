import XCTest
@testable import MetalRhoCore

final class FieldTests: XCTestCase {
    func testMulVectors() {
        let vectors: [(String, String, String)] = [
            ("123456789abcdef", "ffffffffffffffffffbe", "fffffedcba98765431d0"),
            ("deadbeefcafebabe", "1111111111111111", "61c85791c9474ffe1ed5"),
            ("ffffffffffffffffffbd", "abcdef0123456789", "fffea86421fdb97530ad"),
            ("75bcd15", "3ade68b1", "1b13114fbff5385"),
            ("5555555555555555", "aaaaaaaaaaaaaaaa", "38e31c8038e38e38e380"),
        ]
        for (a, b, want) in vectors {
            XCTAssertEqual(FE.mul(FE(hex: a), FE(hex: b)), FE(hex: want), "\(a) * \(b)")
        }
    }

    func testInvVectors() {
        let vectors: [(String, String)] = [
            ("2", "7fffffffffffffffffe0"), ("3", "55555555555555555540"),
            ("123456789abcdef", "5dbde75b9580ccf83faf"),
            ("ffffffffffffffffffbe", "ffffffffffffffffffbe"),
            ("deadbeefcafebabe", "7f06c4c3559ac7935a59"),
        ]
        for (a, want) in vectors {
            XCTAssertEqual(FE.inv(FE(hex: a)), FE(hex: want), "inv(\(a))")
        }
    }

    func testAddSubRoundtrip() {
        let a = FE(hex: "123456789abcdef")
        let b = FE(hex: "deadbeefcafebabe")
        XCTAssertEqual(FE.add(FE.sub(a, b), b), a)
        XCTAssertEqual(FE.mul(a, FE.inv(a)), .one)
    }
}

final class CurveTests: XCTestCase {
    let g = AffinePoint(x: MetalRhoCore.generatorX, y: MetalRhoCore.generatorY)

    func testGeneratorOrder() {
        XCTAssertTrue(g.onCurve())
        XCTAssertTrue(AffinePoint.scalarMul(MetalRhoCore.groupOrder, g).isInfinity)
        let negG = AffinePoint(x: g.x, y: FE.neg(g.y))
        XCTAssertEqual(AffinePoint.scalarMul(FE(hex: "fffffffffe820ef79baa"), g), negG)
    }

    func testScalarMulDistributes() {
        let a = UInt64(123456789), b = UInt64(987654321)
        XCTAssertEqual(AffinePoint.scalarMul(a + b, g),
                       AffinePoint.add(AffinePoint.scalarMul(a, g), AffinePoint.scalarMul(b, g)))
    }

    func testAddAffineMatchesGeneric() {
        let base = AffinePoint.scalarMul(UInt64(0x123456789abcdef), g)
        let target = AffinePoint.scalarMul(UInt64(987654321), g)
        for z: UInt64 in [1, 2, 3, 12345] {
            let zFE = FE(z)
            let p = JPoint(x: FE.mul(base.x, FE.sq(zFE)),
                           y: FE.mul(base.y, FE.mul(FE.sq(zFE), zFE)), z: zFE)
            XCTAssertEqual(JPoint.addAffine(p, target.x, target.y).toAffine(),
                           JPoint.add(p, JPoint(x: target.x, y: target.y, z: .one)).toAffine())
            XCTAssertEqual(JPoint.addAffine(p, target.x, target.y).toAffine(),
                           AffinePoint.add(base, target))
        }
    }

    func testModN() {
        XCTAssertEqual(ModN.mul(ModN(hex: "fffffffffe820ef79baa"),
                                ModN(hex: "fffffffffe820ef79baa")), .one)
        let a = ModN(hex: "123456789abcdef"), b = ModN(hex: "abcdef0123456789")
        XCTAssertEqual(ModN.mul(ModN.mul(a, b), ModN.inv(a)), b)
    }
}
