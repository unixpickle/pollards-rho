import XCTest
@testable import MetalRhoCore

final class SmallCurveTests: XCTestCase {
    func testMulVectors() {
        let vectors: [(UInt64, UInt64, UInt64)] = [
            (123456789, 987654321, 90125496742),
            (1099511627790, 1099511627790, 1),
            (1099511627775, 12345, 1099511430271),
            (999999937, 777777777, 794686691305),
        ]
        for (a, b, want) in vectors {
            XCTAssertEqual(SmallCurve.mul(a, b), want, "\(a) * \(b)")
        }
    }

    func testInvVectors() {
        for (a, want) in [(2, 549755813896), (3, 733007751861),
                          (123456789, 431129446174), (1099511627790, 1099511627790)] {
            XCTAssertEqual(SmallCurve.inv(UInt64(a)), UInt64(want))
        }
    }

    func testGeneratorAndSecret() {
        let g = SmallPoint.generator()
        XCTAssertEqual(g, SmallPoint(x: 229790179828, y: 777927629953))
        XCTAssertTrue(g.onCurve())
        XCTAssertTrue(SmallPoint.scalarMul(SmallCurve.subgroupOrder, g).isInfinity)
        XCTAssertEqual(SmallPoint.scalarMul(123456789, g),
                       SmallPoint(x: 88734810363, y: 693890458373))
    }

    func testAddAffineMatchesGeneric() {
        let pairs: [((UInt64, UInt64), (UInt64, UInt64))] = [
            ((70, 2068754615), (292, 884465323311)),
            ((434, 70082968422), (411, 1081611813861)),
            ((392, 992191500817), (34, 753453208682)),
            ((131, 105842855592), (61, 745123933734)),
        ]
        for ((px, py), (qx, qy)) in pairs {
            // Test both affine (z=1) and Jacobian (z=3, 12345) forms of P.
            for z: UInt64 in [1, 3, 12345] {
                let p = SmallJPoint(x: SmallCurve.mul(px, SmallCurve.sq(z)),
                                    y: SmallCurve.mul(py, SmallCurve.mul(SmallCurve.sq(z), z)),
                                    z: z)
                let generic = SmallJPoint.add(p, SmallJPoint(x: qx, y: qy, z: 1)).toAffine()
                let specialized = SmallJPoint.addAffine(p, qx, qy).toAffine()
                XCTAssertEqual(specialized, generic)
                XCTAssertEqual(specialized, SmallPoint.add(SmallPoint(x: px, y: py),
                                                        SmallPoint(x: qx, y: qy)))
            }
        }
    }
}
