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

    // Python-generated reference vectors (seed 42): (a, b, a*b mod n,
    // b^-1 mod n). ModN.mul/inv are only exercised on genuine rho
    // collisions, so a bug here would silently drop solutions.
    func testModNVectors() {
        let vectors: [(String, String, String, String)] = [
            ("6671c80317fa3b1799e", "3eb146685257bdd640fc", "522c8463e98c6d4b9184", "98248a02cd45a830877e"),
            ("bc8923b8c1e9392456df", "bd9cad3c2d6d1a3d1fa8", "324634b526c8ee3d0484", "73936979c51199163dc4"),
            ("16418b9d2434e465e151", "8226c031199972a846a", "56287243e76fc5e111e4", "3588987511b75098067d"),
            ("37f817fc695a07a0ca6f", "9a1d815ef6d13b8faa19", "8578eda7495730477470", "f43dee4acf870032e0c4"),
            ("32e78fadc1a606cb0fb4", "b38aa65ed389b74d0fb2", "7f5119311e6826719b82", "9d2dde5f657665117cc5"),
            ("386e6b65a6a48b8148f7", "473796da1dac72ff5d2b", "3ab417424d52829e51d1", "93e03c31b4bb6ad26a01"),
            ("1a9de8a774bcf36d58c", "28dfce4a2bbdc241330c", "afcc077f2be901ef13a4", "94ad18ba572678678552"),
            ("571a6c307511b2b9437b", "371e27cd81304722938a", "8dc9cddc1b9d648c194d", "e81c23ba4945e38820f0"),
            ("562bc37459eef50bea64", "614217be31111a2a73ee", "c2bb5968e8767e04b3a2", "cef3cacfc35d94fd0fe"),
            ("d8f55be6128e18c26798", "43b79a8dca03580d7b72", "423eb2885e2bb69855f1", "bf8fdf37ca817555c4db"),
            ("bacf0b1f9163ce9ff580", "1ff489463e85759cde67", "1e267706ee7f10151d9b", "a78f03e59bdafba4fcb1"),
            ("60e7ec1b8ca1f91e1d4d", "4b0d8d5288f1142c3fe9", "98d8add3d6b94e5a3226", "3c0a9bb1fcecc715ce51"),
            ("9e57a0ee89aed453dd33", "5c94dc98d2c1e2acf730", "c5052c5912c5b3f1fe95", "e1d19ea90b69ed1592a5"),
            ("b45e3139d32c93cd59c0", "a9480bbb259911ce5dd3", "58ac1913195de8aea6fb", "59194f3e2ba1baf1f2d2"),
            ("4a15c5e7ce8a3a578a8f", "daf6146d3f31fc377a4d", "757d8d87c0f6a9bfb76", "e4316ceab43a8c72869"),
            ("19dbddd1dfb23b982ef9", "741247294739614ff3d8", "d63e94bea7e5dcb8a990", "469daaa5d794bc08d319"),
            ("5d65d58842dea2bc3730", "5af35ec42e0829a3b2ea", "f6fb45190ca160cfc51", "7714ca0bb53b29871f86"),
            ("4458ab9099a435a240af", "aefcefc89849b3aa7eff", "c5ca26e2c6135dbac20e", "714de3a5cda96f1e8ad3"),
            ("9bf012476f57a5e5a5ac", "88bd2bcfbe01a28defe4", "710f8aa69d1127d13118", "5ff41d38979f07aee812"),
            ("29d43eabedcbbaa80dd5", "451b6123fdf77656af73", "790399500f0eb264b8e1", "44facd2083f5216dd098"),
            ("a3d7ece66fa2fd5166e7", "38388e944239b02b61c5", "55b71ee0559b921492bd", "d0c306842948f20808b4"),
            ("d7c55304317faf42e130", "e51c6a7ee39c4b032cd", "2a7dea6f4124d21bed9a", "397cad437c4d0e1b0be2"),
            ("837d261a7ab3aa2e4fa", "66b250c187fcce177b4f", "d8dbfcd758882d55f794", "a77c1431c28757824fb8"),
            ("360210f1bc81448aaa9f", "9132f16287e4e9c349e1", "37e7f9a30fe4ad18271", "1163c76f34c597a9c239"),
            ("508eb7c93acfe059a0ef", "7fcda7cad415366eb170", "540ca7537999ab7570fb", "68a63f96c02b9a6d4b02"),
            ("ea1fe27a984d654821d1", "2493757750a9a491f0b3", "cf20ff2abf9fe5c9e243", "2e082881ce4fd35a5ee4"),
            ("3f2223bed01d43cf2fdf", "89fa8fb5d27bbeb7991a", "2df05eb194acdaece0b6", "ad68b74fec0dd0d14489"),
            ("95a7bf3c4c06434308bd", "9562e5d7b8756dadd6c8", "e6a69d621b5b88aa6c10", "33719d5c2985508c310e"),
            ("38255cabcc97663f1c98", "2369ff5e9ff0ff50bde5", "31f68915b53dcd686d1f", "deb76a0dacf0a50e62f0"),
            ("17457e570ddf827050a9", "dc710c0fd195c17af08b", "80ba2c57ef18b8478cad", "9e1cfcafeb3a6286dd17"),
            ("a0a027209bdf1c11f736", "ae34cac5b68c28f49482", "14f7cbfd904525d35d27", "89a4116aa9e4df3f2fc0"),
            ("104398ae43346c12ace9", "988c61b1cd2262801c46", "f732a9591dca262d5e76", "8c1ee08eb584a17731e7"),
            ("877477d21e02ff01cf9a", "8da0f89897b9405caced", "3773eef368975a78a4cb", "1d4ea57f2dd797632d69"),
            ("2f0f143262fdc5c0eee", "1d53b88139b9ae270da8", "8b26ceae9eefb20de1db", "ae08e5980fdaa9dfe1c8"),
            ("8976e2817efdae849218", "c4c2444ea7c8c0398711", "4f47194c87d201a3cf9a", "3b5692c873cd32f4c1c9"),
            ("1c8e5715bd6fa4161294", "287d6f4cc69a4b22d309", "e8852666d849c5f06024", "b4e7c6b6ec5e9a51289d"),
            ("f42d00d4af5974273ca4", "b83ce037e5edb8db0673", "c8fa669ba6b5b7f26e12", "c00a164be8c7fa43df4b"),
            ("8026f8cda88b436d76e3", "81f72dbc2134c30ff46f", "acd20bc254d893178817", "a6a5c836379e89676bc4"),
            ("deda1b3dbd5ce9a1fa70", "d7774c66e0a8a013ac6f", "f90de3c9bd18171b16c6", "3d6508802cd3cf046a04"),
            ("9be581f631d4a39231a8", "5fb82720797d32ebd68a", "66679f1d928722264e7f", "555777dda77a989154d3"),
        ]
        for (a, b, wantMul, wantInv) in vectors {
            XCTAssertEqual(ModN.mul(ModN(hex: a), ModN(hex: b)), ModN(hex: wantMul), "\(a) * \(b)")
            XCTAssertEqual(ModN.inv(ModN(hex: b)), ModN(hex: wantInv), "inv(\(b))")
        }
    }
}
