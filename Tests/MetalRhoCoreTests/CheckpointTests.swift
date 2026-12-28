import XCTest
@testable import MetalRhoCore

final class CheckpointTests: XCTestCase {
    private func makeCheckpoint() -> RhoCheckpoint {
        RhoCheckpoint(
            seed: 0xC0FFEE,
            threads: 4,
            stepsPerLaunch: 256,
            kBits: 20,
            groupSize: 128,
            targetX: FE(hex: "bca72040092f75d698eb"),
            totalSteps: 123_456_789,
            launches: 987,
            dpSeen: 12_345,
            states: Data(count: 4 * RhoCheckpoint.stateSize),
            entries: [
                CheckpointEntry(x: FE(UInt64(1)), y: FE(UInt64(2)),
                                a: ModN(UInt64(3)), b: ModN(UInt64(4))),
                CheckpointEntry(x: FE(hex: "fffffffffffffffe"), y: FE(hex: "123456789abcdef"),
                                a: ModN(hex: "fffffffffe820ef79baa"), b: ModN(UInt64(0xdeadbeef))),
            ])
    }

    func testRoundTrip() throws {
        let original = makeCheckpoint()
        let decoded = try RhoCheckpoint.decoded(original.encoded())
        XCTAssertEqual(decoded, original)
    }

    func testEmptyDatabaseRoundTrip() throws {
        var ck = makeCheckpoint()
        ck.entries = []
        XCTAssertEqual(try RhoCheckpoint.decoded(ck.encoded()), ck)
    }

    func testTruncatedDataRejected() {
        var data = makeCheckpoint().encoded()
        data.removeLast(4)
        XCTAssertThrowsError(try RhoCheckpoint.decoded(data)) { error in
            XCTAssertTrue(error is CheckpointError)
        }
    }

    func testBadMagicRejected() {
        var data = makeCheckpoint().encoded()
        data[data.startIndex] = 0x00
        XCTAssertThrowsError(try RhoCheckpoint.decoded(data))
    }

    func testBadVersionRejected() {
        var data = makeCheckpoint().encoded()
        data[data.index(data.startIndex, offsetBy: 4)] = 0x63 // version 99
        XCTAssertThrowsError(try RhoCheckpoint.decoded(data))
    }

    func testTrailingBytesRejected() {
        var data = makeCheckpoint().encoded()
        data.append(0)
        XCTAssertThrowsError(try RhoCheckpoint.decoded(data))
    }

    func testWrongStateLengthRejected() throws {
        var ck = makeCheckpoint()
        ck.states = Data(count: 3 * RhoCheckpoint.stateSize)
        XCTAssertThrowsError(try RhoCheckpoint.decoded(ck.encoded()))
    }
}

final class EstimateTests: XCTestCase {
    private func assertRel(_ got: Double, _ want: Double, _ tol: Double = 1e-12) {
        XCTAssertLessThan(abs(got - want) / want, tol, "\(got) vs \(want)")
    }

    func testUnconditionalMeanAndMedian() {
        let n = RhoEstimates.groupOrder
        assertRel(RhoEstimates.meanRemainingSteps(0), sqrt(Double.pi * n / 4))
        assertRel(RhoEstimates.medianRemainingSteps(0), sqrt(n * log(2)))
        XCTAssertEqual(RhoEstimates.survival(0), 1)
        XCTAssertEqual(RhoEstimates.probabilityFound(0), 0)
    }

    func testMedianHalvesConditionalSurvival() {
        for k in [0.0, 1e11, 5e11, 1e12, 2e12] {
            let m = RhoEstimates.medianRemainingSteps(k)
            XCTAssertGreaterThan(m, 0)
            assertRel(RhoEstimates.survival(k + m), 0.5 * RhoEstimates.survival(k), 1e-9)
        }
    }

    func testMeanMatchesNumericalIntegration() {
        // Mean remaining = integral of the conditional survival
        // S(k+t)/S(k) over t. Simpson's rule on a log-spaced grid.
        for k in [0.0, 5e11, 2e12] {
            let s0 = RhoEstimates.survival(k)
            var sum = 0.0
            var prevT = 0.0
            var prevF = 1.0
            let steps = 2000
            for i in 1...steps {
                let t = 6e12 * Double(i) / Double(steps)
                let f = RhoEstimates.survival(k + t) / s0
                sum += (t - prevT) * (prevF + f) / 2
                prevT = t
                prevF = f
            }
            assertRel(RhoEstimates.meanRemainingSteps(k), sum, 1e-4)
        }
    }

    func testRemainingDecreasesAndMeanExceedsMedian() {
        var prevMean = Double.infinity
        var prevMedian = Double.infinity
        for k in [0.0, 1e11, 5e11, 1e12, 2e12, 4e12] {
            let mean = RhoEstimates.meanRemainingSteps(k)
            let median = RhoEstimates.medianRemainingSteps(k)
            XCTAssertLessThan(mean, prevMean)
            XCTAssertLessThan(median, prevMedian)
            XCTAssertGreaterThan(mean, median) // right-skewed tail
            prevMean = mean
            prevMedian = median
        }
    }
}
