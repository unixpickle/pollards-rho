import Foundation
import Metal
import MetalRhoCore

// End-to-end rho on the small test curve (subgroup order q ~ 2^31.5,
// expected ~48k steps), used to verify the GPU walk, distinguished
// points, collision solving, and verification in seconds.

func qMul(_ a: UInt64, _ b: UInt64) -> UInt64 { (a * b) % SmallCurve.subgroupOrder }
func qSub(_ a: UInt64, _ b: UInt64) -> UInt64 {
    a >= b ? a - b : a + SmallCurve.subgroupOrder - b
}
func qInv(_ a: UInt64) -> UInt64 {
    // Fermat; q is prime.
    var result: UInt64 = 1, b = a, e = SmallCurve.subgroupOrder - 2
    while e != 0 {
        if e & 1 != 0 { result = qMul(result, b) }
        b = qMul(b, b)
        e >>= 1
    }
    return result
}

struct SmallConfig {
    var threads: Int = 64
    var stepsPerLaunch: Int = 32
    var kBits: Int = 8
    var seed: UInt64 = 0xC0FFEE
    var useBatch: Bool = false
    var groupSize: Int = 32
    var maxLaunches: Int = 100_000
}

func gpuTestSmallAddAffine(_ gpu: GPU) throws {
    let pairs: [((UInt64, UInt64), (UInt64, UInt64))] = [
        ((70, 2068754615), (292, 884465323311)),
        ((434, 70082968422), (411, 1081611813861)),
        ((392, 992191500817), (34, 753453208682)),
        ((131, 105842855592), (61, 745123933734)),
    ]
    var pin: [UInt64] = [], qin: [UInt64] = []
    for ((px, py), (qx, qy)) in pairs {
        pin += [px, py, 1]
        qin += [qx, qy]
    }
    let out = gpu.buffer(bytes: pairs.count * 3 * 8)
    gpu.runSmall("test_add_affine", buffers: [makeBuffer(gpu, pin), makeBuffer(gpu, qin), out],
                 args: [], threads: pairs.count)
    let ptr = out.contents().bindMemory(to: UInt64.self, capacity: out.length / 8)
    for (i, ((px, py), (qx, qy))) in pairs.enumerated() {
        let got = SmallPoint(x: ptr[i * 3], y: ptr[i * 3 + 1], isInfinity: ptr[i * 3 + 2] != 0)
        let want = SmallJPoint.addAffine(SmallJPoint(x: px, y: py, z: 1), qx, qy).toAffine()
        if got != want {
            throw GPUError.mismatch("small add_affine \(i): gpu=\(got) want=\(want)")
        }
    }
}

/// Test s_add_affine on Jacobian (Z != 1) representations of P0 = a*G + b*Q.
func gpuTestSmallAddAffineJacobian(_ gpu: GPU) throws {
    let g = SmallPoint.generator()
    let secret: UInt64 = 987654321
    let target = SmallPoint.scalarMul(secret, g)
    let a: UInt64 = 898020735, b: UInt64 = 898020735
    let p0 = SmallPoint.add(SmallPoint.scalarMul(a, g), SmallPoint.scalarMul(b, target))
    var pin: [UInt64] = [], qin: [UInt64] = []
    for z: UInt64 in [1, 2, 3, 12345, 1099511627790] {
        pin += [SmallCurve.mul(p0.x, SmallCurve.sq(z)),
                SmallCurve.mul(p0.y, SmallCurve.mul(SmallCurve.sq(z), z)), z]
        qin += [target.x, target.y]
    }
    let out = gpu.buffer(bytes: 5 * 3 * 8)
    gpu.runSmall("test_add_affine", buffers: [makeBuffer(gpu, pin), makeBuffer(gpu, qin), out],
                 args: [], threads: 5)
    let ptr = out.contents().bindMemory(to: UInt64.self, capacity: out.length / 8)
    let want = SmallPoint.add(p0, target)
    for i in 0..<5 {
        let got = SmallPoint(x: ptr[i * 3], y: ptr[i * 3 + 1], isInfinity: ptr[i * 3 + 2] != 0)
        if got != want {
            throw GPUError.mismatch("add_affine Jacobian z=\([1, 2, 3, 12345, 1099511627790][i]): gpu=\(got) want=\(want) (p0=\(p0))")
        }
    }
}

/// Verify every thread's affine point equals a*G + b*Q for its stored
/// coefficients after a walk with k large enough that no distinguished
/// points are expected. Catches step-function and coefficient bugs
/// without needing a sqrt(q) collision.
func gpuTestSmallWalkInvariant(_ gpu: GPU, threads: Int = 8, steps: Int = 32) throws {
    for stepCount in [0, 1, 2, 3, 4, 5, 8, 16, steps] {
        try checkSmallWalkInvariant(gpu, threads: threads, steps: stepCount)
    }
    // Batch variant at group 128 (4 warps): exposes scan-barrier races
    // that a single-warp group cannot.
    try checkSmallWalkInvariant(gpu, threads: 128, steps: 64, useBatch: true, groupSize: 128)
    print("GPU small walk_batch invariant (group 128): PASS")
}

func checkSmallWalkInvariant(_ gpu: GPU, threads: Int, steps: Int, useBatch: Bool = false, groupSize: Int = 32) throws {
    let g = SmallPoint.generator()
    let secret: UInt64 = 987654321
    let target = SmallPoint.scalarMul(secret, g)
    let gBuf = makeBuffer(gpu, [g.x, g.y])
    let qBuf = makeBuffer(gpu, [target.x, target.y])
    let states = gpu.buffer(bytes: 48 * threads)
    gpu.runSmall("init_walks", buffers: [states, gBuf, qBuf], args: [UInt64(0xC0FFEE)],
                 threads: threads)
    let staging = gpu.buffer(bytes: 32 * 1024)
    let counter = gpu.buffer(bytes: 4)
    if useBatch {
        precondition(threads % groupSize == 0, "small batch invariant: threads \(threads) not a multiple of group \(groupSize)")
        gpu.runSmall("walk_batch", buffers: [states, gBuf, qBuf, staging, counter],
                     args: [UInt64(0xC0FFEE), UInt32(steps), UInt32(30), UInt32(1024), UInt32(groupSize)],
                     threads: threads, groupSize: groupSize)
    } else {
        gpu.runSmall("walk", buffers: [states, gBuf, qBuf, staging, counter],
                     args: [UInt64(0xC0FFEE), UInt32(steps), UInt32(30), UInt32(1024)],
                     threads: threads)
    }
    let ptr = states.contents().bindMemory(to: UInt64.self, capacity: states.length / 8)
    for tid in 0..<threads {
        let base = tid * 6
        let (x, y, z, a, b) = (ptr[base], ptr[base + 1], ptr[base + 2], ptr[base + 3], ptr[base + 4])
        let got: SmallPoint
        if z == 0 {
            got = .infinity
        } else {
            let zinv = SmallCurve.inv(z), zinv2 = SmallCurve.sq(zinv)
            got = SmallPoint(x: SmallCurve.mul(x, zinv2),
                             y: SmallCurve.mul(y, SmallCurve.mul(zinv2, zinv)))
        }
        let want = SmallPoint.add(SmallPoint.scalarMul(a, g), SmallPoint.scalarMul(b, target))
        if got != want {
            throw GPUError.mismatch("small walk invariant steps=\(steps) thread \(tid): got \(got) (a=\(a), b=\(b), z=\(z)), want \(want)")
        }
    }
}

func runSmallRho(gpu: GPU, secret: UInt64, config: SmallConfig) throws -> (found: UInt64, steps: UInt64, launches: Int, dps: Int) {
    let g = SmallPoint.generator()
    let target = SmallPoint.scalarMul(secret, g)
    // secret == q-1 makes target == -G: every start point is the
    // identity and the walks would never progress.
    precondition(target != SmallPoint(x: g.x, y: SmallCurve.neg(g.y)), "secret is q-1 (target is -G)")
    let gBuf = makeBuffer(gpu, [g.x, g.y])
    let qBuf = makeBuffer(gpu, [target.x, target.y])
    precondition(config.threads % config.groupSize == 0 || !config.useBatch)
    let states = gpu.buffer(bytes: 48 * config.threads)
    gpu.runSmall("init_walks", buffers: [states, gBuf, qBuf], args: [config.seed],
                 threads: config.threads)
    let capacity = max(1024, min(1 << 20,
                                 config.threads * config.stepsPerLaunch * 4 / (1 << config.kBits)))
    let staging = gpu.buffer(bytes: 32 * capacity)
    let counter = gpu.buffer(bytes: 4)
    var db: [String: (a: UInt64, b: UInt64)] = [:]
    var totalSteps: UInt64 = 0
    var launches = 0
    var dpSeen = 0
    while launches < config.maxLaunches {
        launches += 1
        var zero: UInt32 = 0
        memcpy(counter.contents(), &zero, 4)
        if config.useBatch {
            gpu.runSmall("walk_batch",
                         buffers: [states, gBuf, qBuf, staging, counter],
                         args: [config.seed, UInt32(config.stepsPerLaunch),
                                UInt32(config.kBits), UInt32(capacity),
                                UInt32(config.groupSize)],
                         threads: config.threads, groupSize: config.groupSize)
        } else {
            gpu.runSmall("walk",
                         buffers: [states, gBuf, qBuf, staging, counter],
                         args: [config.seed, UInt32(config.stepsPerLaunch),
                                UInt32(config.kBits), UInt32(capacity)],
                         threads: config.threads)
        }
        totalSteps += UInt64(config.threads * config.stepsPerLaunch)
        var count = counter.contents().bindMemory(to: UInt32.self, capacity: 1).pointee
        // Kernel increments the counter even when idx >= capacity
        // (entry dropped); never read past the staging buffer.
        if count > UInt32(capacity) {
            print("warning: launch \(launches): \(count) distinguished points exceed staging capacity \(capacity); \(count - UInt32(capacity)) dropped")
            count = UInt32(capacity)
        }
        dpSeen += Int(count)
        let ptr = staging.contents().bindMemory(to: UInt64.self, capacity: staging.length / 8)
        for idx in 0..<Int(count) {
            let e = (x: ptr[idx * 4], y: ptr[idx * 4 + 1],
                              a: ptr[idx * 4 + 2], b: ptr[idx * 4 + 3])
            let key = "\(e.x)-\(e.y)"
            if let prev = db[key] {
                if prev.a != e.a || prev.b != e.b {
                    let den = qSub(e.b, prev.b)
                    if den != 0 {
                        let x = qMul(qSub(prev.a, e.a), qInv(den))
                        if SmallPoint.scalarMul(x, g) == target {
                            return (x, totalSteps, launches, dpSeen)
                        }
                    }
                }
            } else {
                db[key] = (a: e.a, b: e.b)
            }
        }
    }
    throw GPUError.mismatch("small rho: no collision in \(config.maxLaunches) launches")
}
