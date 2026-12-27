import Foundation
import Metal
import MetalRhoCore

func loadKernelSource(_ resource: String) -> String {
    if let url = Bundle.module.url(forResource: "\(resource).metal", withExtension: nil),
       let s = try? String(contentsOf: url) {
        return s
    }
    for dir in [FileManager.default.currentDirectoryPath,
                URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().path] {
        let p = (dir as NSString).appendingPathComponent("\(resource).metal")
        if let s = try? String(contentsOfFile: p) { return s }
    }
    fatalError("\(resource).metal not found (Bundle.module or working directory)")
}

func loadMetalLibrary(_ device: MTLDevice, resource: String, sourceLoader: () -> String) -> MTLLibrary {
    // Prefer the precompiled metallib (runtime JIT of the large walk
    // kernel intermittently interrupts the compiler service); fall
    // back to compiling the source.
    if let url = Bundle.module.url(forResource: "\(resource).metallib", withExtension: nil),
       let data = try? Data(contentsOf: url) {
        var precompiled: MTLLibrary?
        data.withUnsafeBytes { raw in
            let dispatchData = DispatchData(bytes: raw)
            precompiled = try? device.makeLibrary(data: dispatchData)
        }
        if let precompiled { return precompiled }
    }
    do {
        return try device.makeLibrary(source: sourceLoader(), options: nil)
    } catch {
        fatalError("compiling \(resource).metal: \(error)")
    }
}

final class GPU {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let library: MTLLibrary
    let smallLibrary: MTLLibrary
    private var pipelines: [String: MTLComputePipelineState] = [:]
    private var smallPipelines: [String: MTLComputePipelineState] = [:]

    init() {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            fatalError("no Metal device")
        }
        guard let q = dev.makeCommandQueue() else { fatalError("no command queue") }
        self.device = dev
        self.queue = q
        self.library = loadMetalLibrary(dev, resource: "Kernel") { loadKernelSource("Kernel") }
        self.smallLibrary = loadMetalLibrary(dev, resource: "SmallKernel") { loadKernelSource("SmallKernel") }
    }

    private func makePipeline(_ name: String, library: MTLLibrary) -> MTLComputePipelineState {
        guard let fn = library.makeFunction(name: name) else {
            fatalError("kernel \(name) not found")
        }
        do {
            return try device.makeComputePipelineState(function: fn)
        } catch {
            fatalError("pipeline \(name): \(error)")
        }
    }

    func pipeline(_ name: String) -> MTLComputePipelineState {
        if let p = pipelines[name] { return p }
        let p = makePipeline(name, library: library)
        pipelines[name] = p
        return p
    }

    func smallPipeline(_ name: String) -> MTLComputePipelineState {
        if let p = smallPipelines[name] { return p }
        let p = makePipeline(name, library: smallLibrary)
        smallPipelines[name] = p
        return p
    }

    func buffer(_ data: Data) -> MTLBuffer {
        guard let b = device.makeBuffer(length: max(data.count, 1),
                                        options: .storageModeShared) else {
            fatalError("makeBuffer failed")
        }
        if data.count > 0 {
            data.withUnsafeBytes { memcpy(b.contents(), $0.baseAddress!, data.count) }
        }
        return b
    }

    func buffer(bytes: Int) -> MTLBuffer {
        guard let b = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            fatalError("makeBuffer failed")
        }
        return b
    }

    func run(_ name: String, buffers: [MTLBuffer], args: [Any], threads: Int,
             groupSize: Int? = nil, pipelineState: MTLComputePipelineState? = nil) {
        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipelineState ?? pipeline(name))
        for (i, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
        for (i, a) in args.enumerated() {
            switch a {
            case let v0 as UInt64:
                var v = v0
                enc.setBytes(&v, length: MemoryLayout<UInt64>.size, index: buffers.count + i)
            case let v0 as UInt32:
                var v = v0
                enc.setBytes(&v, length: MemoryLayout<UInt32>.size, index: buffers.count + i)
            default: fatalError("unsupported kernel arg")
            }
        }
        let maxThreads = (pipelineState ?? pipeline(name)).maxTotalThreadsPerThreadgroup
        let group: Int
        if let groupSize {
            group = groupSize
        } else {
            // Largest power-of-two threadgroup that fits the pipeline
            // limit and divides the thread count (maxTotalThreadsPer-
            // Threadgroup need not divide `threads`, e.g. 448).
            var g = 1
            let cap = maxThreads > 0 ? maxThreads : 32
            while g * 2 <= cap { g *= 2 }
            while threads % g != 0 { g /= 2 }
            group = g
        }
        precondition(threads % group == 0, "thread count \(threads) not a multiple of group \(group)")
        enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: group, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    func runSmall(_ name: String, buffers: [MTLBuffer], args: [Any], threads: Int,
                  groupSize: Int? = nil) {
        run(name, buffers: buffers, args: args, threads: threads,
            groupSize: groupSize, pipelineState: smallPipeline(name))
    }

}

// GPU field elements are three base-2^32 limbs; the host oracle uses
// five base-2^16 limbs. These helpers convert at the GPU boundary.
func gpuLimbs(_ f: FE) -> [UInt32] {
    [f.c[0] | (f.c[1] << 16), f.c[2] | (f.c[3] << 16), f.c[4]]
}
func pointLimbs(_ p: AffinePoint) -> [UInt32] { gpuLimbs(p.x) + gpuLimbs(p.y) }

/// Host 16-bit limbs for a GPU field element at `offset` (3 words).
func unpackFE32(_ ptr: UnsafePointer<UInt32>, at offset: Int) -> FE {
    FE([ptr[offset] & 0xFFFF, ptr[offset] >> 16,
        ptr[offset + 1] & 0xFFFF, ptr[offset + 1] >> 16,
        ptr[offset + 2] & 0xFFFF])
}
func unpackModN32(_ ptr: UnsafePointer<UInt32>, at offset: Int) -> ModN {
    ModN([ptr[offset] & 0xFFFF, ptr[offset] >> 16,
          ptr[offset + 1] & 0xFFFF, ptr[offset + 1] >> 16,
          ptr[offset + 2] & 0xFFFF])
}

// GPU layout sizes: a WalkState is 5 FE (12 words) + seg UInt32 = 64
// bytes; a staged DPEntry is 4 FE (12 words) = 48 bytes.
let gpuStateSize = 5 * 12 + 4
let gpuStateWords = 16
let gpuDPEntryWords = 12
let gpuDPEntrySize = 48

func makeBuffer<T>(_ gpu: GPU, _ values: [T]) -> MTLBuffer {
    var copy = values
    return gpu.buffer(Data(bytes: &copy, count: copy.count * MemoryLayout<T>.size))
}

func readFE(_ gpu: GPU, _ buf: MTLBuffer, at index: Int) -> FE {
    let ptr = buf.contents().bindMemory(to: UInt32.self, capacity: buf.length / 4)
    return unpackFE32(ptr, at: index * 3)
}

// MARK: - GPU self-tests against the Swift core

enum GPUError: Error { case mismatch(String) }

func gpuTestField(_ gpu: GPU) throws {
    let mulPairs: [(FE, FE)] = [
        (FE(hex: "123456789abcdef"), FE(hex: "ffffffffffffffffffbe")),
        (FE(hex: "deadbeefcafebabe"), FE(hex: "1111111111111111")),
        (FE(hex: "ffffffffffffffffffbd"), FE(hex: "abcdef0123456789")),
        (FE(UInt64(123456789)), FE(UInt64(987654321))),
        (FE(hex: "5555555555555555"), FE(hex: "aaaaaaaaaaaaaaaa")),
    ]
    var aBuf: [UInt32] = [], bBuf: [UInt32] = []
    for (a, b) in mulPairs { aBuf += gpuLimbs(a); bBuf += gpuLimbs(b) }
    let out = gpu.buffer(bytes: aBuf.count * 4)
    gpu.run("test_field_mul", buffers: [makeBuffer(gpu, aBuf), makeBuffer(gpu, bBuf), out],
            args: [], threads: mulPairs.count)
    for (i, (a, b)) in mulPairs.enumerated() {
        let got = readFE(gpu, out, at: i)
        if got != FE.mul(a, b) {
            throw GPUError.mismatch("field mul \(a) * \(b): gpu=\(got) cpu=\(FE.mul(a, b))")
        }
    }

    let invVals: [FE] = [FE(UInt64(2)), FE(UInt64(3)), FE(hex: "123456789abcdef"),
                         FE(hex: "ffffffffffffffffffbe"), FE(hex: "deadbeefcafebabe")]
    let inBuf = invVals.flatMap { gpuLimbs($0) }
    let invOut = gpu.buffer(bytes: inBuf.count * 4)
    gpu.run("test_field_inv", buffers: [makeBuffer(gpu, inBuf), invOut], args: [], threads: invVals.count)
    for (i, a) in invVals.enumerated() {
        let got = readFE(gpu, invOut, at: i)
        if got != FE.inv(a) {
            throw GPUError.mismatch("field inv \(a): gpu=\(got) cpu=\(FE.inv(a))")
        }
    }
}

func gpuTestScalarMul(_ gpu: GPU) throws {
    let scalars: [UInt64] = [1, 2, 3, 123456789, 0x123456789abcdef, 987654321]
    let g = AffinePoint(x: MetalRhoCore.generatorX, y: MetalRhoCore.generatorY)
    let out = gpu.buffer(bytes: scalars.count * 6 * 4)
    gpu.run("test_scalar_mul",
            buffers: [makeBuffer(gpu, scalars), makeBuffer(gpu, pointLimbs(g)), out],
            args: [], threads: scalars.count)
    for (i, k) in scalars.enumerated() {
        let ptr = out.contents().bindMemory(to: UInt32.self, capacity: out.length / 4)
        let base = i * 6
        let got = AffinePoint(x: unpackFE32(ptr, at: base),
                              y: unpackFE32(ptr, at: base + 3))
        let want = AffinePoint.scalarMul(k, g)
        if got != want {
            throw GPUError.mismatch("scalar mul \(k)*G: gpu=\(got) cpu=\(want)")
        }
    }
}

/// Test the GPU j_add_affine against the host generic JPoint.add on
/// Jacobian (Z != 1) representations of a base point.
func gpuTestAddAffine(_ gpu: GPU) throws {
    let g = AffinePoint(x: MetalRhoCore.generatorX, y: MetalRhoCore.generatorY)
    let secret: UInt64 = 987654321
    let target = AffinePoint.scalarMul(secret, g)
    let base = AffinePoint.scalarMul(0x123456789abcdef, g)
    var pin: [UInt32] = [], qin: [UInt32] = []
    for z: UInt64 in [1, 2, 3, 12345] {
        let zFE = FE(z)
        pin += gpuLimbs(FE.mul(base.x, FE.sq(zFE)))
        pin += gpuLimbs(FE.mul(base.y, FE.mul(FE.sq(zFE), zFE)))
        pin += gpuLimbs(zFE)
        qin += gpuLimbs(target.x)
        qin += gpuLimbs(target.y)
    }
    let out = gpu.buffer(bytes: 4 * 7 * 4)
    gpu.run("test_add_affine", buffers: [makeBuffer(gpu, pin), makeBuffer(gpu, qin), out],
            args: [], threads: 4)
    let ptr = out.contents().bindMemory(to: UInt32.self, capacity: out.length / 4)
    for i in 0..<4 {
        let got = AffinePoint(
            x: unpackFE32(ptr, at: i * 7),
            y: unpackFE32(ptr, at: i * 7 + 3),
            isInfinity: ptr[i * 7 + 6] != 0)
        let want = AffinePoint.add(base, target)
        if got != want {
            throw GPUError.mismatch("add_affine z=\([1, 2, 3, 12345][i]): gpu=\(got) want=\(want)")
        }
    }
}

// MARK: - Distinguished-point rho runner

struct RhoConfig {
    var threads: Int = 1024
    var stepsPerLaunch: Int = 256
    var kBits: Int = 20
    var seed: UInt64 = 0xC0FFEE
    var maxLaunches: Int = Int.max
    var maxSeconds: Double? = nil
    var progressEvery: Int = 100
    /// Batch-inversion walk (walk_batch). nil = auto: use it when the
    /// thread count is a multiple of 32, else fall back to walk.
    var useBatch: Bool? = nil
    /// Threadgroup size for walk_batch (power of two, <= 256); default 128.
    /// Measured best on the M2 Max; smaller groups are slower than the
    /// single-walk kernel because one lane's Fermat inversion
    /// serializes the threadgroup at every step.
    var groupSize: Int = 128
    /// Checkpoint file. When set, state is saved every
    /// `checkpointEveryLaunches` launches (and on graceful exit /
    /// interrupt), and an existing file is auto-resumed unless
    /// `freshStart` is set.
    var checkpointPath: String? = nil
    var checkpointEveryLaunches: Int = 1000
    /// Explicit `--resume`: error out instead of starting fresh when
    /// no checkpoint file exists.
    var resume: Bool = false
    var freshStart: Bool = false
}

/// DB key for a distinguished point.
func dpKey(x: FE, y: FE) -> String { "\(x.c)-\(y.c)" }

/// Human-readable duration, e.g. "2d 3h", "1h 12m", "45s".
func formatDuration(_ seconds: Double) -> String {
    let total = max(0, seconds)
    if total >= 86_400 {
        return "\(Int(total / 86_400))d \(Int(total.truncatingRemainder(dividingBy: 86_400) / 3_600))h"
    }
    if total >= 3_600 {
        return "\(Int(total / 3_600))h \(Int(total.truncatingRemainder(dividingBy: 3_600) / 60))m"
    }
    if total >= 60 {
        return "\(Int(total / 60))m \(Int(total.truncatingRemainder(dividingBy: 60)))s"
    }
    return "\(Int(total))s"
}

/// Settable from a DispatchSource signal handler; checked once per
/// launch so a checkpoint can be saved before exiting on ^C.
final class InterruptFlag {
    private let lock = NSLock()
    private var _requested = false
    func request() { lock.lock(); _requested = true; lock.unlock() }
    var isRequested: Bool { lock.lock(); defer { lock.unlock() }; return _requested }
}

struct RhoResult {
    let secret: FE
    let steps: UInt64
    let launches: Int
    let distinguishedPoints: Int
}

/// Solve a distinguished-point collision: given two representations
/// of the same point, return x with Q = x*G, or nil if degenerate.
func solveCollision(_ prev: (a: ModN, b: ModN), _ entry: (a: ModN, b: ModN)) -> ModN? {
    let den = ModN.sub(entry.b, prev.b) // b2 - b1
    if den == .zero { return nil }
    return ModN.mul(ModN.sub(prev.a, entry.a), ModN.inv(den))
}

/// Representation-invariant test: run the walk kernel with k large
/// (no distinguished points expected) and verify on the host that
/// every thread's affine point equals a*G + b*Q for its coefficients.
/// This validates the GPU step function, coefficient updates, and
/// affine-x partition without needing a sqrt(n) collision.
func gpuTestWalkInvariant(_ gpu: GPU, threads: Int = 8, steps: Int = 32, useBatch: Bool = false, secret: UInt64 = 987654321, groupSize: Int = 32) throws {
    let g = AffinePoint(x: MetalRhoCore.generatorX, y: MetalRhoCore.generatorY)
    let target = AffinePoint.scalarMul(secret, g)
    let gBuf = makeBuffer(gpu, pointLimbs(g))
    let qBuf = makeBuffer(gpu, pointLimbs(target))
    let stateSize = gpuStateSize
    let states = gpu.buffer(bytes: stateSize * threads)
    gpu.run("init_walks", buffers: [states, gBuf, qBuf], args: [UInt64(0xC0FFEE)],
            threads: threads)
    let staging = gpu.buffer(bytes: gpuDPEntrySize * 1024)
    let counter = gpu.buffer(bytes: 4)
    if useBatch {
        precondition(threads % groupSize == 0, "batch invariant: threads \(threads) not a multiple of group \(groupSize)")
        gpu.run("walk_batch", buffers: [states, gBuf, qBuf, staging, counter],
                args: [UInt64(0xC0FFEE), UInt32(steps), UInt32(30), UInt32(1024), UInt32(groupSize)],
                threads: threads, groupSize: groupSize)
    } else {
        gpu.run("walk", buffers: [states, gBuf, qBuf, staging, counter],
                args: [UInt64(0xC0FFEE), UInt32(steps), UInt32(30), UInt32(1024)],
                threads: threads)
    }
    let ptr = states.contents().bindMemory(to: UInt32.self, capacity: states.length / 4)
    for tid in 0..<threads {
        let base = tid * gpuStateWords
        let x = unpackFE32(ptr, at: base)
        let y = unpackFE32(ptr, at: base + 3)
        let z = unpackFE32(ptr, at: base + 6)
        let a = unpackModN32(ptr, at: base + 9)
        let b = unpackModN32(ptr, at: base + 12)
        let zinv = FE.inv(z)
        let zinv2 = FE.sq(zinv)
        let affine = AffinePoint(x: FE.mul(x, zinv2), y: FE.mul(y, FE.mul(zinv2, zinv)))
        let want = AffinePoint.add(AffinePoint.scalarMul(FE(a.c), g),
                                   AffinePoint.scalarMul(FE(b.c), target))
        if affine != want {
            throw GPUError.mismatch("walk invariant thread \(tid): got \(affine), want \(want)")
        }
    }
}

/// DP-staging test: run several launches of persistent walk states at
/// a small k (many distinguished points per launch, frequent DP
/// restarts), drain the staging buffer exactly like `runMetalRho`,
/// and verify on the host that every staged entry satisfies
/// a*G + b*Q == (x, y). Duplicates are classified: identical
/// representations are suspicious (they should not recur), while
/// differing representations must yield the planted secret. This
/// exercises the DP staging path that `gpuTestWalkInvariant` misses
/// (it uses k=30, so no distinguished points are ever staged).
func gpuTestDPStaging(_ gpu: GPU, target: AffinePoint, threads: Int = 128, steps: Int = 256,
                      kBits: Int = 8, launches: Int = 100,
                      useBatch: Bool = true, groupSize: Int = 128) throws {
    let g = AffinePoint(x: MetalRhoCore.generatorX, y: MetalRhoCore.generatorY)
    let gBuf = makeBuffer(gpu, pointLimbs(g))
    let qBuf = makeBuffer(gpu, pointLimbs(target))
    let stateSize = gpuStateSize
    let states = gpu.buffer(bytes: stateSize * threads)
    gpu.run("init_walks", buffers: [states, gBuf, qBuf], args: [UInt64(0xC0FFEE)],
            threads: threads)
    let capacity = 16384
    let staging = gpu.buffer(bytes: gpuDPEntrySize * capacity)
    let counter = gpu.buffer(bytes: 4)
    var db: [String: (x: FE, y: FE, a: ModN, b: ModN)] = [:]
    var staged = 0
    var identicalDupes = 0
    var solvedDupes = 0
    for launch in 1...launches {
        var zero: UInt32 = 0
        memcpy(counter.contents(), &zero, 4)
        if useBatch {
            precondition(threads % groupSize == 0,
                         "DP staging: threads \(threads) not a multiple of group \(groupSize)")
            gpu.run("walk_batch", buffers: [states, gBuf, qBuf, staging, counter],
                    args: [UInt64(0xC0FFEE), UInt32(steps), UInt32(kBits),
                           UInt32(capacity), UInt32(groupSize)],
                    threads: threads, groupSize: groupSize)
        } else {
            gpu.run("walk", buffers: [states, gBuf, qBuf, staging, counter],
                    args: [UInt64(0xC0FFEE), UInt32(steps), UInt32(kBits),
                           UInt32(capacity)],
                    threads: threads)
        }
        let count = counter.contents().bindMemory(to: UInt32.self, capacity: 1).pointee
        guard count <= UInt32(capacity) else {
            throw GPUError.mismatch("DP staging launch \(launch): count \(count) exceeds capacity \(capacity)")
        }
        staged += Int(count)
        guard count > 0 else { continue }
        let ptr = staging.contents().bindMemory(to: UInt32.self, capacity: staging.length / 4)
        for idx in 0..<Int(count) {
            let base = idx * gpuDPEntryWords
            let entry = (x: unpackFE32(ptr, at: base),
                         y: unpackFE32(ptr, at: base + 3),
                         a: unpackModN32(ptr, at: base + 6),
                         b: unpackModN32(ptr, at: base + 9))
            if !AffinePoint(x: entry.x, y: entry.y).onCurve() {
                throw GPUError.mismatch("DP staging launch \(launch) idx \(idx): staged point off curve: (\(entry.x), \(entry.y))")
            }
            let rep = AffinePoint.add(AffinePoint.scalarMul(FE(entry.a.c), g),
                                      AffinePoint.scalarMul(FE(entry.b.c), target))
            if rep != AffinePoint(x: entry.x, y: entry.y) {
                throw GPUError.mismatch("DP staging launch \(launch) idx \(idx): staged rep a=\(entry.a) b=\(entry.b) gives \(rep), staged point (\(entry.x), \(entry.y))")
            }
            let key = dpKey(x: entry.x, y: entry.y)
            if let prev = db[key] {
                if prev.a == entry.a && prev.b == entry.b {
                    identicalDupes += 1
                    print("DP staging: identical duplicate at launch \(launch): (\(entry.x), \(entry.y)) a=\(entry.a) b=\(entry.b)")
                } else if let solved = solveCollision((a: prev.a, b: prev.b),
                                                     (a: entry.a, b: entry.b)),
                          AffinePoint.scalarMul(FE(solved.c), g) == target {
                    solvedDupes += 1
                    print("DP staging: genuine collision at launch \(launch), secret \(solved)")
                } else {
                    throw GPUError.mismatch("DP staging launch \(launch): duplicate with differing reps did not solve: prev a=\(prev.a) b=\(prev.b), entry a=\(entry.a) b=\(entry.b)")
                }
            } else {
                db[key] = entry
            }
        }
    }
    // Final walk-state invariant after DP restarts.
    let ptr = states.contents().bindMemory(to: UInt32.self, capacity: states.length / 4)
    for tid in 0..<threads {
        let base = tid * gpuStateWords
        let x = unpackFE32(ptr, at: base)
        let y = unpackFE32(ptr, at: base + 3)
        let z = unpackFE32(ptr, at: base + 6)
        let a = unpackModN32(ptr, at: base + 9)
        let b = unpackModN32(ptr, at: base + 12)
        guard !z.isZero() else { throw GPUError.mismatch("DP staging: thread \(tid) ended at infinity") }
        let zinv = FE.inv(z)
        let zinv2 = FE.sq(zinv)
        let affine = AffinePoint(x: FE.mul(x, zinv2), y: FE.mul(y, FE.mul(zinv2, zinv)))
        let want = AffinePoint.add(AffinePoint.scalarMul(FE(a.c), g),
                                   AffinePoint.scalarMul(FE(b.c), target))
        if affine != want {
            throw GPUError.mismatch("DP staging final state thread \(tid): got \(affine), want \(want)")
        }
    }
    print("DP staging (\(useBatch ? "batch group \(groupSize)" : "single"), \(launches) launches): \(staged) staged, \(db.count) in DB, \(identicalDupes) identical duplicates, \(solvedDupes) genuine collisions")
}

/// Determinism check for `walk_batch`: the same seed, thread count,
/// and launch count must always produce identical final walk states
/// and DP counts. The pre-d1483e8 single-barrier scan race made the
/// kernel nondeterministic (corrupting Z inversions), which silently
/// degraded a production run; this catches a recurrence.
func gpuTestBatchDeterminism(_ gpu: GPU, threads: Int = 32768, steps: Int = 256,
                             kBits: Int = 20, launches: Int = 200) throws {
    let g = AffinePoint(x: MetalRhoCore.generatorX, y: MetalRhoCore.generatorY)
    let target = AffinePoint.scalarMul(UInt64(987654321), g)
    let gBuf = makeBuffer(gpu, pointLimbs(g))
    let qBuf = makeBuffer(gpu, pointLimbs(target))
    let stateSize = gpuStateSize
    let capacity = 16384
    var runs: [Data] = []
    var counts: [UInt32] = []
    for _ in 0..<2 {
        let states = gpu.buffer(bytes: stateSize * threads)
        gpu.run("init_walks", buffers: [states, gBuf, qBuf], args: [UInt64(0xC0FFEE)],
                threads: threads)
        let staging = gpu.buffer(bytes: gpuDPEntrySize * capacity)
        let counter = gpu.buffer(bytes: 4)
        var totalCount: UInt32 = 0
        for _ in 1...launches {
            var zero: UInt32 = 0
            memcpy(counter.contents(), &zero, 4)
            gpu.run("walk_batch", buffers: [states, gBuf, qBuf, staging, counter],
                    args: [UInt64(0xC0FFEE), UInt32(steps), UInt32(kBits),
                           UInt32(capacity), UInt32(128)],
                    threads: threads, groupSize: 128)
            totalCount += counter.contents().bindMemory(to: UInt32.self, capacity: 1).pointee
        }
        runs.append(Data(bytes: states.contents(), count: states.length))
        counts.append(totalCount)
    }
    guard runs[0] == runs[1], counts[0] == counts[1] else {
        throw GPUError.mismatch("walk_batch nondeterministic: DP counts \(counts), final states differ")
    }
    print("GPU walk_batch determinism (\(threads) threads, \(launches) launches, \(counts[0]) DPs): PASS")
}

/// Run distinguished-point Pollard rho on the GPU until a verified
/// collision is found (or maxLaunches is reached).
func runMetalRho(gpu: GPU, target: AffinePoint, config: RhoConfig) throws -> RhoResult {
    let g = AffinePoint(x: MetalRhoCore.generatorX, y: MetalRhoCore.generatorY)
    // Q == -G makes every make_start(s, G, Q) the identity, so all
    // walks would break immediately and never progress.
    precondition(target != AffinePoint(x: g.x, y: FE.neg(g.y)), "target is -G")
    let gBuf = makeBuffer(gpu, pointLimbs(g))
    let qBuf = makeBuffer(gpu, pointLimbs(target))

    // WalkState: 5 FE (12 bytes each) + seg UInt32 = 64 bytes.
    let stateSize = gpuStateSize
    let capacity = max(1024, min(1 << 20,
        config.threads * config.stepsPerLaunch * 4 / max(1, 1 << config.kBits)))
    let staging = gpu.buffer(bytes: gpuDPEntrySize * capacity)
    let counter = gpu.buffer(bytes: 4)

    var db: [String: (x: FE, y: FE, a: ModN, b: ModN)] = [:]
    var totalSteps: UInt64 = 0
    var launches = 0
    var dpSeen = 0

    // Restore from a checkpoint, or initialize fresh walks. A
    // checkpoint is only valid for the same seed, thread count, k,
    // and target x; stepsPerLaunch / group size are chunking and
    // dispatch choices, so they may differ on resume.
    let states: MTLBuffer
    if let path = config.checkpointPath {
        let exists = FileManager.default.fileExists(atPath: path)
        if config.resume && !exists {
            throw GPUError.mismatch("no checkpoint at \(path) to resume from")
        }
        if !config.freshStart && exists {
            let ck = try RhoCheckpoint.decoded(Data(contentsOf: URL(fileURLWithPath: path)))
            guard ck.seed == config.seed, ck.threads == UInt32(config.threads),
                  ck.kBits == UInt32(config.kBits), ck.targetX == target.x else {
                throw GPUError.mismatch("checkpoint at \(path) does not match current seed/threads/k/target; use --fresh to discard it")
            }
            if ck.stepsPerLaunch != UInt32(config.stepsPerLaunch) {
                print("note: checkpoint used stepsPerLaunch \(ck.stepsPerLaunch), resuming with \(config.stepsPerLaunch)")
            }
            states = gpu.buffer(ck.states)
            for entry in ck.entries {
                db[dpKey(x: entry.x, y: entry.y)] = (x: entry.x, y: entry.y, a: entry.a, b: entry.b)
            }
            totalSteps = ck.totalSteps
            launches = Int(ck.launches)
            dpSeen = Int(ck.dpSeen)
            print("resumed from \(path): launch \(launches), \(totalSteps) steps, \(db.count) distinguished points in DB")
        } else {
            if config.freshStart { try? FileManager.default.removeItem(atPath: path) }
            states = gpu.buffer(bytes: stateSize * config.threads)
            gpu.run("init_walks", buffers: [states, gBuf, qBuf], args: [config.seed],
                    threads: config.threads)
        }
    } else {
        states = gpu.buffer(bytes: stateSize * config.threads)
        gpu.run("init_walks", buffers: [states, gBuf, qBuf], args: [config.seed],
                threads: config.threads)
    }
    let sessionStart = Date()
    let sessionStartSteps = totalSteps

    var lastCheckpointLaunch = -1
    func saveCheckpoint() throws {
        guard let path = config.checkpointPath, launches != lastCheckpointLaunch else { return }
        lastCheckpointLaunch = launches
        let ck = RhoCheckpoint(seed: config.seed, threads: UInt32(config.threads),
                               stepsPerLaunch: UInt32(config.stepsPerLaunch),
                               kBits: UInt32(config.kBits),
                               groupSize: UInt32(config.groupSize),
                               targetX: target.x, totalSteps: totalSteps,
                               launches: UInt64(launches), dpSeen: UInt64(dpSeen),
                               states: Data(bytes: states.contents(), count: states.length),
                               entries: Array(db.values).map { CheckpointEntry(x: $0.x, y: $0.y, a: $0.a, b: $0.b) })
        try ck.encoded().write(to: URL(fileURLWithPath: path), options: [.atomic])
        print("checkpoint saved: \(path) (launch \(launches), \(totalSteps) steps, \(db.count) DPs)")
    }

    // Interrupt handling only matters when there is a checkpoint to
    // save; without one, the default ^C kill is fine.
    let interrupt = InterruptFlag()
    var signalSources: [DispatchSourceSignal] = []
    if config.checkpointPath != nil {
        for sig in [SIGINT, SIGTERM] {
            let source = DispatchSource.makeSignalSource(signal: sig, queue: DispatchQueue.global())
            source.setEventHandler { interrupt.request() }
            source.resume()
            signalSources.append(source)
        }
    }
    defer { signalSources.forEach { $0.cancel() } }

    while launches < config.maxLaunches {
        if interrupt.isRequested {
            try saveCheckpoint()
            throw GPUError.mismatch("interrupted; checkpoint saved to \(config.checkpointPath ?? "")")
        }
        if let limit = config.maxSeconds, Date().timeIntervalSince(sessionStart) >= limit { break }
        launches += 1
        // Reset the staging counter (host-side, shared memory).
        var zero: UInt32 = 0
        memcpy(counter.contents(), &zero, 4)
        let useBatch = config.useBatch ?? (config.threads >= 32 && config.threads % 32 == 0)
        if useBatch {
            // Use the requested group size when it is a power of two
            // dividing the thread count; otherwise fall back to the
            // largest such size <= 128 (best measured throughput).
            var group = config.groupSize
            if group < 1 || group > 256 || (group & (group - 1)) != 0
                || config.threads % group != 0 {
                group = 1
                while group * 2 <= 128 && config.threads % (group * 2) == 0 {
                    group *= 2
                }
            }
            gpu.run("walk_batch",
                    buffers: [states, gBuf, qBuf, staging, counter],
                    args: [config.seed, UInt32(config.stepsPerLaunch),
                           UInt32(config.kBits), UInt32(capacity),
                           UInt32(group)],
                    threads: config.threads, groupSize: group)
        } else {
            gpu.run("walk",
                    buffers: [states, gBuf, qBuf, staging, counter],
                    args: [config.seed, UInt32(config.stepsPerLaunch),
                           UInt32(config.kBits), UInt32(capacity)],
                    threads: config.threads)
        }
        totalSteps += UInt64(config.threads * config.stepsPerLaunch)

        var count = counter.contents().bindMemory(to: UInt32.self, capacity: 1).pointee
        // The kernel increments the counter even when idx >= capacity
        // (the entry is then dropped). Never read past the staging
        // buffer; a clamped launch signals a dropped-DP overflow.
        if count > UInt32(capacity) {
            print("warning: launch \(launches): \(count) distinguished points exceed staging capacity \(capacity); \(count - UInt32(capacity)) dropped")
            count = UInt32(capacity)
        }
        dpSeen += Int(count)
        if count > 0 {
            let ptr = staging.contents().bindMemory(to: UInt32.self, capacity: staging.length / 4)
            for idx in 0..<Int(count) {
                let base = idx * gpuDPEntryWords
                let entry = (x: unpackFE32(ptr, at: base),
                             y: unpackFE32(ptr, at: base + 3),
                             a: unpackModN32(ptr, at: base + 6),
                             b: unpackModN32(ptr, at: base + 9))
                let key = dpKey(x: entry.x, y: entry.y)
                if let prev = db[key] {
                    if (prev.a != entry.a || prev.b != entry.b),
                       let x = solveCollision((a: prev.a, b: prev.b),
                                              (a: entry.a, b: entry.b)),
                       AffinePoint.scalarMul(FE(x.c), g) == target {
                        if let path = config.checkpointPath {
                            try? FileManager.default.removeItem(atPath: path)
                        }
                        return RhoResult(secret: FE(x.c), steps: totalSteps,
                                         launches: launches,
                                         distinguishedPoints: dpSeen)
                    }
                } else {
                    db[key] = entry
                }
            }
        }
        if config.progressEvery > 0 && launches % config.progressEvery == 0 {
            var line = "launch \(launches): \(totalSteps) steps, \(dpSeen) distinguished points, \(db.count) in DB"
            let elapsed = Date().timeIntervalSince(sessionStart)
            let sessionSteps = Double(totalSteps - sessionStartSteps)
            if elapsed >= 5 && sessionSteps > 0 {
                let rate = sessionSteps / elapsed
                let median = RhoEstimates.medianRemainingSteps(Double(totalSteps))
                let mean = RhoEstimates.meanRemainingSteps(Double(totalSteps))
                line += String(format: ", %.1f Msteps/s, ETA median %@, mean %@",
                               rate / 1e6, formatDuration(median / rate),
                               formatDuration(mean / rate))
            }
            print(line)
        }
        if let path = config.checkpointPath, launches % max(1, config.checkpointEveryLaunches) == 0 {
            try saveCheckpoint()
        }
    }
    // Loop ended on maxLaunches / maxSeconds: keep the work done.
    try saveCheckpoint()
    throw GPUError.mismatch("no collision within \(config.maxLaunches) launches (\(totalSteps) steps)")
}
