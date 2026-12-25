import Foundation
import Metal
import MetalRhoCore

func loadKernelSource() -> String {
    if let url = Bundle.module.url(forResource: "Kernel.metal", withExtension: nil),
       let s = try? String(contentsOf: url) {
        return s
    }
    for dir in [FileManager.default.currentDirectoryPath,
                URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().path] {
        let p = (dir as NSString).appendingPathComponent("Kernel.metal")
        if let s = try? String(contentsOfFile: p) { return s }
    }
    fatalError("Kernel.metal not found (Bundle.module or working directory)")
}

final class GPU {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let library: MTLLibrary
    private var pipelines: [String: MTLComputePipelineState] = [:]

    init() {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            fatalError("no Metal device")
        }
        guard let q = dev.makeCommandQueue() else { fatalError("no command queue") }
        self.device = dev
        self.queue = q
        // Prefer the precompiled metallib (runtime JIT of the large
        // walk kernel intermittently interrupts the compiler service);
        // fall back to compiling the source.
        var precompiled: MTLLibrary?
        if let url = Bundle.module.url(forResource: "Kernel.metallib", withExtension: nil),
           let data = try? Data(contentsOf: url) {
            data.withUnsafeBytes { raw in
                let dispatchData = DispatchData(bytes: raw)
                precompiled = try? dev.makeLibrary(data: dispatchData)
            }
        }
        if let precompiled {
            self.library = precompiled
        } else {
            do {
                self.library = try dev.makeLibrary(source: loadKernelSource(), options: nil)
            } catch {
                fatalError("compiling Kernel.metal: \(error)")
            }
        }
    }

    func pipeline(_ name: String) -> MTLComputePipelineState {
        if let p = pipelines[name] { return p }
        guard let fn = library.makeFunction(name: name) else {
            fatalError("kernel \(name) not found")
        }
        do {
            let p = try device.makeComputePipelineState(function: fn)
            pipelines[name] = p
            return p
        } catch {
            fatalError("pipeline \(name): \(error)")
        }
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

    func run(_ name: String, buffers: [MTLBuffer], args: [Any], threads: Int) {
        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipeline(name))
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
        let maxThreads = pipeline(name).maxTotalThreadsPerThreadgroup
        let group = maxThreads > 0 ? min(maxThreads, threads) : 32
        enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: group, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

}

func feLimbs(_ f: FE) -> [UInt32] { f.c }
func pointLimbs(_ p: AffinePoint) -> [UInt32] { p.x.c + p.y.c }

func makeBuffer<T>(_ gpu: GPU, _ values: [T]) -> MTLBuffer {
    var copy = values
    return gpu.buffer(Data(bytes: &copy, count: copy.count * MemoryLayout<T>.size))
}

func readFE(_ gpu: GPU, _ buf: MTLBuffer, at index: Int) -> FE {
    let ptr = buf.contents().bindMemory(to: UInt32.self, capacity: buf.length / 4)
    return FE(Array(UnsafeBufferPointer(start: ptr.advanced(by: index * 5), count: 5)))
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
    for (a, b) in mulPairs { aBuf += a.c; bBuf += b.c }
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
    let inBuf = invVals.flatMap { $0.c }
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
    let out = gpu.buffer(bytes: scalars.count * 10 * 4)
    gpu.run("test_scalar_mul",
            buffers: [makeBuffer(gpu, scalars), makeBuffer(gpu, pointLimbs(g)), out],
            args: [], threads: scalars.count)
    for (i, k) in scalars.enumerated() {
        let ptr = out.contents().bindMemory(to: UInt32.self, capacity: out.length / 4)
        let base = i * 10
        let got = AffinePoint(x: FE(Array(UnsafeBufferPointer(start: ptr.advanced(by: base), count: 5))),
                              y: FE(Array(UnsafeBufferPointer(start: ptr.advanced(by: base + 5), count: 5))))
        let want = AffinePoint.scalarMul(k, g)
        if got != want {
            throw GPUError.mismatch("scalar mul \(k)*G: gpu=\(got) cpu=\(want)")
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
func gpuTestWalkInvariant(_ gpu: GPU, threads: Int = 8, steps: Int = 32) throws {
    let g = AffinePoint(x: MetalRhoCore.generatorX, y: MetalRhoCore.generatorY)
    let secret: UInt64 = 987654321
    let target = AffinePoint.scalarMul(secret, g)
    let gBuf = makeBuffer(gpu, pointLimbs(g))
    let qBuf = makeBuffer(gpu, pointLimbs(target))
    let stateSize = 5 * 20 + 4
    let states = gpu.buffer(bytes: stateSize * threads)
    gpu.run("init_walks", buffers: [states, gBuf, qBuf], args: [UInt64(0xC0FFEE)],
            threads: threads)
    let staging = gpu.buffer(bytes: 80 * 1024)
    let counter = gpu.buffer(bytes: 4)
    gpu.run("walk", buffers: [states, gBuf, qBuf, staging, counter],
            args: [UInt64(0xC0FFEE), UInt32(steps), UInt32(30), UInt32(1024)],
            threads: threads)
    let ptr = states.contents().bindMemory(to: UInt32.self, capacity: states.length / 4)
    for tid in 0..<threads {
        let base = tid * (stateSize / 4)
        let x = FE(Array(UnsafeBufferPointer(start: ptr.advanced(by: base), count: 5)))
        let y = FE(Array(UnsafeBufferPointer(start: ptr.advanced(by: base + 5), count: 5)))
        let z = FE(Array(UnsafeBufferPointer(start: ptr.advanced(by: base + 10), count: 5)))
        let a = ModN(Array(UnsafeBufferPointer(start: ptr.advanced(by: base + 15), count: 5)))
        let b = ModN(Array(UnsafeBufferPointer(start: ptr.advanced(by: base + 20), count: 5)))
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

/// Run distinguished-point Pollard rho on the GPU until a verified
/// collision is found (or maxLaunches is reached).
func runMetalRho(gpu: GPU, target: AffinePoint, config: RhoConfig) throws -> RhoResult {
    let g = AffinePoint(x: MetalRhoCore.generatorX, y: MetalRhoCore.generatorY)
    let gBuf = makeBuffer(gpu, pointLimbs(g))
    let qBuf = makeBuffer(gpu, pointLimbs(target))

    // WalkState: 5 FE (20 bytes each) + seg UInt32 = 108 bytes.
    let stateSize = 5 * 20 + 4
    let states = gpu.buffer(bytes: stateSize * config.threads)
    gpu.run("init_walks", buffers: [states, gBuf, qBuf], args: [config.seed],
            threads: config.threads)

    let capacity = max(1024, min(1 << 20,
        config.threads * config.stepsPerLaunch * 4 / max(1, 1 << config.kBits)))
    let staging = gpu.buffer(bytes: 80 * capacity)
    let counter = gpu.buffer(bytes: 4)

    var db: [String: (x: FE, y: FE, a: ModN, b: ModN)] = [:]
    var totalSteps: UInt64 = 0
    var launches = 0
    var dpSeen = 0
    let startTime = Date()

    while launches < config.maxLaunches {
        if let limit = config.maxSeconds, Date().timeIntervalSince(startTime) >= limit { break }
        launches += 1
        // Reset the staging counter (host-side, shared memory).
        var zero: UInt32 = 0
        memcpy(counter.contents(), &zero, 4)
        gpu.run("walk",
                buffers: [states, gBuf, qBuf, staging, counter],
                args: [config.seed, UInt32(config.stepsPerLaunch),
                       UInt32(config.kBits), UInt32(capacity)],
                threads: config.threads)
        totalSteps += UInt64(config.threads * config.stepsPerLaunch)

        let count = counter.contents().bindMemory(to: UInt32.self, capacity: 1).pointee
        dpSeen += Int(count)
        if count > 0 {
            let ptr = staging.contents().bindMemory(to: UInt32.self, capacity: staging.length / 4)
            for idx in 0..<Int(count) {
                let base = idx * 20
                let entry = (x: FE(Array(UnsafeBufferPointer(start: ptr.advanced(by: base), count: 5))),
                             y: FE(Array(UnsafeBufferPointer(start: ptr.advanced(by: base + 5), count: 5))),
                             a: ModN(Array(UnsafeBufferPointer(start: ptr.advanced(by: base + 10), count: 5))),
                             b: ModN(Array(UnsafeBufferPointer(start: ptr.advanced(by: base + 15), count: 5))))
                let key = "\(entry.x.c)-\(entry.y.c)"
                if let prev = db[key] {
                    if (prev.a != entry.a || prev.b != entry.b),
                       let x = solveCollision((a: prev.a, b: prev.b),
                                              (a: entry.a, b: entry.b)),
                       AffinePoint.scalarMul(FE(x.c), g) == target {
                        return RhoResult(secret: FE(x.c), steps: totalSteps,
                                         launches: launches,
                                         distinguishedPoints: dpSeen)
                    }
                } else {
                    db[key] = entry
                }
            }
        }
        if launches % config.progressEvery == 0 {
            print("launch \(launches): \(totalSteps) steps, \(dpSeen) distinguished points, \(db.count) in DB")
        }
    }
    throw GPUError.mismatch("no collision within \(config.maxLaunches) launches (\(totalSteps) steps)")
}
