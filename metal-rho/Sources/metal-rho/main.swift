import Foundation
import MetalRhoCore

let usage = """
Usage: metal-rho [--selftest] [--q <hex>] [--threads N] [--steps N] [--k N]
                 [--seed N] [--max-launches N] [--bench <seconds>]
                 [--checkpoint <path>] [--resume <path>] [--fresh]

  --selftest        Run CPU + GPU arithmetic tests and a small-secret
                    end-to-end GPU rho solve (exits nonzero on failure).
  --q <hex>         Target public key x-coordinate (default: fetch today's
                    ecdlp-80 Q from https://ecdlp.live/api/curve/ecdlp-80).
                    The y-coordinate is recovered from the curve equation.
  --bench <sec>     Benchmark throughput for <sec> seconds (does not solve).
  --checkpoint <p>  Save a resumable checkpoint to <p> every
                    --checkpoint-every launches (default 1000), on
                    --max-launches/--bench exit, and on ^C/SIGTERM.
                    An existing checkpoint is auto-resumed.
  --resume <p>      Resume from the checkpoint at <p> (errors if none).
                    Checkpointing continues to <p>.
  --fresh           Discard any existing checkpoint and start from scratch.
  --checkpoint-every N
                    Checkpoint interval in launches (default 1000).
"""

func parseArgs(_ args: [String]) -> (flags: Set<String>, values: [String: String]) {
    var flags = Set<String>()
    var values: [String: String] = [:]
    var i = 1
    while i < args.count {
        let a = args[i]
        if a.hasPrefix("--") {
            if i + 1 < args.count && !args[i + 1].hasPrefix("--") {
                values[a] = args[i + 1]
                i += 2
            } else {
                flags.insert(a)
                i += 1
            }
        } else {
            i += 1
        }
    }
    return (flags, values)
}

func recoverY(x: FE) -> FE {
    let rhs = FE.add(
        FE.add(FE.mul(FE.sq(x), x), FE.mul(MetalRhoCore.aCoeff, x)),
        MetalRhoCore.bCoeff)
    // p ≡ 3 (mod 4): one square root candidate is rhs^((p+1)/4).
    // (p+1)/4 = 2^78 - 16: limbs [0xFFF0, 0xFFFF, 0xFFFF, 0xFFFF, 0x3FFF].
    let exp = FE([0xFFF0, 0xFFFF, 0xFFFF, 0xFFFF, 0x3FFF])
    let y = FE.pow(rhs, exp)
    precondition(FE.sq(y) == rhs, "x is not on the curve")
    return y
}

func fetchTarget() throws -> AffinePoint {
    let url = URL(string: "https://ecdlp.live/api/curve/ecdlp-80")!
    let data = try Data(contentsOf: url)
    guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
          let curve = json["curve"] as? [String: Any],
          let pub = curve["publicKey"] as? [String: Any],
          let xHex = pub["xHex"] as? String else {
        throw NSError(domain: "metal-rho", code: 1,
                      userInfo: [NSLocalizedDescriptionKey: "could not parse curve API response"])
    }
    let x = FE(hex: xHex)
    return AffinePoint(x: x, y: recoverY(x: x))
}

func cpuSelfTest() {
    let g = AffinePoint(x: MetalRhoCore.generatorX, y: MetalRhoCore.generatorY)
    precondition(g.onCurve(), "G not on curve")
    precondition(AffinePoint.scalarMul(MetalRhoCore.groupOrder, g).isInfinity, "n*G != O")
    let negG = AffinePoint(x: g.x, y: FE.neg(g.y))
    precondition(AffinePoint.scalarMul(FE(hex: "fffffffffe820ef79baa"), g) == negG,
                 "(n-1)*G != -G")
    // Python reference vectors.
    let mulVectors: [(String, String, String)] = [
        ("123456789abcdef", "ffffffffffffffffffbe", "fffffedcba98765431d0"),
        ("deadbeefcafebabe", "1111111111111111", "61c85791c9474ffe1ed5"),
        ("ffffffffffffffffffbd", "abcdef0123456789", "fffea86421fdb97530ad"),
        ("75bcd15", "3ade68b1", "1b13114fbff5385"),
        ("5555555555555555", "aaaaaaaaaaaaaaaa", "38e31c8038e38e38e380"),
    ]
    for (a, b, want) in mulVectors {
        precondition(FE.mul(FE(hex: a), FE(hex: b)) == FE(hex: want),
                     "mul vector \(a) * \(b)")
    }
    let invVectors: [(String, String)] = [
        ("2", "7fffffffffffffffffe0"), ("3", "55555555555555555540"),
        ("123456789abcdef", "5dbde75b9580ccf83faf"),
        ("ffffffffffffffffffbe", "ffffffffffffffffffbe"),
        ("deadbeefcafebabe", "7f06c4c3559ac7935a59"),
    ]
    for (a, want) in invVectors {
        precondition(FE.inv(FE(hex: a)) == FE(hex: want), "inv vector \(a)")
    }
    // ModN sanity: (n-1)^2 ≡ 1, a*b*a^-1 ≡ b.
    precondition(ModN.mul(ModN(hex: "fffffffffe820ef79baa"),
                         ModN(hex: "fffffffffe820ef79baa")) == .one, "(n-1)^2 != 1 mod n")
    let a = ModN(hex: "123456789abcdef"), b = ModN(hex: "abcdef0123456789")
    precondition(ModN.mul(ModN.mul(a, b), ModN.inv(a)) == b, "ModN mul/inv roundtrip")
    print("CPU self-test: PASS")
}

func runSelfTest() throws {
    cpuSelfTest()
    let gpu = GPU()
    print("device: \(gpu.device.name)")
    try gpuTestField(gpu)
    print("GPU field arithmetic: PASS")
    try gpuTestScalarMul(gpu)
    print("GPU scalar multiplication: PASS")
    try gpuTestAddAffine(gpu)
    print("GPU add_affine: PASS")

    // Synthetic collision: a point with two representations must yield
    // the planted secret. (A real GPU collision needs ~sqrt(n) steps,
    // so this exercises the solve path without a marathon run.)
    let secret: UInt64 = 123456789
    let g = AffinePoint(x: MetalRhoCore.generatorX, y: MetalRhoCore.generatorY)
    let a1 = ModN(UInt64(111111)), b1 = ModN(UInt64(222222))
    let a2 = ModN(UInt64(333333)), b2 = ModN(UInt64(444444))
    // Plant: (a1 - a2) = secret * (b2 - b1) mod n.
    let plantedA1 = ModN.add(a2, ModN.mul(ModN(UInt64(secret)),
                                          ModN.sub(b2, b1)))
    let solved = solveCollision((a: plantedA1, b: b1), (a: a2, b: b2))
    precondition(solved == ModN(UInt64(secret)), "synthetic collision solve failed")
    print("Collision solve: PASS")
    try gpuTestWalkInvariant(gpu, threads: 8192, steps: 256, secret: 1)
    print("GPU walk representation invariant: PASS")
    // Group 128 = 4 warps: a single-warp (32) test runs lockstep and
    // cannot expose the scan-barrier race fixed in walk_batch.
    try gpuTestWalkInvariant(gpu, threads: 128, steps: 256, useBatch: true, groupSize: 128)
    print("GPU walk_batch representation invariant (group 128): PASS")
    let dpTarget = AffinePoint.scalarMul(UInt64(987654321), AffinePoint(x: MetalRhoCore.generatorX, y: MetalRhoCore.generatorY))
    try gpuTestDPStaging(gpu, target: dpTarget, threads: 256, steps: 256, kBits: 8, launches: 100,
                         useBatch: true, groupSize: 128)
    print("GPU walk_batch DP staging: PASS")
    try gpuTestDPStaging(gpu, target: dpTarget, threads: 128, steps: 256, kBits: 8, launches: 100,
                         useBatch: false)
    print("GPU walk DP staging: PASS")
    try gpuTestBatchDeterminism(gpu)
}

let (flags, values) = parseArgs(CommandLine.arguments)
if flags.contains("--dp-staging-test") {
    do {
        let gpu = GPU()
        let g = AffinePoint(x: MetalRhoCore.generatorX, y: MetalRhoCore.generatorY)
        let target: AffinePoint
        if let qHex = values["--q"] {
            target = AffinePoint(x: FE(hex: qHex), y: recoverY(x: FE(hex: qHex)))
        } else {
            target = AffinePoint.scalarMul(UInt64(values["--secret"] ?? "987654321") ?? 987654321, g)
        }
        try gpuTestDPStaging(gpu, target: target,
                             threads: Int(values["--threads"] ?? "256") ?? 256,
                             steps: Int(values["--steps"] ?? "256") ?? 256,
                             kBits: Int(values["--k"] ?? "8") ?? 8,
                             launches: Int(values["--launches"] ?? "100") ?? 100,
                             useBatch: !flags.contains("--no-batch"),
                             groupSize: Int(values["--group"] ?? "128") ?? 128)
        print("DP staging test: PASS")
    } catch {
        fputs("DP STAGING TEST FAILED: \(error)\n", stderr)
        exit(1)
    }
    exit(0)
}
if flags.contains("--help") || flags.contains("-h") {
    print(usage)
    exit(0)
}
if flags.contains("--small") {
    do {
        let gpu = GPU()
        print("device: \(gpu.device.name)")
        try gpuTestSmallAddAffine(gpu)
        print("GPU small add_affine: PASS")
        try gpuTestSmallAddAffineJacobian(gpu)
        print("GPU small add_affine (Jacobian): PASS")
        try gpuTestSmallWalkInvariant(gpu)
        print("GPU small walk invariant: PASS")
        var config = SmallConfig()
        if let v = values["--threads"] { config.threads = Int(v) ?? config.threads }
        if let v = values["--steps"] { config.stepsPerLaunch = Int(v) ?? config.stepsPerLaunch }
        if let v = values["--k"] { config.kBits = Int(v) ?? config.kBits }
        if let v = values["--seed"] { config.seed = UInt64(v) ?? config.seed }
        if flags.contains("--batch") {
            config.useBatch = true
            if let v = values["--group"] { config.groupSize = Int(v) ?? config.groupSize }
        }
        let secret: UInt64 = UInt64(values["--secret"] ?? "123456789") ?? 123456789
        let t0 = Date()
        let r = try runSmallRho(gpu: gpu, secret: secret, config: config)
        print("small rho (\(config.useBatch ? "batch" : "single"), secret=\(secret)): found x=\(r.found) in \(r.steps) steps, \(r.launches) launches, \(r.dps) distinguished points, \(String(format: "%.3fs", Date().timeIntervalSince(t0)))")
        precondition(r.found == secret, "wrong secret")
    } catch {
        fputs("SMALL FAILED: \(error)\n", stderr)
        exit(1)
    }
    exit(0)
}
if flags.contains("--selftest") {
    do {
        try runSelfTest()
    } catch {
        fputs("SELFTEST FAILED: \(error)\n", stderr)
        exit(1)
    }
    exit(0)
}

do {
    let gpu = GPU()
    print("device: \(gpu.device.name)")
    let target: AffinePoint
    if let qHex = values["--q"] {
        let x = FE(hex: qHex)
        target = AffinePoint(x: x, y: recoverY(x: x))
    } else if let path = values["--resume"],
              let ck = try? RhoCheckpoint.decoded(Data(contentsOf: URL(fileURLWithPath: path))) {
        // Resume against the checkpoint's own target, even if the
        // daily ecdlp-80 Q has rotated since the run started.
        target = AffinePoint(x: ck.targetX, y: recoverY(x: ck.targetX))
        print("resuming against checkpoint target: \(target)")
    } else {
        target = try fetchTarget()
        print("fetched today's ecdlp-80 Q: \(target)")
    }
    var config = RhoConfig()
    if let v = values["--threads"] { config.threads = Int(v) ?? config.threads }
    if let v = values["--steps"] { config.stepsPerLaunch = Int(v) ?? config.stepsPerLaunch }
    if let v = values["--k"] { config.kBits = Int(v) ?? config.kBits }
    if let v = values["--seed"] { config.seed = UInt64(v) ?? config.seed }
    if let v = values["--max-launches"] { config.maxLaunches = Int(v) ?? config.maxLaunches }
    if let v = values["--progress-every"] { config.progressEvery = Int(v) ?? config.progressEvery }
    if let v = values["--group"] { config.groupSize = Int(v) ?? config.groupSize }
    if flags.contains("--batch") { config.useBatch = true }
    if flags.contains("--no-batch") { config.useBatch = false }
    if let v = values["--checkpoint"] { config.checkpointPath = v }
    if let v = values["--resume"] { config.checkpointPath = v; config.resume = true }
    if let v = values["--checkpoint-every"] { config.checkpointEveryLaunches = Int(v) ?? config.checkpointEveryLaunches }
    if flags.contains("--fresh") { config.freshStart = true }
    if let v = values["--bench"] {
        let seconds = Double(v) ?? 30
        config.maxSeconds = seconds
        config.maxLaunches = Int.max
        print("benchmarking \(config.threads) threads x \(config.stepsPerLaunch) steps, k=\(config.kBits) for \(seconds)s ...")
        do {
            let result = try runMetalRho(gpu: gpu, target: target, config: config)
            print("collision found during benchmark: x = \(result.secret)")
        } catch {
            print("benchmark window ended (no collision expected in this window)")
        }
    } else {
        let t0 = Date()
        let result = try runMetalRho(gpu: gpu, target: target, config: config)
        print("FOUND x = \(result.secret)")
        print("steps: \(result.steps), launches: \(result.launches), "
              + "distinguished points: \(result.distinguishedPoints), "
              + "elapsed: \(String(format: "%.1f", Date().timeIntervalSince(t0)))s")
    }
} catch {
    fputs("error: \(error)\n", stderr)
    exit(1)
}
