import Foundation

/// Errors decoding a rho checkpoint file.
public enum CheckpointError: Error, CustomStringConvertible {
    case corrupt(String)
    public var description: String {
        switch self {
        case .corrupt(let message): return "corrupt checkpoint: \(message)"
        }
    }
}

/// One distinguished point stored in the rho database.
public struct CheckpointEntry: Equatable {
    public var x: FE
    public var y: FE
    public var a: ModN
    public var b: ModN

    public init(x: FE, y: FE, a: ModN, b: ModN) {
        self.x = x
        self.y = y
        self.a = a
        self.b = b
    }
}

/// Serializable snapshot of a `runMetalRho` search: the GPU walk
/// states (raw 64-byte `WalkState` records, one per thread), the
/// distinguished-point database, and the counters. Written atomically
/// (temporary file + rename) so a killed run can resume from the last
/// complete checkpoint instead of starting over.
public struct RhoCheckpoint: Equatable {
    // Version 2: GPU WalkState uses three base-2^32 limbs per field
    // element (64-byte records) instead of five base-2^16 limbs.
    public static let currentVersion: UInt32 = 2
    public static let stateSize = 5 * 12 + 4 // 5 FE + seg UInt32

    public var seed: UInt64
    public var threads: UInt32
    public var stepsPerLaunch: UInt32
    public var kBits: UInt32
    public var groupSize: UInt32
    /// x-coordinate of the target point; resuming against a different
    /// target would be meaningless, so it is part of the checkpoint.
    public var targetX: FE
    public var totalSteps: UInt64
    public var launches: UInt64
    public var dpSeen: UInt64
    public var states: Data
    public var entries: [CheckpointEntry]

    public init(seed: UInt64, threads: UInt32, stepsPerLaunch: UInt32,
                kBits: UInt32, groupSize: UInt32, targetX: FE,
                totalSteps: UInt64, launches: UInt64, dpSeen: UInt64,
                states: Data, entries: [CheckpointEntry]) {
        self.seed = seed
        self.threads = threads
        self.stepsPerLaunch = stepsPerLaunch
        self.kBits = kBits
        self.groupSize = groupSize
        self.targetX = targetX
        self.totalSteps = totalSteps
        self.launches = launches
        self.dpSeen = dpSeen
        self.states = states
        self.entries = entries
    }

    // MARK: - Encoding

    public func encoded() -> Data {
        var out = Data()
        out.append(contentsOf: [0x4D, 0x52, 0x48, 0x4F]) // "MRHO"
        appendUInt32(&out, Self.currentVersion)
        appendUInt64(&out, seed)
        appendUInt32(&out, threads)
        appendUInt32(&out, stepsPerLaunch)
        appendUInt32(&out, kBits)
        appendUInt32(&out, groupSize)
        for limb in targetX.c { appendUInt32(&out, limb) }
        appendUInt64(&out, totalSteps)
        appendUInt64(&out, launches)
        appendUInt64(&out, dpSeen)
        appendUInt64(&out, UInt64(states.count))
        out.append(states)
        appendUInt64(&out, UInt64(entries.count))
        for entry in entries {
            for limb in entry.x.c { appendUInt32(&out, limb) }
            for limb in entry.y.c { appendUInt32(&out, limb) }
            for limb in entry.a.c { appendUInt32(&out, limb) }
            for limb in entry.b.c { appendUInt32(&out, limb) }
        }
        return out
    }

    // MARK: - Decoding

    public static func decoded(_ data: Data) throws -> RhoCheckpoint {
        var reader = Reader(data: data)
        guard try reader.readBytes(4) == [0x4D, 0x52, 0x48, 0x4F] else {
            throw CheckpointError.corrupt("bad magic")
        }
        let version = try reader.readUInt32()
        guard version == currentVersion else {
            throw CheckpointError.corrupt("unsupported version \(version)")
        }
        let seed = try reader.readUInt64()
        let threads = try reader.readUInt32()
        guard threads > 0 else { throw CheckpointError.corrupt("threads == 0") }
        let stepsPerLaunch = try reader.readUInt32()
        let kBits = try reader.readUInt32()
        let groupSize = try reader.readUInt32()
        let targetX = try reader.readFE()
        let totalSteps = try reader.readUInt64()
        let launches = try reader.readUInt64()
        let dpSeen = try reader.readUInt64()
        let stateCount = try reader.readUInt64()
        guard stateCount == UInt64(threads) * UInt64(stateSize) else {
            throw CheckpointError.corrupt("state byte count \(stateCount) != threads * \(stateSize)")
        }
        let states = try reader.readData(Int(stateCount))
        let entryCount = try reader.readUInt64()
        var entries: [CheckpointEntry] = []
        entries.reserveCapacity(min(Int(entryCount), data.count / 80 + 1))
        for _ in 0..<entryCount {
            entries.append(CheckpointEntry(x: try reader.readFE(),
                                           y: try reader.readFE(),
                                           a: try reader.readModN(),
                                           b: try reader.readModN()))
        }
        guard reader.atEnd else {
            throw CheckpointError.corrupt("trailing bytes after checkpoint")
        }
        return RhoCheckpoint(seed: seed, threads: threads,
                             stepsPerLaunch: stepsPerLaunch, kBits: kBits,
                             groupSize: groupSize, targetX: targetX,
                             totalSteps: totalSteps, launches: launches,
                             dpSeen: dpSeen, states: states, entries: entries)
    }

    // MARK: - Byte helpers

    private func appendUInt32(_ data: inout Data, _ v: UInt32) {
        data.append(UInt8(v & 0xFF))
        data.append(UInt8((v >> 8) & 0xFF))
        data.append(UInt8((v >> 16) & 0xFF))
        data.append(UInt8((v >> 24) & 0xFF))
    }

    private func appendUInt64(_ data: inout Data, _ v: UInt64) {
        data.append(UInt8(v & 0xFF))
        data.append(UInt8((v >> 8) & 0xFF))
        data.append(UInt8((v >> 16) & 0xFF))
        data.append(UInt8((v >> 24) & 0xFF))
        data.append(UInt8((v >> 32) & 0xFF))
        data.append(UInt8((v >> 40) & 0xFF))
        data.append(UInt8((v >> 48) & 0xFF))
        data.append(UInt8((v >> 56) & 0xFF))
    }

    private struct Reader {
        let data: Data
        var offset = 0

        var atEnd: Bool { offset == data.count }

        mutating func readBytes(_ n: Int) throws -> [UInt8] {
            guard n >= 0, offset + n <= data.count else {
                throw CheckpointError.corrupt("unexpected end of file at offset \(offset)")
            }
            let bytes = Array(data[offset..<(offset + n)])
            offset += n
            return bytes
        }

        mutating func readUInt32() throws -> UInt32 {
            let b = try readBytes(4)
            return UInt32(b[0]) | UInt32(b[1]) << 8 | UInt32(b[2]) << 16 | UInt32(b[3]) << 24
        }

        mutating func readUInt64() throws -> UInt64 {
            let b = try readBytes(8)
            var v: UInt64 = 0
            for i in 0..<8 { v |= UInt64(b[i]) << UInt64(8 * i) }
            return v
        }

        mutating func readData(_ n: Int) throws -> Data {
            let b = try readBytes(n)
            return Data(b)
        }

        mutating func readFE() throws -> FE {
            var limbs: [UInt32] = []
            for _ in 0..<5 { limbs.append(try readUInt32()) }
            guard limbs.allSatisfy({ $0 < 65536 }) else {
                throw CheckpointError.corrupt("field limb out of range")
            }
            return FE(limbs)
        }

        mutating func readModN() throws -> ModN {
            var limbs: [UInt32] = []
            for _ in 0..<5 { limbs.append(try readUInt32()) }
            guard limbs.allSatisfy({ $0 < 65536 }) else {
                throw CheckpointError.corrupt("coefficient limb out of range")
            }
            return ModN(limbs)
        }
    }
}
