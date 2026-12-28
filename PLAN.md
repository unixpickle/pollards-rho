# Plan: Parallel Metal Pollard's rho for ECDLP-80

Goal: solve `Q = x·G` on the ecdlp.live `ecdlp-80` challenge on this Mac
(Apple M2 Max, 30 GPU cores, Metal 4, 32 GiB unified memory, Xcode 16.1)
using distinguished points, instead of the sequential Floyd walk in
`rho.go`. No code yet — this is the implementation plan.

## 1. Challenge parameters (verified, not trusted from the page)

Fetched from `GET https://ecdlp.live/api/curve/ecdlp-80` and checked
independently (primality, `G` on curve, `n·G = 𝒪`, `(n−1)·G = −G`):

| Parameter | Value |
|---|---|
| `p` | `0xffffffffffffffffffbf` = `2⁸⁰ − 65`, prime, `p ≡ 3 (mod 4)` |
| `a` | `−3` (`0xffffffffffffffffffbc`) |
| `b` | `5` |
| Group order `n` | `0xfffffffffe820ef79bab` — **prime, 80 bits, cofactor 1** |
| `G` | `(7, 0x1112b53010172edf2664)` |
| Work | `√(πn/4) ≈ 9.7×10¹¹` rho steps expected |
| Signing | ECDSA-SHA256, P-1363 `r‖s`, low-`s` (only after `x` is found) |

Consequences:

- The whole group is prime order, so there is **no cofactor clearing**:
  the DLP is directly `x mod n`, and a candidate is verified by one
  scalar multiplication `x·G == Q`.
- The daily `Q` rotates at 00:00 UTC (derived from the drand quicknet
  beacon via RFC 9380 `ECDLP80_XMD:SHA-256_SSWU_RO_`). **Do not hardcode
  `Q`** — fetch it at run start from the API above. Today's `Q` is only
  a test fixture.
- `n < 2⁸⁰` effective work (40 bits), so valid submissions publish
  immediately (`201`), no quarantine.
- The special form `p = 2⁸⁰ − 65` is the main arithmetic win:
  `2⁸⁰ ≡ 65 (mod p)`, so a 160-bit product folds in two steps.

## 2. Architecture decision: Swift host + Metal kernel

- Host in **Swift** (first-class Metal, no cgo/Rust-Metal bridge).
  New directory `metal-rho/` alongside the existing Go demo, which
  stays as the CPU reference for tests.
- Metal compiled with `xcrun metal` (present via Xcode 16.1); use the
  Metal 3 API surface for portability, Metal 4 is available.
- 80-bit field elements as **three `uint32` limbs** (32/32/16). Metal
  has `uint64` but no 128-bit integer type; 32×32 products fit in
  `uint64`, and `2⁸⁰ ≡ 65` reduction avoids generic Barrett/Div128.
- Buffers use `MTLStorageModeShared` (unified memory): the host drains
  distinguished points directly, no explicit copy-back.
- Only one place needs big integers at all: candidate verification.
  Implement an 80-bit Jacobian scalar multiply in the Swift host
  (same limb code as the kernel) rather than shelling out.

## 3. GPU walk design

Current `rho.go` is affine + Fermat inverse per step — unusable on the
GPU. The Metal walk instead:

- Keeps points in **Jacobian coordinates** (no inverse in add/double).
  `jAdd`/`jDouble` are ported from `curve.go`, generalized to `a = −3`
  (the existing `mulP(A, …)` term already does this).
- Partitions on the **affine `x`** (must be a function of the point,
  not of the Jacobian representation, or different workers reaching
  the same point would diverge). This costs one inversion per step
  in v1 (Fermat, `p−2 = 2⁸⁰−67`).
- Carries the representation `(a, b)` with `P = a·G + b·Q`, reduced
  mod `n` (not `Q` as in the current code).
- One thread per walk. Segment state (`X, Y, Z, a, b`, segment
  counter) lives in a per-thread device buffer, persistent across
  kernel launches; a kernel launch advances each walk by a fixed
  number of steps (start with 256–1024).

### Distinguished points

- A point is distinguished if the top `k` bits of its affine `x` are
  zero (probability `2⁻ᵏ`).
- On a hit, the thread atomically claims a slot in a staging ring
  buffer and writes `(X, Y, a, b)`; then it restarts from a fresh
  start `s·G + s·Q`, with `s` derived from a deterministic PRNG
  seeded by `(globalSeed, threadID, segmentCounter)` — reproducible,
  no host round-trip per restart. Restarts are rare (once per
  `2ᵏ` steps), so a GPU Jacobian scalar multiply for the start is
  negligible.
- The host drains the staging buffer after each launch and inserts
  into a Go/Swift hash map keyed by `(X, Y)`. A second entry with
  different `(a, b)` is a collision: solve
  `x = (a₁−a₂)·(b₂−b₁)⁻¹ mod n`, skip if `b₁ == b₂`, and **verify
  `x·G == Q` before declaring success**.
- Staging writes are rare (see §4), so a single `atomic_uint`
  counter is not a contention problem.

### Tuning starting point

| `k` | Segment length | Expected distinguished points in a full solve |
|---|---|---|
| 16 | 65,536 | ~1.5×10⁷ |
| 20 | 1,048,576 | ~9.3×10⁵ |
| 24 | 16,777,216 | ~5.8×10⁴ |

Start at `k = 20`, sweep 16–24 in benchmarking. Too small and the
host map/drain dominates; too large and collisions are detected only
after a long segment.

## 4. Throughput budget (the go/no-go gate)

Expected work is `≈ 9.7×10¹¹` steps:

| Sustained rate | Expected solve time |
|---|---|
| 5 Msteps/s | ~54 h |
| 25 Msteps/s | ~11 h |
| 100 Msteps/s | ~2.7 h |

So this is a marathon by design (the site labels it
"Single-GPU / Metal / FPGA marathon"). Benchmark before committing
to a full run: if v1 stays under ~5 Msteps/s, pivot to the
Bernstein–Lange precomputation approach (§6) rather than waiting
days. Current CPU Go rho would need on the order of days–weeks;
the GPU only wins if the limb arithmetic and batching are done
well.

## 5. Phases

0. **Fixture & vectors.** Fetch today's curve/`Q`; generate Python
   reference vectors for field add/mul/inv and Jacobian add/double
   on `ecdlp-80`.
1. **GPU field arithmetic.** Three-limb add/sub/mul with
   `2⁸⁰ ≡ 65` folding, plus inverse. Unit-test against vectors.
   *Exit: 100% of vectors pass.*
2. **GPU Jacobian scalar multiply.** Validate `n·G = 𝒪`,
   `(n−1)·G = −G`, and random `k·P` against Python.
3. **Distinguished-point logic on a small analogue first.**
   Port the logic to the existing 41-bit Go curve (`q ≈ 2³¹`,
   0.13 s on CPU) with templated constants, where collisions are
   observable in seconds. *Exit: Metal version solves it and the
   host DB correctly finds/validates collisions.*
4. **Metal walk v1** on `ecdlp-80`: Jacobian + one inverse per
   step, distinguished staging, host drain. Measure steps/s;
   sweep thread counts (1k–65k) and steps-per-launch.
5. **Batch inversion (optimization).** Process all threads'
   denominators together (Montgomery batch inversion: one Fermat
   inverse + 2 multiplies per walk) instead of one inverse per
   step. This is the expected largest speedup; keep v1 as fallback.
6. **Checkpointing.** Persist the distinguished-point DB and
   `(seed, segment counters)` to disk periodically — a crash
   shouldn't lose hours, but the DB is `Q`-specific, so a new
   daily `Q` starts from scratch.
7. **End-to-end.** Fetch a fresh daily `Q`, run to completion,
   verify `x·G == Q` in the host, then sign the proof
   (ECDSA-SHA256, RFC 6979, low-`s`) and submit via the official
   CLI rather than hand-rolling submission in Swift.

## 6. Risks and fallbacks

- **Inverse dominating the walk** → batch inversion (§5, phase 5).
- **Throughput gate missed** → Bernstein–Lange precomputation
  (x-coordinate tables for adding `G`/`Q` and doubling), the
  technique behind the sub-second leaderboard entries. This is a
  research spike, not in v1.
- **Metal has no 128-bit ints** → 32-bit limbs throughout; never
  assume `uint64` overflow "works out".
- **Thermal throttling** on multi-hour sustained GPU load: monitor
  with `powermetrics`, keep the machine plugged in / lid open, and
  checkpoint frequently.
- **Duplicate seeds / identity hits:** deterministic PRNG per
  `(thread, segment)`; identity (`Z == 0`) triggers a restart, not
  a database insert.
- **Daily rotation:** a run started before 00:00 UTC must not be
  reported against the new `Q`; record `round` alongside the DB.

## 7. Files (when implemented)

```
metal-rho/
  PLAN.md            # this file
  Package.swift      # SwiftPM executable
  Sources/MetalRho/main.swift     # fetch curve/Q, dispatch loop, drain
  Sources/MetalRho/Verify.swift   # 80-bit scalar mul + candidate check
  Sources/MetalRho/Kernel.metal   # limbs, Jacobian, walk, distinguished test
  Tests/…            # reference-vector tests against Python fixtures
```

The Go code in the repo root is untouched by this plan except as a
reference implementation and test oracle.
