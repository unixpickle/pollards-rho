# metal-rho — parallel Pollard's rho on Metal

GPU implementation of distinguished-point Pollard's rho for the
ecdlp.live **ecdlp-80** challenge: `y^2 = x^3 - 3x + 5` over
`p = 2^80 - 65`, group order `n = 0xfffffffffe820ef79bab` (prime,
cofactor 1). See `PLAN.md` for the design.

## Layout

- `Sources/MetalRhoCore/` — host-side 80-bit field arithmetic
  (five base-2^16 limbs, `2^80 ≡ 65` folding), Jacobian curve
  arithmetic, scalar multiplication, and mod-`n` coefficient math.
  This is the verification oracle for the GPU code. Also
  `Checkpoint.swift` (resumable run state) and `Estimates.swift`
  (Rayleigh remaining-time model), plus `SmallCurve.swift`, the
  host oracle for the 2⁴⁰ demo curve.
- `Sources/metal-rho/Kernel.metal` — the walk kernels: Jacobian
  points, distinguished-point staging to a shared ring. `walk`
  computes affine `x` once per step (shared between the
  distinguished-point test and the `x mod 3` partition) with one
  Fermat inversion, using specialized affine additions for `G`/`Q`.
  `walk_batch` instead inverts all threadgroup members' `Z` values
  together (Montgomery's trick, parallel prefix/suffix scans, one
  inversion per threadgroup per step) and is the default when the
  thread count is a multiple of 32.
- `Sources/metal-rho/SmallKernel.metal` — the same kernels for the
  2⁴⁰ Go demo curve (`--small`), where a full solve runs in
  ~0.1 s and can be exercised end-to-end in debug builds.
- `Sources/metal-rho/MetalHost.swift` — dispatch loop, distinguished
  point database, collision solving, candidate verification.
- `Sources/metal-rho/SmallHost.swift` — `--small` driver and
  small-curve GPU tests.
- `Sources/metal-rho/main.swift` — CLI and self-tests.
- `Sources/metal-rho/*.metallib` — precompiled kernels (regenerate
  with `./build.sh`).

## Usage

```sh
swift run metal-rho --selftest          # CPU + GPU arithmetic, walk invariant, collision solve
swift run -c release metal-rho --bench 20 --threads 8192 --steps 256 --k 20
swift run -c release metal-rho --threads 8192 --steps 256 --k 20   # full solve (~5 h expected)
swift run -c release metal-rho --q <hex x-coordinate>               # override today's Q
swift run metal-rho --small --threads 64 --steps 32 --k 8           # 2^40 demo curve, ~0.1 s
```

Without `--q`, the target is fetched at startup from
`https://ecdlp.live/api/curve/ecdlp-80` and the `y`-coordinate is
recovered via the `p ≡ 3 (mod 4)` square root.

### Checkpoints and ETA

```sh
swift run -c release metal-rho --checkpoint metal-rho/checkpoint.bin
swift run -c release metal-rho --resume metal-rho/checkpoint.bin   # continue
```

`--checkpoint <path>` saves a resumable checkpoint (GPU walk states,
distinguished-point database, counters) every `--checkpoint-every`
launches (default 1000), on `--max-launches`/`--bench` exit, and on
^C/SIGTERM. Writes are atomic, so a killed run loses at most one
interval. An existing checkpoint is auto-resumed; `--resume` requires
one and adopts the checkpoint's own target (even after the daily Q
rotates); `--fresh` discards it. Resume requires the same seed, thread
count, `k`, and target; `--steps` and `--group` may differ. The
checkpoint is deleted when a solution is found.

Progress lines show the session rate and conditional remaining-time
estimates from the Rayleigh model `P(T > k) = exp(-k²/n)` (mean
`√(πn)/2 · e^{k²/n} · erfc(k/√n)`, median `√(k² + n ln 2) − k`),
e.g. `launch 40: 335544320 steps, ..., 51.2 Msteps/s, ETA median 4h 57m, mean 5h 17m`.

## Status

- Field arithmetic, Jacobian scalar multiplication, walk with
  distinguished points, host database, and verified collision
  solving are implemented and tested (`swift test`, `--selftest`).
- Measured on an Apple M2 Max (release, `k=20`): single walk
  ~24 Msteps/s at 8192 threads, ~44 Msteps/s at 32768 threads;
  batch inversion ~48 Msteps/s at 8192 threads and ~51 Msteps/s
  at 32768 threads (threadgroup 128). Batch inversion therefore
  helps ~2× at modest thread counts but only ~15% at saturation:
  one lane's Fermat inversion serializes each threadgroup at
  every step, and the ~158 field multiplications it costs
  dominate the parallel scans. A full
  `√(πn/4) ≈ 9.7×10¹¹`-step solve is expected to take ~5.3 hours
  at the batch rate — still above the <1 h target, which would
  need ≥270 Msteps/s. Further speed would require cheaper field
  arithmetic (e.g. 32-bit limbs) or parallelizing the inversion
  itself, neither of which is implemented.
- **Completed solve:** the Dec 25, 2026 ecdlp-80 challenge was
  solved in 664,738,463,744 steps, 79,243 launches, and 13,115.9 s
  of GPU time (better than the expected mean — a lucky draw),
  and submitted as `unixpickle`, finishing rank 6 that day.
  The Dec 26 run was launched the following morning with the same
  settings.
- Checkpointing to disk (PLAN phase 6) is implemented; see
  "Checkpoints and ETA" above.
