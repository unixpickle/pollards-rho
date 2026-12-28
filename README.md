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
  runs 16 walks per thread and computes their affine `x` once per
  step (shared between the distinguished-point test and the
  `x mod 3` partition) via Montgomery batch inversion of the
  sixteen `Z` values (one Fermat inversion per step for all
  sixteen, prefix-only scan with a backward pass carrying a
  running suffix scalar), using specialized affine additions
  for `G`/`Q`.
- `Sources/metal-rho/SmallKernel.metal` — the same kernels for the
  2⁴⁰ demo curve (`--small`), where a full solve runs in
  ~0.1 s and can be exercised end-to-end in debug builds.
- `Sources/metal-rho/MetalHost.swift` — dispatch loop, distinguished
  point database, collision solving, candidate verification.
- `Sources/metal-rho/SmallHost.swift` — `--small` driver and
  small-curve GPU tests.
- `Sources/metal-rho/main.swift` — CLI and self-tests.
- `Sources/metal-rho/*.metallib` — precompiled kernels (regenerate
  with `./build.sh`).
- `scripts/ecdlp_sign.py` — ECDSA-SHA256 signer for ecdlp.live
  submissions: signs `ecdlp.live|v1|<curve>|<round>|<handle>` with
  the recovered `x` as the private key (RFC 6979, P1363 `r‖s`,
  low-`s`).
- `scripts/watch_daily.py` — polls the daily ecdlp-80 challenge
  and, on a new one, solves it and submits as `unixpickle`.

## Usage

```sh
swift run metal-rho --selftest          # CPU + GPU arithmetic, walk invariant, collision solve
swift run -c release metal-rho --bench 20 --threads 8192 --steps 256 --k 20
swift run -c release metal-rho --threads 32768 --steps 256 --k 20  # full solve (~40 min expected)
swift run -c release metal-rho --q <hex x-coordinate>               # override today's Q
swift run metal-rho --small --threads 64 --steps 32 --k 8           # 2^40 demo curve, ~0.1 s
```

Without `--q`, the target is fetched at startup from
`https://ecdlp.live/api/curve/ecdlp-80` and the `y`-coordinate is
recovered via the `p ≡ 3 (mod 4)` square root.

### Checkpoints and ETA

```sh
swift run -c release metal-rho --checkpoint checkpoint.bin
swift run -c release metal-rho --resume checkpoint.bin   # continue
```

`--checkpoint <path>` saves a resumable checkpoint (GPU walk states,
distinguished-point database, counters) every `--checkpoint-every`
launches (default 1000), on `--max-launches`/`--bench` exit, and on
^C/SIGTERM. Writes are atomic, so a killed run loses at most one
interval. An existing checkpoint is auto-resumed; `--resume` requires
one and adopts the checkpoint's own target (even after the daily Q
rotates); `--fresh` discards it. Resume requires the same seed, thread
count, `k`, and target; `--steps` may differ. The
checkpoint is deleted when a solution is found.

Progress lines show the session rate and conditional remaining-time
estimates from the Rayleigh model `P(T > k) = exp(-k²/n)` (mean
`√(πn)/2 · e^{k²/n} · erfc(k/√n)`, median `√(k² + n ln 2) − k`),
e.g. `launch 40: 335544320 steps, ..., 51.2 Msteps/s, ETA median 4h 57m, mean 5h 17m`.

### Daily challenge automation

```sh
python3 scripts/watch_daily.py --start-at 18:50 --interval 120
```

The watcher records the current challenge date as its baseline,
then polls every `--interval` seconds starting at `--start-at`
(local time). On a challenge newer than the baseline it runs the
release solver against the new `Q`, verifies `x·G == Q` locally,
and submits via `scripts/ecdlp_sign.py` under handle `unixpickle`.
State and per-round logs live in `.daily-watch/` (gitignored).

## Status

- Field arithmetic, Jacobian scalar multiplication, walk with
  distinguished points, host database, and verified collision
  solving are implemented and tested (`swift test`, `--selftest`).
- Measured on an Apple M4 Pro (release, `k=20`): ~205 Msteps/s at
  8192 threads, ~408 Msteps/s at 16384 threads, and ~435 Msteps/s
  at 32768 threads. A full `√(πn/4) ≈ 9.7×10¹¹`-step solve is
  expected to take ~37 minutes at the 32768-thread rate.
- **Completed solves:** the Dec 25, 2026 ecdlp-80 challenge was
  solved in 664,738,463,744 steps, 79,243 launches, and 13,115.9 s
  of GPU time and submitted as `unixpickle` (rank 6 that day).
  The Dec 28, 2026 challenge was likewise solved (12,648.3 s of
  GPU time) and submitted as `unixpickle` (rank 6 that day).
- Checkpointing to disk (PLAN phase 6) is implemented; see
  "Checkpoints and ETA" above.
