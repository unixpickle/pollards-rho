# metal-rho — parallel Pollard's rho on Metal

GPU implementation of distinguished-point Pollard's rho for the
ecdlp.live **ecdlp-80** challenge: `y^2 = x^3 - 3x + 5` over
`p = 2^80 - 65`, group order `n = 0xfffffffffe820ef79bab` (prime,
cofactor 1). See `PLAN.md` for the design.

## Layout

- `Sources/MetalRhoCore/` — host-side 80-bit field arithmetic
  (five base-2^16 limbs, `2^80 ≡ 65` folding), Jacobian curve
  arithmetic, scalar multiplication, and mod-`n` coefficient math.
  This is the verification oracle for the GPU code.
- `Sources/metal-rho/Kernel.metal` — the walk kernel: Jacobian
  points, one Fermat inversion per step to get affine `x` for the
  `x mod 3` partition, distinguished-point staging to a shared ring.
- `Sources/metal-rho/MetalHost.swift` — dispatch loop, distinguished
  point database, collision solving, candidate verification.
- `Sources/metal-rho/main.swift` — CLI and self-tests.
- `Kernel.metallib` — precompiled kernel (regenerate with `./build.sh`).

## Usage

```sh
swift run metal-rho --selftest          # CPU + GPU arithmetic, walk invariant, collision solve
swift run -c release metal-rho --bench 20 --threads 8192 --steps 256 --k 20
swift run -c release metal-rho --threads 8192 --steps 256 --k 20   # full solve (~13 h expected)
swift run -c release metal-rho --q <hex x-coordinate>               # override today's Q
```

Without `--q`, the target is fetched at startup from
`https://ecdlp.live/api/curve/ecdlp-80` and the `y`-coordinate is
recovered via the `p ≡ 3 (mod 4)` square root.

## Status

- Field arithmetic, Jacobian scalar multiplication, walk with
  distinguished points, host database, and verified collision
  solving are implemented and tested (`swift test`, `--selftest`).
- Measured on an Apple M2 Max: ~20 Msteps/s in release, so a full
  `√(πn/4) ≈ 9.7×10¹¹`-step solve is expected to take ~13 hours.
  A complete 2⁴⁰ solve has **not** been run to completion.
- Not yet implemented: batch inversion (PLAN phase 5) and
  distinguished-point checkpointing to disk (phase 6). The walk
  currently pays one Fermat inversion per step.
