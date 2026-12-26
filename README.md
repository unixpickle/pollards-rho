# Pollard's rho for elliptic-curve discrete log

A small, dependency-free Go implementation of Pollard's rho method for
solving the discrete logarithm problem on an elliptic curve, demonstrated
on a prime-order subgroup of order about $2^{31}$.

## What it does

Given a generator $G$ of a prime-order subgroup and a target point
$Q = x \cdot G$, the program recovers the secret scalar $x$ with
Pollard's rho and verifies it by checking $x \cdot G == Q$.

```
$ go run .
curve: y^2 = x^3 + 1x + 9 over F_p
p = 1099511627791 (41 bits, p%4=3)
|E(F_p)| = 1099510188927 (trace 1438865, embedding degree 1167208268)
q = 2334416537 (prime subgroup order, ~2^31)
cofactor k = |E(F_p)|/q = 471
G = (229790179828, 777927629953)

secret x = 123456789
target Q = x*G = (88734810363, 693890458373)

Pollard's rho: recovered x = 123456789
steps: 90340  elapsed: 146.545959ms
VERIFIED: x*G == Q
```

By default the demo uses the fixed secret `x = 123456789` so its output
is reproducible. Pass any argument to use a random secret instead:

```
$ go run . anything
```

## The curve and subgroup

The curve is the ordinary curve

$$E: y^2 = x^3 + x + 9$$

over $\mathbb{F}_p$ with $p = 1099511627791$ (41 bits, $p \equiv 3 \pmod 4$).
Its trace is $T = 1438865 \neq 0$, so

$$\left|E(\mathbb{F}_p)\right| = p + 1 - T = 1099510188927 = 471 \cdot 2334416537,$$

where $q = 2334416537$ is prime. Multiplying any point by the cofactor
$k = 471$ lands in the unique subgroup of prime order $q$. `Generator()`
does this (skipping small-order base points, whose cofactor multiple is
the identity) and sanity-checks that $G$ is on the curve, that
$q \cdot G = \mathcal{O}$, and that $|E(\mathbb{F}_p)| \cdot P_0 = \mathcal{O}$.

This curve is chosen so that Pollard's rho is actually needed. On a
supersingular curve the discrete log can instead be moved with a pairing
into a multiplicative group $\mathbb{F}_{p^k}^*$, where index-calculus
attacks are subexponential. Here the trace is nonzero (so the curve is
not supersingular) and the embedding degree of $q$ — the order of $p$
modulo $q$ — is $1167208268$, so no pairing reduces the problem to a
small extension field. (The trace is also not $1$, ruling out the
anomalous-curve attack.) Pollard's rho is therefore the appropriate
generic attack.

The discrete log is solved in this subgroup of order $q \approx 2^{31}$,
so Pollard's rho needs $O(\sqrt{q}) \approx 2^{16}$ steps on average
(the demo typically takes a few tens of thousands of steps and well
under a second on a laptop).

## How Pollard's rho works here

The walk carries a representation $P = a \cdot G + b \cdot Q$ and
partitions on the $x$-coordinate modulo 3:

| $x \bmod 3$ | Step | Representation update |
|---|---|---|
| $0$ | $P \leftarrow P + G$ | $a \leftarrow a + 1$ |
| $1$ | $P \leftarrow P + Q$ | $b \leftarrow b + 1$ |
| $2$ | $P \leftarrow 2P$ | $a \leftarrow 2a$, $b \leftarrow 2b$ |

Floyd's cycle detection compares a tortoise (one step per iteration)
against a hare (two steps). On a collision $P_1 = P_2$ with
representations $(a_1, b_1)$ and $(a_2, b_2)$,

$$(a_1 - a_2) \cdot G = (b_2 - b_1) \cdot Q,$$

so $x = (a_1 - a_2) \cdot (b_2 - b_1)^{-1} \pmod q$. Collisions with
$b_1 = b_2$, walks that hit the identity, and false collisions restart
with a fresh starting point.

## Implementation notes

- **Field arithmetic:** native `uint64` only, with 128-bit products
  reduced via `math/bits.Mul64` / `bits.Div64`. No `math/big`, no
  external dependencies. Inverses use Fermat's little theorem.
- **Coordinates:** Jacobian coordinates for scalar multiplication
  (`ScalarMul`, double-and-add), affine coordinates for the rho walk,
  since the partition needs the actual $x$-coordinate. Each affine step
  costs one modular inverse, which is acceptable at this group size.
- **Finding points:** for $p \equiv 3 \pmod 4$, a quadratic residue
  $r$ has a square root $r^{(p+1)/4}$, which `findPoint` uses to scan
  for points on the curve. ($p \equiv 3 \pmod 4$ only enables this
  square-root trick; it does not make a general $A, B$ curve
  supersingular.)

## Parallel GPU version: `metal-rho/` (Swift + Metal)

The Go program above is a single-threaded reference. For the
ecdlp.live **ecdlp-80** challenge — $y^2 = x^3 - 3x + 5$ over
$p = 2^{80} - 65$ with prime group order
$n = 0\text{xfffffffffe820ef79bab}$ — there is a parallel
implementation in Swift and Metal in [`metal-rho/`](metal-rho/README.md).

Floyd's rho is inherently sequential, so it cannot be parallelized
directly. Instead, thousands of independent walks run at once and
collisions are found through **distinguished points** (van
Oorschot–Wiener): a point is distinguished when the top $k$ bits of
its $x$-coordinate are zero (probability $2^{-k}$ per step). Walks
report distinguished points to a host-side database; when two
distinguished points with different representations collide, the
collision equation yields $x$. This gives near-linear speedup in the
number of walks, unlike running independent Floyd walks, whose
expected time improves only as $\sqrt{P}$.

Key features:

- **SwiftPM package** (`metal-rho/Package.swift`): a `MetalRhoCore`
  library (80-bit field arithmetic in five base-$2^{16}$ limbs with
  $2^{80} \equiv 65 \pmod p$ folding, Jacobian curve arithmetic, and
  checkpoint/ETA code) serves as the host verification oracle for the
  GPU kernels in `Kernel.metal`.
- **Batch inversion** (`walk_batch`): all threadgroup members' $Z$
  coordinates are inverted together with Montgomery's trick
  (parallel prefix/suffix scans plus one Fermat inversion per
  threadgroup per step), instead of one inversion per step.
- **Checkpoints and ETAs:** resumable checkpoints (walk states,
  distinguished-point database, counters) written atomically, plus
  conditional median/mean remaining-time estimates from the Rayleigh
  model $P(T > k) = e^{-k^2/n}$.
- **Performance:** ~51 Msteps/s on an Apple M2 Max
  (32,768 threads, `k = 20`), versus the ~$9.7 \times 10^{11}$
  steps expected for a full solve.
- **Proven result:** the Dec 25, 2026 ecdlp-80 challenge was solved
  in 664,738,463,744 steps over 13,115.9 s of GPU time and submitted
  as `unixpickle` (rank 6 that day). The daily public key is fetched
  at startup from `https://ecdlp.live/api/curve/ecdlp-80`; the
  secret is proven by an ECDSA-SHA256 signature over a handle-bound
  message, without revealing it.

## Files

| File | Contents |
|---|---|
| `main.go` | Demo driver: builds $G$, picks a secret, computes $Q = x \cdot G$, runs Pollard's rho, verifies the result. |
| `curve.go` | Curve parameters, field arithmetic, affine and Jacobian point arithmetic, `Generator`, `ScalarMul`, `findPoint`. |
| `rho.go` | Floyd's rho: `PollardRho`, the partitioned `step`, and modular arithmetic mod $q$. |
| `debug_test.go` | Regression test comparing Jacobian `ScalarMul` against naive affine repeated addition. |
| `go.mod` | Module definition (Go 1.25). |
| `metal-rho/` | Parallel Swift + Metal implementation for ecdlp-80; see [`metal-rho/README.md`](metal-rho/README.md). |

## Running

Requires Go 1.25 or newer.

```
$ go run .            # fixed secret x = 123456789
$ go run . anything   # random secret
$ go test ./...       # regression test for scalar multiplication
$ go vet ./...
```
