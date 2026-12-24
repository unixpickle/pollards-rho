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

## Files

| File | Contents |
|---|---|
| `main.go` | Demo driver: builds $G$, picks a secret, computes $Q = x \cdot G$, runs Pollard's rho, verifies the result. |
| `curve.go` | Curve parameters, field arithmetic, affine and Jacobian point arithmetic, `Generator`, `ScalarMul`, `findPoint`. |
| `rho.go` | Floyd's rho: `PollardRho`, the partitioned `step`, and modular arithmetic mod $q$. |
| `debug_test.go` | Regression test comparing Jacobian `ScalarMul` against naive affine repeated addition. |
| `go.mod` | Module definition (Go 1.25). |

## Running

Requires Go 1.25 or newer.

```
$ go run .            # fixed secret x = 123456789
$ go run . anything   # random secret
$ go test ./...       # regression test for scalar multiplication
$ go vet ./...
```
