# Pollard's rho for elliptic-curve discrete log

A small, dependency-free Go implementation of Pollard's rho method for
solving the discrete logarithm problem on an elliptic curve, demonstrated
on a prime-order subgroup of order about $2^{32}$.

## What it does

Given a generator $G$ of a prime-order subgroup and a target point
$Q = x \cdot G$, the program recovers the secret scalar $x$ with
Pollard's rho and verifies it by checking $x \cdot G == Q$.

```
$ go run .
curve: y^2 = x^3 + x over F_p
p = 17739870838780856231 (64 bits, p%4=3)
q = 4124118919 (prime subgroup order, ~2^32)
cofactor k = (p+1)/q = 4301493528
G = (593075540681227997, 3229545847742101843)

secret x = 123456789
target Q = x*G = (6710713617782392108, 16373342763509539749)

Pollard's rho: recovered x = 123456789
steps: 282492  elapsed: 1.169528084s
VERIFIED: x*G == Q
```

By default the demo uses the fixed secret `x = 123456789` so its output
is reproducible. Pass any argument to use a random secret instead:

```
$ go run . anything
```

## The curve and subgroup

The curve is the supersingular curve

$$E: y^2 = x^3 + x$$

over $\mathbb{F}_p$ with $p = 17739870838780856231$ (64 bits, $p \equiv 3 \pmod 4$).
For $p \equiv 3 \pmod 4$ this curve has trace $0$, so

$$\left|E(\mathbb{F}_p)\right| = p + 1$$

exactly. Since

$$p + 1 = 4301493528 \cdot 4124118919,$$

with $q = 4124118919$ a 32-bit prime, multiplying any point by the
cofactor $k = (p+1)/q$ lands in the unique subgroup of prime order $q$.
`Generator()` does this (skipping small-order base points, whose cofactor
multiple is the identity) and sanity-checks that $G$ is on the curve,
that $q \cdot G = \mathcal{O}$, and that $(p+1) \cdot P_0 = \mathcal{O}$.

The discrete log is solved in this subgroup of order $q \approx 2^{32}$,
so Pollard's rho needs $O(\sqrt{q}) \approx 2^{16}$ steps on average
(the demo typically takes a few hundred thousand steps and about a
second on a laptop).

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
  for points on the curve.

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
