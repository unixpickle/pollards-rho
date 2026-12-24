// Package main implements Pollard's rho discrete-log algorithm on an
// ordinary elliptic curve whose (sub)group order is about 2^31.
//
// Curve: E: y^2 = x^3 + x + 9 over F_p, p = 1099511627791 (41 bits,
// p ≡ 3 mod 4). The trace is T = 1438865 != 0, so the curve is ordinary
// (not supersingular): |E(F_p)| = p+1-T = 1099510188927 = 471 * q with
// q = 2334416537 a prime. The embedding degree of q is 1167208268, so a
// pairing does not reduce the discrete log to a multiplicative group over
// a small extension field, and Pollard's rho (O(sqrt(q)) steps) is the
// appropriate generic attack. Multiplying any point by the cofactor
// k = 471 lands in the unique subgroup of prime order q, where the
// discrete log is solved.
//
// Field arithmetic uses native uint64 only: products fit in 128 bits and
// are reduced with math/bits (Mul64 + Div64).
package main

import (
	"errors"
	"fmt"
	"math/bits"
)

// Curve parameters.
const (
	P                     = uint64(1099511627791) // field prime, 41 bits, P%4 == 3
	A                     = uint64(1)             // y^2 = x^3 + A*x + B
	B                     = uint64(9)
	N                     = uint64(1099510188927) // group order |E(F_p)| = P+1-Trace
	Trace           int64 = 1438865               // trace of Frobenius; nonzero => ordinary
	Q                     = uint64(2334416537)    // prime order of the subgroup used for the DLP
	K                     = uint64(471)           // cofactor: N/Q
	EmbeddingDegree       = uint64(1167208268)    // order of P modulo Q
)

// ---------- field arithmetic modulo m (m fits in uint64) ----------

// mulMod returns (a*b) mod m for a,b < m. The 128-bit product's high word
// is < m (since (m-1)^2 / 2^64 < m-1), so bits.Div64's precondition holds.
func mulMod(a, b, m uint64) uint64 {
	hi, lo := bits.Mul64(a, b)
	_, r := bits.Div64(hi, lo, m)
	return r
}

func mulP(a, b uint64) uint64 { return mulMod(a, b, P) }
func sqP(a uint64) uint64     { return mulP(a, a) }

func addP(a, b uint64) uint64 {
	s := a + b
	if s < a || s >= P { // overflow or >= P (a,b < P, so s < 2P unless overflow)
		s -= P
	}
	return s
}

func subP(a, b uint64) uint64 {
	if a >= b {
		return a - b
	}
	return a + P - b
}

func negP(a uint64) uint64 {
	if a == 0 {
		return 0
	}
	return P - a
}

// powMod returns base^exp mod m.
func powMod(base, exp, m uint64) uint64 {
	result := uint64(1)
	for exp != 0 {
		if exp&1 != 0 {
			result = mulMod(result, base, m)
		}
		base = mulMod(base, base, m)
		exp >>= 1
	}
	return result
}

// invMod returns a^-1 mod m via Fermat's little theorem (m prime).
func invMod(a, m uint64) uint64 {
	if a == 0 {
		panic("invMod: inverse of zero")
	}
	return powMod(a, m-2, m)
}

func invP(a uint64) uint64 { return invMod(a, P) }

// ---------- affine points (used by the rho walk, where we need x mod 3) ----------

type Point struct {
	X, Y uint64
	Inf  bool
}

func identity() Point { return Point{Inf: true} }

func (p Point) String() string {
	if p.Inf {
		return "O"
	}
	return fmt.Sprintf("(%d, %d)", p.X, p.Y)
}

func (p Point) Equal(o Point) bool {
	if p.Inf || o.Inf {
		return p.Inf == o.Inf
	}
	return p.X == o.X && p.Y == o.Y
}

// OnCurve reports whether p lies on E (the identity counts).
func (p Point) OnCurve() bool {
	if p.Inf {
		return true
	}
	return sqP(p.Y) == addP(addP(mulP(sqP(p.X), p.X), mulP(A, p.X)), B)
}

// Add returns p+q in affine coordinates (one modular inverse).
func Add(p, q Point) Point {
	switch {
	case p.Inf:
		return q
	case q.Inf:
		return p
	case p.X == q.X && addP(p.Y, q.Y) == 0:
		return identity() // p == -q
	}
	var m uint64
	if p.Equal(q) {
		m = mulP(addP(mulP(uint64(3), sqP(p.X)), A), invP(addP(p.Y, p.Y)))
	} else {
		m = mulP(subP(q.Y, p.Y), invP(subP(q.X, p.X)))
	}
	x3 := subP(subP(mulP(m, m), p.X), q.X)
	return Point{X: x3, Y: subP(mulP(m, subP(p.X, x3)), p.Y)}
}

// ---------- Jacobian points (used for scalar multiplication) ----------

// jPoint represents (X/Z^2, Y/Z^3); Z == 0 is the identity.
type jPoint struct{ X, Y, Z uint64 }

// jDouble doubles a Jacobian point. The alpha term is 3*X^2 + a*Z^4
// (Z^4 = delta^2), with a = A for the curve y^2 = x^3 + A*x + B.
func jDouble(p jPoint) jPoint {
	if p.Inf() || p.Y == 0 {
		return jPoint{}
	}
	delta := sqP(p.Z)
	gamma := sqP(p.Y)
	beta := mulP(p.X, gamma)
	alpha := addP(mulP(uint64(3), sqP(p.X)), mulP(A, sqP(delta)))
	x3 := subP(sqP(alpha), mulP(uint64(8), beta))
	y3 := subP(mulP(alpha, subP(mulP(uint64(4), beta), x3)), mulP(uint64(8), sqP(gamma)))
	return jPoint{X: x3, Y: y3, Z: mulP(uint64(2), mulP(p.Y, p.Z))}
}

// jAdd adds two Jacobian points (add-2007-bl).
func jAdd(p, q jPoint) jPoint {
	if p.Inf() {
		return q
	}
	if q.Inf() {
		return p
	}
	Z1Z1 := sqP(p.Z)
	Z2Z2 := sqP(q.Z)
	U1 := mulP(p.X, Z2Z2)
	U2 := mulP(q.X, Z1Z1)
	S1 := mulP(mulP(p.Y, q.Z), Z2Z2)
	S2 := mulP(mulP(q.Y, p.Z), Z1Z1)
	if U1 == U2 {
		if S1 != S2 {
			return jPoint{}
		}
		return jDouble(p)
	}
	H := subP(U2, U1)
	I := sqP(addP(H, H))
	J := mulP(H, I)
	r := mulP(uint64(2), subP(S2, S1))
	V := mulP(U1, I)
	X3 := subP(subP(sqP(r), J), mulP(uint64(2), V))
	Y3 := subP(mulP(r, subP(V, X3)), mulP(uint64(2), mulP(S1, J)))
	// Z3 = ((Z1+Z2)^2 - Z1Z1 - Z2Z2) * H = 2*Z1*Z2*H
	Z3 := mulP(mulP(uint64(2), p.Z), mulP(q.Z, H))
	return jPoint{X: X3, Y: Y3, Z: Z3}
}

func (p jPoint) Inf() bool { return p.Z == 0 }

func (p jPoint) toAffine() Point {
	if p.Inf() {
		return identity()
	}
	zinv := invP(p.Z)
	zinv2 := sqP(zinv)
	return Point{X: mulP(p.X, zinv2), Y: mulP(p.Y, mulP(zinv2, zinv))}
}

// ScalarMul returns k*P by double-and-add in Jacobian coordinates.
func ScalarMul(k uint64, p Point) Point {
	if p.Inf || k == 0 {
		return identity()
	}
	result := jPoint{}
	addend := jPoint{X: p.X, Y: p.Y, Z: 1}
	for i := bits.Len64(k) - 1; i >= 0; i-- {
		result = jDouble(result)
		if k&(uint64(1)<<uint(i)) != 0 {
			result = jAdd(result, addend)
		}
	}
	return result.toAffine()
}

// findPoint returns the first point on E with x >= start, using the
// p ≡ 3 (mod 4) square root: if rhs is a quadratic residue, one root is
// rhs^((p+1)/4).
func findPoint(start uint64) (Point, error) {
	for x := start; ; x++ {
		rhs := addP(addP(mulP(sqP(x), x), mulP(A, x)), B)
		y := powMod(rhs, (P+1)/4, P)
		if sqP(y) == rhs {
			return Point{X: x, Y: y}, nil
		}
	}
}

// Generator returns a generator of the order-Q subgroup: k*P0 for a base
// point P0, verified to have order exactly Q (Q prime, G != O, Q*G == O,
// and N*P0 == O for the claimed group order N).
// Base points of small order are skipped: their cofactor multiple is the
// identity.
func Generator() (Point, error) {
	for start := uint64(1); ; {
		base, err := findPoint(start)
		if err != nil {
			return identity(), err
		}
		g := ScalarMul(K, base)
		if g.Inf {
			start = base.X + 1 // small-order base point; try the next x
			continue
		}
		if !g.OnCurve() {
			return identity(), errors.New("generator is not on the curve")
		}
		if !ScalarMul(Q, g).Inf {
			return identity(), errors.New("Q*G != O: expected order Q")
		}
		if !ScalarMul(N, base).Inf {
			// Sanity check on the claimed group order.
			return identity(), errors.New("N*P0 != O: wrong group order?")
		}
		return g, nil
	}
}
