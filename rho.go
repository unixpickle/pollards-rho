package main

import "math/bits"

// Pollard's rho (Floyd's cycle detection) for the discrete log
// Q = x*G in the subgroup of order Q (prime).
//
// The walk carries a representation P = a*G + b*Q. Each step partitions
// on x mod 3:
//   x%3 == 0: P <- P + G   (a += 1)
//   x%3 == 1: P <- P + Q   (b += 1)
//   x%3 == 2: P <- 2*P     (a *= 2, b *= 2)
// On a collision P1 == P2 with representations (a1,b1), (a2,b2):
//   (a1-a2)*G = (b2-b1)*Q  =>  x = (a1-a2) * (b2-b1)^-1  (mod Q)

func addMod(a, b uint64) uint64 {
	s := a + b
	if s >= Q {
		s -= Q
	}
	return s
}

func subMod(a, b uint64) uint64 {
	if a >= b {
		return a - b
	}
	return a + Q - b
}

func mulModQ(a, b uint64) uint64 {
	hi, lo := bits.Mul64(a, b)
	_, r := bits.Div64(hi, lo, Q)
	return r
}

func invModQ(a uint64) uint64 {
	if a == 0 {
		panic("invModQ: inverse of zero")
	}
	return powMod(a, Q-2, Q)
}

// step advances (pt, a, b) one rho step, updating the representation.
func step(pt Point, a, b uint64, g, target Point) (Point, uint64, uint64) {
	switch pt.X % 3 {
	case 0:
		return Add(pt, g), addMod(a, 1), b
	case 1:
		return Add(pt, target), a, addMod(b, 1)
	default:
		return Add(pt, pt), mulModQ(a, 2), mulModQ(b, 2)
	}
}

// PollardRho returns x with target == x*g, and the number of steps taken.
// Restarts with a fresh start point if a collision has b1 == b2 (the
// equation degenerates) or the walk hits the identity.
func PollardRho(g, target Point) (uint64, uint64) {
	var total uint64
	start := uint64(0)
	for {
		// Fresh start: start*G + start*Q (start != 0 to avoid trivialities).
		start++
		if start >= Q {
			start = 1
		}
		tortoise := Add(ScalarMul(start, g), ScalarMul(start, target))
		ta, tb := start, start
		hare := tortoise
		ha, hb := ta, tb
		for {
			hare, ha, hb = step(hare, ha, hb, g, target)
			hare, ha, hb = step(hare, ha, hb, g, target)
			tortoise, ta, tb = step(tortoise, ta, tb, g, target)
			total++
			if tortoise.Inf || hare.Inf {
				break // degenerate walk: restart
			}
			if tortoise.Equal(hare) {
				den := subMod(hb, tb) // b2 - b1
				if den == 0 {
					break // degenerate collision: restart
				}
				x := mulModQ(subMod(ta, ha), invModQ(den)) // (a1-a2)/(b2-b1)
				if ScalarMul(x, g).Equal(target) {
					return x, total
				}
				break // false collision safety net: restart
			}
		}
	}
}
