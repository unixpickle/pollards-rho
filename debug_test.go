package main

import "testing"

func affineMul(k uint64, p Point) Point {
	r := identity()
	for i := uint64(0); i < k; i++ {
		r = Add(r, p)
	}
	return r
}

func TestScalarMulVsAffine(t *testing.T) {
	base, err := findPoint(1)
	if err != nil {
		t.Fatal(err)
	}
	if !base.OnCurve() {
		t.Fatalf("base %s not on curve", base)
	}
	for _, k := range []uint64{1, 2, 3, 4, 5, 7, 10, 16, 33} {
		got := ScalarMul(k, base)
		want := affineMul(k, base)
		if !got.Equal(want) {
			t.Errorf("k=%d: Jacobian=%s affine=%s", k, got, want)
		}
	}
}
