package main

import (
	"fmt"
	"math/rand"
	"os"
	"time"
)

func main() {
	g, err := Generator()
	if err != nil {
		fmt.Fprintln(os.Stderr, "generator:", err)
		os.Exit(1)
	}
	fmt.Printf("curve: y^2 = x^3 + x over F_p\n")
	fmt.Printf("p = %d (%d bits, p%%4=%d)\n", P, 64, P%4)
	fmt.Printf("q = %d (prime subgroup order, ~2^%d)\n", Q, 32)
	fmt.Printf("cofactor k = (p+1)/q = %d\n", K)
	fmt.Printf("G = %s\n\n", g)

	// Secret: fixed for reproducibility (any value in [1, q-1] works).
	x := uint64(123456789)
	if len(os.Args) > 1 {
		// Optional: use a random secret instead.
		x = uint64(rand.New(rand.NewSource(time.Now().UnixNano())).Int63n(int64(Q-1)) + 1)
	}
	target := ScalarMul(x, g)
	fmt.Printf("secret x = %d\n", x)
	fmt.Printf("target Q = x*G = %s\n\n", target)

	t0 := time.Now()
	got, steps := PollardRho(g, target)
	elapsed := time.Since(t0)

	fmt.Printf("Pollard's rho: recovered x = %d\n", got)
	fmt.Printf("steps: %d  elapsed: %s\n", steps, elapsed)
	if got == x && ScalarMul(got, g).Equal(target) {
		fmt.Println("VERIFIED: x*G == Q")
	} else {
		fmt.Fprintf(os.Stderr, "MISMATCH: got %d, want %d\n", got, x)
		os.Exit(1)
	}
}
