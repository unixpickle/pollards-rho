package main

import (
	"fmt"
	"math/bits"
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
	fmt.Printf("curve: y^2 = x^3 + %dx + %d over F_p\n", A, B)
	fmt.Printf("p = %d (%d bits, p%%4=%d)\n", P, bits.Len64(P), P%4)
	fmt.Printf("|E(F_p)| = %d (trace %d, embedding degree %d)\n", N, Trace, EmbeddingDegree)
	fmt.Printf("q = %d (prime subgroup order, ~2^%d)\n", Q, bits.Len64(Q)-1)
	fmt.Printf("cofactor k = |E(F_p)|/q = %d\n", K)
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
