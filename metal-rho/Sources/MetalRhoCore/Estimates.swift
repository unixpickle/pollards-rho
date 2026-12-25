import Foundation

/// Remaining-work estimates for Pollard's rho on the ecdlp-80 curve.
///
/// Uses the Rayleigh survival model P(T > k) = exp(-k^2 / n), where T
/// is the number of steps until a collision and n is the group order.
/// Its unconditional mean is sqrt(pi n / 4) -- the standard expected
/// work for distinguished-point rho -- and its conditional form
/// P(T > k + t | T > k) = exp(-((k+t)^2 - k^2) / n) gives closed
/// forms for the remaining median and mean:
///
///   median: sqrt(k^2 + n ln 2) - k
///   mean:   (sqrt(pi n) / 2) * exp(k^2 / n) * erfc(k / sqrt(n))
public enum RhoEstimates {
    /// Group order as a Double (53-bit mantissa; plenty for estimates).
    public static var groupOrder: Double {
        var v = 0.0
        for (i, limb) in MetalRhoCore.groupOrder.c.enumerated() {
            v += Double(limb) * pow(2.0, Double(16 * i))
        }
        return v
    }

    public static func survival(_ steps: Double) -> Double {
        exp(-steps * steps / groupOrder)
    }

    public static func probabilityFound(_ steps: Double) -> Double {
        1 - survival(steps)
    }

    /// Median additional steps to a collision, given `steps` done.
    public static func medianRemainingSteps(_ steps: Double) -> Double {
        sqrt(steps * steps + groupOrder * log(2)) - steps
    }

    /// Mean additional steps to a collision, given `steps` done.
    public static func meanRemainingSteps(_ steps: Double) -> Double {
        sqrt(Double.pi * groupOrder) / 2 * scaledErfc(steps / sqrt(groupOrder))
    }

    /// exp(x^2) * erfc(x), computed without overflow for large x
    /// via the asymptotic series erfcx(x) ~ 1/(x sqrt(pi)) *
    /// (1 - 1/(2x^2) + 3/(4x^4) - 15/(8x^6)).
    private static func scaledErfc(_ x: Double) -> Double {
        if x > 10 {
            let inv = 1 / (x * x)
            return 1 / (x * sqrt(Double.pi)) * (1 - inv / 2 + 3 * inv * inv / 4 - 15 * inv * inv * inv / 8)
        }
        return exp(x * x) * erfc(x)
    }
}
