module

public import DirichletDivisor.FrequencyLocalized.AiryDispatch

@[expose] public section

set_option linter.style.whitespace false

/-!
# Operation ledger for the real-saddle Airy evaluator

Cost model (word operations on fixed-precision complex numbers, each unit one add/mul/div or one
call of a primitive `sqrt`/`exp`/`cos`/`sin`, whose own bit-cost is polylog in the precision):

* the `n` moment terms of `saddleTotalApprox i c β K n nE`: the coefficient
  `uRot^(i+1) (2πi c uRot³)^m / m!` by the recurrence `coeff_{m+1} = coeff_m · (2πi c uRot³)/(m+1)`
  (≤ 10 ops per `m`), and the Gaussian moments `M_0..M_{i+3n}` by the two-step recurrence of
  `saddleFullMoment` (4 ops per index);
* the end polynomial `endPolyP i c β K nE`: degree `D - 1 = i + 3 nE`, built by Horner/convolution
  in `10 D²` ops, its moments `p!/a^(p+1)` by recurrence (`3 D` ops), and a constant `20` for
  `sqrt`, `endPhase`, `endRate`, `uRot`.

The Airy value is the binomially weighted sum over `i ≤ j` of two such approximants (for `c`
and `-c`); the binomial/phase combination costs `6` ops per `i`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Operation count of `saddleTotalApprox i c β K n nE`. -/
def saddleApproxOps (i n nE : ℕ) : ℕ :=
  10 * n + 4 * (i + 3 * n + 1) + 10 * (i + 3 * nE + 1) ^ 2 + 3 * (i + 3 * nE + 1) + 20

/-- Operation count of the real-saddle Airy value (both signs, all `i ≤ j`). -/
def airyRealSaddleOps (j n nE n2 nE2 : ℕ) : ℕ :=
  ∑ i ∈ Finset.range (j + 1), (saddleApproxOps i n nE + saddleApproxOps i n2 nE2 + 6)

theorem saddleApproxOps_le (i j n nE A : ℕ) (hi : i ≤ j) (hn : n ≤ A) (hE : nE ≤ A) :
    saddleApproxOps i n nE ≤ 26 * (j + 3 * A + 2) ^ 2 := by
  unfold saddleApproxOps
  have hD : i + 3 * nE + 1 ≤ j + 3 * A + 2 := by omega
  have hD2 : (i + 3 * nE + 1) ^ 2 ≤ (j + 3 * A + 2) ^ 2 := Nat.pow_le_pow_left hD 2
  have hu2 : 2 ≤ j + 3 * A + 2 := by omega
  have h1 : j + 3 * A + 2 ≤ (j + 3 * A + 2) ^ 2 := by nlinarith
  have h2 : 20 ≤ 5 * (j + 3 * A + 2) ^ 2 := by nlinarith
  generalize (i + 3 * nE + 1) ^ 2 = a at *
  generalize (j + 3 * A + 2) ^ 2 = b at *
  omega

theorem airyRealSaddleOps_le (j n nE n2 nE2 A : ℕ) (hn : n ≤ A) (hE : nE ≤ A)
    (hn2 : n2 ≤ A) (hE2 : nE2 ≤ A) :
    airyRealSaddleOps j n nE n2 nE2 ≤ 60 * (j + 1) * (j + 3 * A + 2) ^ 2 := by
  unfold airyRealSaddleOps
  have hu2 : 2 ≤ j + 3 * A + 2 := by omega
  have h6 : 6 ≤ 2 * (j + 3 * A + 2) ^ 2 := by nlinarith
  calc _ ≤ ∑ i ∈ Finset.range (j + 1), 60 * (j + 3 * A + 2) ^ 2 := by
        apply Finset.sum_le_sum
        intro i hi
        have hij : i ≤ j := by simp only [Finset.mem_range] at hi; omega
        have a1 := saddleApproxOps_le i j n nE A hij hn hE
        have a2 := saddleApproxOps_le i j n2 nE2 A hij hn2 hE2
        omega
    _ = 60 * (j + 1) * (j + 3 * A + 2) ^ 2 := by
        simp [Finset.sum_const, Finset.card_range]
        ring

/-- Real-valued form: if the orders are bounded by a real `X` (e.g. `satNBound`/`satNV`), the
operation count is at most `60 (j+1) (j + 3X + 2)²`. -/
theorem airyRealSaddleOps_le_real (j n nE n2 nE2 : ℕ) (X : ℝ)
    (hn : (n : ℝ) ≤ X) (hE : (nE : ℝ) ≤ X) (hn2 : (n2 : ℝ) ≤ X) (hE2 : (nE2 : ℝ) ≤ X) :
    (airyRealSaddleOps j n nE n2 nE2 : ℝ) ≤ 60 * ((j : ℝ) + 1) * ((j : ℝ) + 3 * X + 2) ^ 2 := by
  have hle := airyRealSaddleOps_le j n nE n2 nE2 (max (max n nE) (max n2 nE2))
    (by omega) (by omega) (by omega) (by omega)
  have hA : ((max (max n nE) (max n2 nE2) : ℕ) : ℝ) ≤ X := by
    rcases le_total n nE with h1 | h1 <;> rcases le_total n2 nE2 with h2 | h2 <;>
      simp [max_eq_left, max_eq_right, h1, h2] <;>
      first | linarith | (rcases le_total nE n2 with h3 | h3 <;> simp [h3] <;> linarith) |
        (rcases le_total nE nE2 with h3 | h3 <;> simp [h3] <;> linarith) |
        (rcases le_total n n2 with h3 | h3 <;> simp [h3] <;> linarith) |
        (rcases le_total n nE2 with h3 | h3 <;> simp [h3] <;> linarith)
  have hc : (airyRealSaddleOps j n nE n2 nE2 : ℝ) ≤
      60 * ((j : ℝ) + 1) * ((j : ℝ) + 3 * ((max (max n nE) (max n2 nE2) : ℕ) : ℝ) + 2) ^ 2 := by
    exact_mod_cast hle
  refine hc.trans ?_
  have h0 : (0 : ℝ) ≤ (j : ℝ) + 3 * ((max (max n nE) (max n2 nE2) : ℕ) : ℝ) + 2 := by positivity
  have h1 : (j : ℝ) + 3 * ((max (max n nE) (max n2 nE2) : ℕ) : ℝ) + 2 ≤ (j : ℝ) + 3 * X + 2 := by
    linarith
  have h2 := pow_le_pow_left₀ h0 h1 2
  have h3 : (0 : ℝ) ≤ 60 * ((j : ℝ) + 1) := by positivity
  exact mul_le_mul_of_nonneg_left h2 h3

end ThreeTen
end DirichletDivisor
