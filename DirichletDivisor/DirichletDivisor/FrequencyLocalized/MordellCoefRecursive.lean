module

public import DirichletDivisor.FrequencyLocalized.MordellCoefRecursion

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit finite recursion for the Mordell remainder coefficients

The analytic coefficient `mordellCoef σ j` is originally obtained from a Cauchy power series.
`mordellCoef_recursion` proves the convolution identity with the Taylor coefficients of
`cosh(mordellA * z)` and the Gaussian numerator.  This file turns that identity into an actual
finite-stage recursive sequence and proves that its diagonal entries are exactly the analytic
coefficients.

Consequently the coefficients needed by `Rapprox` can be generated with finite sums and the
recurrence
`c₀ = 1`,
`c_{n+1} = g_{n+1} - ∑_{i<n+1} h_{i+1} c_{n-i}`.
There is no Cauchy-series evaluation in this recursive specification.  This is the algebraic
entry point for the remaining fixed-point implementation of the low-band Mordell kernel.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The zeroth Taylor coefficient of the scaled hyperbolic cosine is one. -/
theorem mordellHcoef_zero : mordellHcoef 0 = 1 := by
  simp [mordellHcoef]

/-- The finite-stage coefficient table.  At stage `n`, entries through index `n` have
been fixed.  The new entry at index `n+1` is obtained by solving the convolution identity
for its leading coefficient `h₀=1`. -/
noncomputable def mordellCoefRecSeq (σ : ℝ) : ℕ → ℕ → ℂ
  | 0, k => if k = 0 then 1 else 0
  | n + 1, k =>
      if k ≤ n then mordellCoefRecSeq σ n k
      else if k = n + 1 then
        mordellGaussCoef σ (n + 1) -
          ∑ i ∈ Finset.range (n + 1),
            mordellHcoef (i + 1) * mordellCoefRecSeq σ n (n - i)
      else 0

/-- Entries already present at stage `n` are unchanged at stage `n+1`. -/
theorem mordellCoefRecSeq_succ_of_le (σ : ℝ) (n k : ℕ) (hk : k ≤ n) :
    mordellCoefRecSeq σ (n + 1) k = mordellCoefRecSeq σ n k := by
  simp [mordellCoefRecSeq, hk]

/-- The newly appended coefficient is the finite convolution recurrence. -/
theorem mordellCoefRecSeq_succ_head (σ : ℝ) (n : ℕ) :
    mordellCoefRecSeq σ (n + 1) (n + 1) =
      mordellGaussCoef σ (n + 1) -
        ∑ i ∈ Finset.range (n + 1),
          mordellHcoef (i + 1) * mordellCoefRecSeq σ n (n - i) := by
  simp [mordellCoefRecSeq]

/-- The newly appended entry agrees with the analytic Cauchy coefficient, provided the
previous stage agrees at every earlier index. -/
theorem mordellCoefRecSeq_succ_head_eq (σ : ℝ) (n : ℕ)
    (hprev : ∀ k ≤ n, mordellCoefRecSeq σ n k = mordellCoef σ k) :
    mordellCoefRecSeq σ (n + 1) (n + 1) = mordellCoef σ (n + 1) := by
  rw [mordellCoefRecSeq_succ_head]
  have hsplit :
      (∑ i ∈ Finset.range (n + 2),
        mordellHcoef i * mordellCoef σ (n + 1 - i)) =
      (∑ i ∈ Finset.range (n + 1),
        mordellHcoef (i + 1) * mordellCoef σ (n - i)) +
        mordellHcoef 0 * mordellCoef σ (n + 1) := by
    have hsucc := Finset.sum_range_succ'
      (fun i => mordellHcoef i * mordellCoef σ (n + 1 - i)) (n + 1)
    have hlen : n + 1 + 1 = n + 2 := by omega
    rw [hlen] at hsucc
    calc
      (∑ i ∈ Finset.range (n + 2),
          mordellHcoef i * mordellCoef σ (n + 1 - i)) =
        (∑ i ∈ Finset.range (n + 1),
          mordellHcoef (i + 1) * mordellCoef σ (n + 1 - (i + 1))) +
          mordellHcoef 0 * mordellCoef σ (n + 1) := hsucc
      _ = (∑ i ∈ Finset.range (n + 1),
          mordellHcoef (i + 1) * mordellCoef σ (n - i)) +
          mordellHcoef 0 * mordellCoef σ (n + 1) := by
        congr 1
        apply Finset.sum_congr rfl
        intro i hi
        have hi' : i ≤ n := by
          exact Nat.le_of_lt_succ (Finset.mem_range.mp hi)
        rw [show n + 1 - (i + 1) = n - i by omega]
  have hconv := mordellCoef_recursion σ (n + 1)
  rw [hsplit] at hconv
  have hconv' :
      (∑ i ∈ Finset.range (n + 1),
        mordellHcoef (i + 1) * mordellCoef σ (n - i)) +
        mordellCoef σ (n + 1) = mordellGaussCoef σ (n + 1) := by
    simpa [mordellHcoef_zero] using hconv
  have hrecSum :
      (∑ i ∈ Finset.range (n + 1),
        mordellHcoef (i + 1) * mordellCoefRecSeq σ n (n - i)) =
      ∑ i ∈ Finset.range (n + 1),
        mordellHcoef (i + 1) * mordellCoef σ (n - i) := by
    apply Finset.sum_congr rfl
    intro i hi
    have hi' : i < n + 1 := Finset.mem_range.mp hi
    exact congrArg (fun z : ℂ => mordellHcoef (i + 1) * z)
      (hprev (n - i) (by omega))
  have hformula :
      mordellCoef σ (n + 1) =
        mordellGaussCoef σ (n + 1) -
          ∑ i ∈ Finset.range (n + 1),
            mordellHcoef (i + 1) * mordellCoef σ (n - i) := by
    calc
      mordellCoef σ (n + 1) =
          (mordellCoef σ (n + 1) +
            ∑ i ∈ Finset.range (n + 1),
              mordellHcoef (i + 1) * mordellCoef σ (n - i)) -
            ∑ i ∈ Finset.range (n + 1),
              mordellHcoef (i + 1) * mordellCoef σ (n - i) := by ring
      _ = mordellGaussCoef σ (n + 1) -
            ∑ i ∈ Finset.range (n + 1),
              mordellHcoef (i + 1) * mordellCoef σ (n - i) := by
        rw [show
          mordellCoef σ (n + 1) +
              (∑ i ∈ Finset.range (n + 1),
                mordellHcoef (i + 1) * mordellCoef σ (n - i)) =
            (∑ i ∈ Finset.range (n + 1),
                mordellHcoef (i + 1) * mordellCoef σ (n - i)) +
              mordellCoef σ (n + 1) by ring, hconv']
  rw [hrecSum, hformula]

/-- Every entry at a finite stage is the corresponding analytic Taylor coefficient. -/
theorem mordellCoefRecSeq_eq (σ : ℝ) :
    ∀ n k : ℕ, k ≤ n → mordellCoefRecSeq σ n k = mordellCoef σ k := by
  have hzero : mordellCoef σ 0 = 1 := by
    simpa [mordellHcoef, mordellGaussCoef, mordellGt] using
      (mordellCoef_recursion σ 0)
  intro n
  induction n with
  | zero =>
      intro k hk
      have hk0 : k = 0 := by omega
      subst k
      simp [mordellCoefRecSeq, hzero]
  | succ n ih =>
      intro k hk
      by_cases hk' : k ≤ n
      · rw [mordellCoefRecSeq_succ_of_le σ n k hk']
        exact ih k hk'
      · have hkeq : k = n + 1 := by omega
        subst k
        exact mordellCoefRecSeq_succ_head_eq σ n ih

/-- The recursive coefficient used by the finite evaluator. -/
noncomputable def mordellCoefRec (σ : ℝ) (j : ℕ) : ℂ :=
  mordellCoefRecSeq σ j j

/-- **Identification theorem:** the finite recursive coefficient is exactly the analytic
Taylor coefficient used in the remainder approximation. -/
theorem mordellCoefRec_eq (σ : ℝ) (j : ℕ) :
    mordellCoefRec σ j = mordellCoef σ j :=
  mordellCoefRecSeq_eq σ j j le_rfl

/-- The recursive coefficient sequence unfolds using only the finite convolution formula. -/
theorem mordellCoefRec_succ (σ : ℝ) (n : ℕ) :
    mordellCoefRec σ (n + 1) =
      mordellGaussCoef σ (n + 1) -
        ∑ i ∈ Finset.range (n + 1),
          mordellHcoef (i + 1) * mordellCoefRec σ (n - i) := by
  rw [mordellCoefRec, mordellCoefRecSeq_succ_head]
  congr 1
  apply Finset.sum_congr rfl
  intro i hi
  have hi' : i < n + 1 := Finset.mem_range.mp hi
  have hseq := mordellCoefRecSeq_eq σ n (n - i) (by omega)
  have hrec := mordellCoefRec_eq σ (n - i)
  exact congrArg (fun z : ℂ => mordellHcoef (i + 1) * z)
    (hseq.trans hrec.symm)

end ThreeTen
end DirichletDivisor
