module

public import DirichletDivisor.FrequencyLocalized.TruncatedThetaReduction

@[expose] public section

set_option linter.style.whitespace false

/-!
# Error propagation for the recursive theta-sum evaluator

The exact reduction `thetaSum n z τ = P · thetaSum m z' τ' + (B(m,n) − B(0,0))` is turned into an
*approximate* evaluator step: replacing the Mordell kernel `K` by an approximation `K'`
(`‖K' u − K u‖ ≤ ε`) and the inner sum by an approximation `S'` (`‖S' − S‖ ≤ δ`) gives an
approximation of the outer sum with error `≤ δ/√(2τ) + ε`  (`thetaSum_approx_step`).

Iterating, the errors telescope (`telescope_error`): if each level satisfies
`e_j ≤ ε + c_j e_{j+1}` and every partial product `∏_{i<j} c_i ≤ C`, then
`e_0 ≤ C (J ε + e_J)`.  Since `n_{j+1} ≤ 2 n_j τ_j` the factors `c_j = 1/√(2τ_j)` satisfy
`∏_{i<j} c_i ≤ √(n_0 / n_j) ≤ √n_0`, so `ε = 2^{-b}/(J√n_0)` suffices.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem thetaBoundary_sub_le (K K' : ℝ → ℂ) (ε : ℝ)
    (hε : ∀ u, -1 / 2 ≤ u → u ≤ 2 → ‖K' u - K u‖ ≤ ε)
    (z τ : ℝ) (m n : ℕ)
    (hl : -1 / 2 ≤ z + (2 * (n : ℝ) - 1) * τ - (m : ℝ) + 1 / 2)
    (hu : z + (2 * (n : ℝ) - 1) * τ - (m : ℝ) + 1 / 2 ≤ 2) :
    ‖thetaBoundary K' z τ m n - thetaBoundary K z τ m n‖ ≤ ε / 2 := by
  unfold thetaBoundary thetaBoundaryR
  have hI : ‖(Complex.I / 2 : ℂ)‖ = 1 / 2 := by simp
  rw [← mul_sub, norm_mul, norm_mul, unitPhase_norm, hI]
  have := hε (z + (2 * (n : ℝ) - 1) * τ - (m : ℝ) + 1 / 2) hl hu
  linarith

theorem thetaPrefactor_norm (z τ : ℝ) :
    ‖thetaPrefactor z τ‖ = 1 / Real.sqrt (2 * τ) := by
  unfold thetaPrefactor
  rw [norm_div, unitPhase_norm, Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _)]

/-- One approximate shortening step. -/
theorem thetaSum_approx_step (K K' : ℝ → ℂ) (τ : ℝ) (hτ : 0 < τ)
    (hD1 : MordellDiff1 K τ) (hD2 : MordellDiff2 K τ) (ε : ℝ)
    (hε : ∀ u, -1 / 2 ≤ u → u ≤ 2 → ‖K' u - K u‖ ≤ ε) (z : ℝ) (hz : |z| ≤ 1 / 2)
    (hτ1 : τ ≤ 1 / 4) (m n : ℕ) (hm1 : (m : ℝ) ≤ 2 * (n : ℝ) * τ)
    (hm2 : 2 * (n : ℝ) * τ < (m : ℝ) + 1) (S' : ℂ) (δ : ℝ)
    (hS : ‖S' - thetaSum m (z / (2 * τ)) (-1 / (4 * τ))‖ ≤ δ) :
    ‖(thetaPrefactor z τ * S' +
        (thetaBoundary K' z τ m n - thetaBoundary K' z τ 0 0)) - thetaSum n z τ‖ ≤
      δ / Real.sqrt (2 * τ) + ε := by
  have hred := thetaSum_reduction K τ hτ hD1 hD2 z m n
  have hz' := abs_le.1 hz
  have h1 := thetaBoundary_sub_le K K' ε hε z τ m n (by nlinarith) (by nlinarith)
  have h2 := thetaBoundary_sub_le K K' ε hε z τ 0 0
    (by simp only [Nat.cast_zero]; nlinarith) (by simp only [Nat.cast_zero]; nlinarith)
  have key : ∀ (P S S' a b c d : ℂ),
      (P * S' + (a - b)) - (P * S + (c - d)) = P * (S' - S) + ((a - c) - (b - d)) := by
    intros
    ring
  rw [hred, key]
  have e1 : ‖thetaPrefactor z τ * (S' - thetaSum m (z / (2 * τ)) (-1 / (4 * τ)))‖ ≤
      δ / Real.sqrt (2 * τ) := by
    rw [norm_mul, thetaPrefactor_norm]
    calc 1 / Real.sqrt (2 * τ) * ‖S' - thetaSum m (z / (2 * τ)) (-1 / (4 * τ))‖
        ≤ 1 / Real.sqrt (2 * τ) * δ :=
          mul_le_mul_of_nonneg_left hS (div_nonneg zero_le_one (Real.sqrt_nonneg _))
      _ = δ / Real.sqrt (2 * τ) := by ring
  have e2 : ‖(thetaBoundary K' z τ m n - thetaBoundary K z τ m n) -
      (thetaBoundary K' z τ 0 0 - thetaBoundary K z τ 0 0)‖ ≤ ε :=
    (norm_sub_le _ _).trans (by linarith)
  exact (norm_add_le _ _).trans (add_le_add e1 e2)

/-- Error telescoping over `J` levels. -/
theorem telescope_error (e c : ℕ → ℝ) (ε C : ℝ) (hc : ∀ j, 0 ≤ c j) (hε : 0 ≤ ε) (J : ℕ)
    (hstep : ∀ j < J, e j ≤ ε + c j * e (j + 1))
    (hP : ∀ j ≤ J, ∏ i ∈ Finset.range j, c i ≤ C) (heJ : 0 ≤ e J) :
    e 0 ≤ C * (J * ε + e J) := by
  have key : ∀ k ≤ J, e 0 ≤ ε * ∑ j ∈ Finset.range k, ∏ i ∈ Finset.range j, c i +
      (∏ i ∈ Finset.range k, c i) * e k := by
    intro k
    induction k with
    | zero => intro _; simp
    | succ k ih =>
      intro hk
      have h1 := ih (Nat.le_of_succ_le hk)
      have h2 := hstep k (Nat.lt_of_succ_le hk)
      have hPk : 0 ≤ ∏ i ∈ Finset.range k, c i := Finset.prod_nonneg (fun i _ => hc i)
      rw [Finset.sum_range_succ, Finset.prod_range_succ]
      nlinarith [mul_le_mul_of_nonneg_left h2 hPk]
  have h := key J le_rfl
  have hsum : ∑ j ∈ Finset.range J, ∏ i ∈ Finset.range j, c i ≤ J * C := by
    calc _ ≤ ∑ j ∈ Finset.range J, C :=
          Finset.sum_le_sum (fun j hj => hP j (le_of_lt (Finset.mem_range.1 hj)))
      _ = J * C := by simp
  have hPJ := hP J le_rfl
  nlinarith [mul_le_mul_of_nonneg_left hsum hε, mul_le_mul_of_nonneg_right hPJ heJ]

end ThreeTen
end DirichletDivisor
