module

public import DirichletDivisor.FrequencyLocalized.QuadI2Final

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

open scoped BigOperators

/-- `x^N / N!` decays: for any constant `C`, `C · 2 · x^N/N!` is eventually below `ε`. -/
theorem exists_pow_fact_small (x C ε : ℝ) (hε : 0 < ε) :
    ∃ N0 : ℕ, ∀ N : ℕ, N0 ≤ N → C * (2 * (x ^ N / (N.factorial : ℝ))) < ε := by
  have ht : Filter.Tendsto (fun n : ℕ => x ^ n / (n.factorial : ℝ)) Filter.atTop (nhds 0) := by
    first
      | exact FloorSemiring.tendsto_pow_div_factorial_atTop x
      | exact tendsto_pow_div_factorial_atTop x
  have h := (ht.const_mul (2 : ℝ)).const_mul C
  have h0 : C * (2 * 0) < ε := by simpa using hε
  exact Filter.eventually_atTop.mp (h.eventually (gt_mem_nhds h0))

/-- The norm of the Taylor coefficient `(-(2πiβ))^t/t!` is `(2π|β|)^t/t!`. -/
theorem i2CT_norm (β : ℝ) (t : ℕ) :
    ‖i2CT β t‖ = (2 * Real.pi * |β|) ^ t / (t.factorial : ℝ) := by
  unfold i2CT
  have h : ‖-(2 * (Real.pi : ℂ) * Complex.I * (β : ℂ))‖ = 2 * Real.pi * |β| := by
    rw [norm_neg]
    simp [norm_mul, abs_of_pos Real.pi_pos]
  rw [norm_div, norm_pow, h, Complex.norm_natCast]

/-- The sum part of `i2XErr` is at most `(⌊w⌋+1) · exp(2π|β|(w+1)²) · G`, uniformly in `T`. -/
theorem i2XErr_sum_le (β w ρ : ℝ) (hρ : 0 ≤ ρ) (T N : ℕ) :
    ∑ t ∈ Finset.range T, ‖i2CT β t‖ *
        (((⌊w⌋₊ : ℝ) + 1) * ((w + 1) ^ (2 * t) *
          (2 * (2 * Real.pi * ρ) ^ N / (N.factorial : ℝ)))) ≤
      (((⌊w⌋₊ : ℝ) + 1) * Real.exp (2 * Real.pi * |β| * (w + 1) ^ 2)) *
        (2 * ((2 * Real.pi * ρ) ^ N / (N.factorial : ℝ))) := by
  have hpi := Real.pi_pos
  set A : ℝ := (⌊w⌋₊ : ℝ) + 1 with hA
  set G : ℝ := 2 * ((2 * Real.pi * ρ) ^ N / (N.factorial : ℝ)) with hG
  have hGeq : 2 * (2 * Real.pi * ρ) ^ N / (N.factorial : ℝ) = G := by
    rw [hG, mul_div_assoc]
  have hx : 0 ≤ 2 * Real.pi * |β| * (w + 1) ^ 2 := by positivity
  have hsum : ∑ t ∈ Finset.range T, (2 * Real.pi * |β| * (w + 1) ^ 2) ^ t / (t.factorial : ℝ) ≤
      Real.exp (2 * Real.pi * |β| * (w + 1) ^ 2) :=
    Real.sum_le_exp_of_nonneg hx T
  have hA0 : 0 ≤ A := by rw [hA]; positivity
  have hG0 : 0 ≤ G := by rw [hG]; positivity
  calc ∑ t ∈ Finset.range T, ‖i2CT β t‖ * (A * ((w + 1) ^ (2 * t) *
          (2 * (2 * Real.pi * ρ) ^ N / (N.factorial : ℝ))))
      = (A * G) * ∑ t ∈ Finset.range T,
          (2 * Real.pi * |β| * (w + 1) ^ 2) ^ t / (t.factorial : ℝ) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun t _ => ?_)
        rw [i2CT_norm, hGeq, pow_mul,
          show (2 * Real.pi * |β| * (w + 1) ^ 2) ^ t =
            (2 * Real.pi * |β|) ^ t * ((w + 1) ^ 2) ^ t from mul_pow _ _ _]
        ring
    _ ≤ (A * G) * Real.exp (2 * Real.pi * |β| * (w + 1) ^ 2) :=
        mul_le_mul_of_nonneg_left hsum (mul_nonneg hA0 hG0)
    _ = (A * Real.exp (2 * Real.pi * |β| * (w + 1) ^ 2)) * G := by ring

/-- **Parameter choice for I2.**  For any `ε > 0` there are `T, N` satisfying the two Taylor-range
conditions with `i2XErr ≤ ε`. -/
theorem i2XErr_eps (β w ρ ε : ℝ) (hε : 0 < ε) (hw : 0 ≤ w) (hρ : 0 ≤ ρ) :
    ∃ T N : ℕ, 4 * Real.pi * |β| * w ^ 2 ≤ (T : ℝ) + 1 ∧
      4 * Real.pi * ρ ≤ (N : ℝ) + 1 ∧ i2XErr β w ρ T N ≤ ε := by
  have hpi := Real.pi_pos
  have hε2 : 0 < ε / 2 := by positivity
  obtain ⟨T0, hT0⟩ := exists_pow_fact_small (2 * Real.pi * |β| * w ^ 2) w (ε / 2) hε2
  set C2 : ℝ := ((⌊w⌋₊ : ℝ) + 1) * Real.exp (2 * Real.pi * |β| * (w + 1) ^ 2) with hC2
  obtain ⟨N0, hN0⟩ := exists_pow_fact_small (2 * Real.pi * ρ) C2 (ε / 2) hε2
  refine ⟨max T0 ⌈4 * Real.pi * |β| * w ^ 2⌉₊, max N0 ⌈4 * Real.pi * ρ⌉₊, ?_, ?_, ?_⟩
  · have h1 := Nat.le_ceil (4 * Real.pi * |β| * w ^ 2)
    have h2 : ((⌈4 * Real.pi * |β| * w ^ 2⌉₊ : ℕ) : ℝ) ≤
        ((max T0 ⌈4 * Real.pi * |β| * w ^ 2⌉₊ : ℕ) : ℝ) := by
      exact Nat.cast_le.mpr (le_max_right T0 _)
    linarith
  · have h1 := Nat.le_ceil (4 * Real.pi * ρ)
    have h2 : ((⌈4 * Real.pi * ρ⌉₊ : ℕ) : ℝ) ≤
        ((max N0 ⌈4 * Real.pi * ρ⌉₊ : ℕ) : ℝ) := by
      exact Nat.cast_le.mpr (le_max_right N0 _)
    linarith
  · set T : ℕ := max T0 ⌈4 * Real.pi * |β| * w ^ 2⌉₊ with hT
    set N : ℕ := max N0 ⌈4 * Real.pi * ρ⌉₊ with hN
    have h1 := hT0 T (le_max_left _ _)
    have h2 := hN0 N (le_max_left _ _)
    have hsum := i2XErr_sum_le β w ρ hρ T N
    unfold i2XErr
    have hE1 : w * (2 * (2 * Real.pi * |β| * w ^ 2) ^ T / (T.factorial : ℝ)) =
        w * (2 * ((2 * Real.pi * |β| * w ^ 2) ^ T / (T.factorial : ℝ))) := by
      rw [mul_div_assoc]
    rw [hE1]
    linarith

/-- **I2 branch, parameters chosen.**  For every `ε > 0` there are `T, N` such that the weighted
integral of the inner quadratic-phase integral equals the explicit finite Airy combination
`i2AiryP` up to `Y^j · ε · (b-a)`. -/
theorem quad_I2_eps (c η4 η3 η0 β w p q a b Y ρ ε : ℝ) (j : ℕ) (hab : a ≤ b)
    (hε : 0 < ε) (hw : 0 ≤ w) (hρ0 : 0 ≤ ρ) (hY : ∀ y ∈ Set.Icc a b, |y| ≤ Y)
    (hρ : ∀ y ∈ Set.Icc a b, |p + q * y| ≤ ρ) :
    ∃ T N : ℕ,
      ‖(∫ y in a..b, i2Wt c η4 η3 η0 j y *
            ∫ x in (0 : ℝ)..w, quadPhase (p + q * y) β (x : ℂ)) -
          i2AiryP c η4 η3 η0 a b j β w p q T N‖ ≤ (Y ^ j * ε) * (b - a) := by
  obtain ⟨T, N, hT, hN, hE⟩ := i2XErr_eps β w ρ ε hε hw hρ0
  refine ⟨T, N, ?_⟩
  have h := quad_I2_assemble c η4 η3 η0 β w p q a b Y ρ j T N hab hw hY hρ hT hN
  refine h.trans ?_
  have hY0 : 0 ≤ Y ^ j := by
    have hy : 0 ≤ Y := by
      have := hY a ⟨le_rfl, hab⟩
      exact le_trans (abs_nonneg a) this
    positivity
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hE hY0) (sub_nonneg.mpr hab)

end ThreeTen
end DirichletDivisor
