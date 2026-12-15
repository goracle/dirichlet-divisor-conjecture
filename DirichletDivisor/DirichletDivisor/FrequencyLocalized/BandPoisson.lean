module

public import DirichletDivisor.ThreeTen.ColumnPoisson

@[expose] public section

set_option linter.style.whitespace false

/-!
# Poisson summation in the harmonic `n` for a smooth band weight

For a `C²` weight `w` supported in `(m, M)` (so `w` vanishes at and beyond the integer
endpoints), and the cosine transform on `[m, M]`

  `bandCos w m M y = ∫_m^M w(t) cos(2π t y) dt`,

`poisson_band_identity` states, for every real `x`,

  `Σ_{n ∈ (m, M]} w(n) cos(2π n x) = bandCos x + Σ_{k ≥ 1} (bandCos (x+k) + bandCos (x−k))`

as a `HasSum`.  This is `poisson_of_contDiffOn` applied to `t ↦ w(t) cos(2π t x)`, followed by
`2 cos(2π k t) cos(2π t x) = cos(2π t (x+k)) + cos(2π t (x−k))`.  It is the identity (B1) of
`notes/3-10_band_identity_plan.md`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Finset intervalIntegral

/-- Cosine transform of a band weight on the integer interval `[m, M]`. -/
noncomputable def bandCos (w : ℝ → ℝ) (m M : ℕ) (y : ℝ) : ℝ :=
  ∫ t in (m : ℝ)..M, w t * Real.cos (2 * Real.pi * t * y)

theorem bandCos_integrand_continuous (w : ℝ → ℝ) (hw : Continuous w) (y : ℝ) :
    Continuous (fun t : ℝ => w t * Real.cos (2 * Real.pi * t * y)) := by
  fun_prop

/-- Product-to-sum for one dual frequency `k+1`. -/
theorem two_mul_cos_cos_integral (w : ℝ → ℝ) (hw : Continuous w) (m M : ℕ)
    (x : ℝ) (k : ℕ) :
    2 * ∫ t in (m : ℝ)..M,
        Real.cos (2 * Real.pi * ((k : ℝ) + 1) * t) *
          (w t * Real.cos (2 * Real.pi * t * x)) =
      bandCos w m M (x + ((k : ℝ) + 1)) + bandCos w m M (x - ((k : ℝ) + 1)) := by
  unfold bandCos
  rw [← intervalIntegral.integral_add
    ((bandCos_integrand_continuous w hw _).intervalIntegrable _ _)
    ((bandCos_integrand_continuous w hw _).intervalIntegrable _ _)]
  rw [← intervalIntegral.integral_const_mul]
  apply intervalIntegral.integral_congr
  intro t _
  dsimp only
  have e1 : 2 * Real.pi * t * (x + ((k : ℝ) + 1)) =
      2 * Real.pi * t * x + 2 * Real.pi * ((k : ℝ) + 1) * t := by ring
  have e2 : 2 * Real.pi * t * (x - ((k : ℝ) + 1)) =
      2 * Real.pi * t * x - 2 * Real.pi * ((k : ℝ) + 1) * t := by ring
  rw [e1, e2, Real.cos_add, Real.cos_sub]
  ring

/-- **Poisson summation in `n` for a smooth band weight.** -/
theorem poisson_band_identity (w : ℝ → ℝ) (hw : ContDiffOn ℝ 2 w (Set.Ioi 0))
    (hwc : Continuous w) (m M : ℕ)
    (hm : 1 ≤ m) (hmM : m ≤ M)
    (hlo : ∀ t : ℝ, t ≤ (m : ℝ) → w t = 0)
    (hhi : ∀ t : ℝ, (M : ℝ) ≤ t → w t = 0) (x : ℝ) :
    HasSum
      (fun k : ℕ =>
        bandCos w m M (x + ((k : ℝ) + 1)) + bandCos w m M (x - ((k : ℝ) + 1)))
      (∑ n ∈ Finset.Ioc m M, w (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - bandCos w m M x) := by
  obtain ⟨g, hg⟩ : ∃ g : ℝ → ℂ,
      g = fun t => ((w t * Real.cos (2 * Real.pi * t * x) : ℝ) : ℂ) :=
    ⟨_, rfl⟩
  have hgc : ContDiffOn ℝ 2 g (Set.Ioi 0) := by
    have h1 : ContDiffOn ℝ 2
        (fun t : ℝ => w t * Real.cos (2 * Real.pi * t * x)) (Set.Ioi 0) :=
      hw.mul (by fun_prop : ContDiff ℝ 2
        (fun t : ℝ => Real.cos (2 * Real.pi * t * x))).contDiffOn
    have h3 := Complex.ofRealCLM.contDiff.comp_contDiffOn h1
    rw [hg]
    simpa [Function.comp_def] using h3
  have hP := poisson_of_contDiffOn g hgc m M hm hmM
  have hgM : g (M : ℝ) = 0 := by
    rw [hg]
    simp [hhi (M : ℝ) le_rfl]
  have hgm : g (m : ℝ) = 0 := by
    rw [hg]
    simp [hlo (m : ℝ) le_rfl]
  rw [hgM, hgm] at hP
  have hRe := Complex.reCLM.hasSum hP
  have hterm : ∀ k : ℕ,
      Complex.reCLM (2 * ∫ t in (m : ℝ)..M, cosW (k + 1) t * g t) =
        bandCos w m M (x + ((k : ℝ) + 1)) + bandCos w m M (x - ((k : ℝ) + 1)) := by
    intro k
    have hint : ∫ t in (m : ℝ)..M, cosW (k + 1) t * g t =
        ((∫ t in (m : ℝ)..M,
          Real.cos (2 * Real.pi * ((k : ℝ) + 1) * t) *
            (w t * Real.cos (2 * Real.pi * t * x)) : ℝ) : ℂ) := by
      rw [← intervalIntegral.integral_ofReal]
      apply intervalIntegral.integral_congr
      intro t _
      simp only [cosW, hg]
      push_cast <;> ring
    rw [hint, ← two_mul_cos_cos_integral w hwc m M x k]
    simp
  have hval :
      Complex.reCLM
          (∑ j ∈ Finset.Ioc m M, g (j : ℝ) - (∫ t in (m : ℝ)..M, g t) -
            (0 - 0) / 2) =
        ∑ n ∈ Finset.Ioc m M, w (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
          - bandCos w m M x := by
    have h1 : ∑ j ∈ Finset.Ioc m M, g (j : ℝ) =
        ((∑ n ∈ Finset.Ioc m M,
          w (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x) : ℝ) : ℂ) := by
      rw [Complex.ofReal_sum]
      apply Finset.sum_congr rfl
      intro n _
      rw [hg]
    have h2 : ∫ t in (m : ℝ)..M, g t = ((bandCos w m M x : ℝ) : ℂ) := by
      unfold bandCos
      rw [hg, ← intervalIntegral.integral_ofReal]
    rw [h1, h2, ← Complex.ofReal_sub]
    simp only [sub_self, zero_div, sub_zero, Complex.reCLM_apply, Complex.ofReal_re]
  have hfun :
      (fun k : ℕ => Complex.reCLM (2 * ∫ t in (m : ℝ)..M, cosW (k + 1) t * g t)) =
        fun k : ℕ =>
          bandCos w m M (x + ((k : ℝ) + 1)) +
            bandCos w m M (x - ((k : ℝ) + 1)) := funext hterm
  rw [hfun, hval] at hRe
  exact hRe

end ThreeTen
end DirichletDivisor
