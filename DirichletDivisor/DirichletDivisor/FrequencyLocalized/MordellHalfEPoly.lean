module

public import DirichletDivisor.FrequencyLocalized.QuadExpTaylor
public import DirichletDivisor.FrequencyLocalized.MordellPeelSplit

@[expose] public section

set_option linter.style.whitespace false

/-!
# The singular edge piece `E` is uniformly polynomial in `x` (WP2 edge band)

For `u = u0 + βx` real with `2u0 + 1 ≥ 0`, `0 ≤ x ≤ w`:
`E(σ,u) = ∫_{y>0} g(y) e^{-2πθβxy} dy`, `g(y) = exp(-πσy² - πθ(2u0+1)y)`, `‖g‖ ≤ e^{-πσy²}`.  Cut at `Y`
(Gaussian tail), Taylor-expand `e^{z}`, `z = -2πθβxy`, `|z| ≤ R = 2πβwY` to degree `n`: a degree-`<n`
polynomial in `x` with *constant* coefficients approximates `E(σ, u0+βx)` uniformly, to
`gaussTail σ Y + Y · expTail_n(R)`.  Both pieces tend to `0` (`Y → ∞`, then `n → ∞`).
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem im_mordellTheta : mordellTheta.im = Real.sqrt 2 / 2 := by
  rw [mordellTheta_eq]; simp

/-- The `x`-free part of the `E` integrand. -/
noncomputable def edgeG (σ u0 : ℝ) (y : ℝ) : ℂ :=
  Complex.exp (-((Real.pi * σ * y ^ 2 : ℝ) : ℂ) -
    ((Real.pi * (2 * u0 + 1) * y : ℝ) : ℂ) * mordellTheta)

/-- Constant Taylor coefficient. -/
noncomputable def edgeCoef (σ u0 β Y : ℝ) (k : ℕ) : ℂ :=
  ∫ y in (0 : ℝ)..Y, edgeG σ u0 y *
    ((-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (y : ℂ))) ^ k / (k.factorial : ℂ))

/-- The Gaussian tail. -/
noncomputable def gaussTail (σ Y : ℝ) : ℝ := ∫ y in Set.Ioi Y, Real.exp (-(Real.pi * σ) * y ^ 2)

theorem norm_edgeG_le (σ u0 y : ℝ) (hy : 0 ≤ y) (hu : 0 ≤ 2 * u0 + 1) :
    ‖edgeG σ u0 y‖ ≤ Real.exp (-(Real.pi * σ) * y ^ 2) := by
  unfold edgeG
  rw [Complex.norm_exp]
  apply Real.exp_le_exp.mpr
  have h : (-((Real.pi * σ * y ^ 2 : ℝ) : ℂ) -
      ((Real.pi * (2 * u0 + 1) * y : ℝ) : ℂ) * mordellTheta).re =
      -(Real.pi * σ * y ^ 2) - Real.pi * (2 * u0 + 1) * y * (Real.sqrt 2 / 2) := by
    rw [Complex.sub_re, Complex.neg_re, Complex.ofReal_re, Complex.re_ofReal_mul, re_mordellTheta]
  rw [h]
  have : 0 ≤ Real.pi * (2 * u0 + 1) * y * (Real.sqrt 2 / 2) := by positivity
  nlinarith

theorem integrable_gauss_Ioi (σ : ℝ) (hσ : 0 < σ) :
    Integrable (fun y : ℝ => Real.exp (-(Real.pi * σ) * y ^ 2)) := by
  simpa using integrable_exp_neg_mul_sq (mul_pos Real.pi_pos hσ)

theorem gaussTail_nonneg (σ Y : ℝ) : 0 ≤ gaussTail σ Y :=
  setIntegral_nonneg measurableSet_Ioi (fun y _ => (Real.exp_pos _).le)

/-- The exponential factor carrying the `x`-dependence. -/
noncomputable def edgeZ (β x y : ℝ) : ℂ := (-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (y : ℂ))) * (x : ℂ)

theorem norm_edgeZ (β x y : ℝ) (hx : 0 ≤ x) (hy : 0 ≤ y) :
    ‖edgeZ β x y‖ = 2 * Real.pi * |β| * y * x := by
  unfold edgeZ
  rw [norm_mul, norm_neg, norm_mul, norm_mul, norm_mul, norm_mul, norm_mordellTheta_one]
  simp [abs_of_nonneg hx, abs_of_nonneg hy]

theorem num_mul_eq_edge (σ u0 β x y : ℝ) :
    mordellNumC σ (((u0 + β * x : ℝ)) : ℂ) y *
        Complex.exp (-((Real.pi : ℂ) * mordellTheta * (y : ℂ))) =
      edgeG σ u0 y * Complex.exp (edgeZ β x y) := by
  unfold mordellNumC edgeG edgeZ
  rw [← Complex.exp_add, ← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem norm_halfE_integrand_le (σ u y : ℝ) (hy : 0 ≤ y) (hu : 0 ≤ 2 * u + 1) :
    ‖mordellNumC σ (((u : ℝ)) : ℂ) y * Complex.exp (-((Real.pi : ℂ) * mordellTheta * (y : ℂ)))‖ ≤
      Real.exp (-(Real.pi * σ) * y ^ 2) := by
  rw [norm_mul, norm_mordellNumC_eq, Complex.norm_exp, ← Real.exp_add]
  apply Real.exp_le_exp.mpr
  have h1 : ((((u : ℝ)) : ℂ) * mordellTheta).re = u * (Real.sqrt 2 / 2) := by
    rw [Complex.re_ofReal_mul, re_mordellTheta]
  have h2 : (-((Real.pi : ℂ) * mordellTheta * (y : ℂ))).re = -(Real.pi * (Real.sqrt 2 / 2) * y) := by
    have : -((Real.pi : ℂ) * mordellTheta * (y : ℂ)) = -(((Real.pi * y : ℝ) : ℂ) * mordellTheta) := by
      push_cast; ring
    rw [this, Complex.neg_re, Complex.re_ofReal_mul, re_mordellTheta]; ring
  rw [h1, h2]
  have : 0 ≤ Real.pi * y * (Real.sqrt 2 / 2) * (2 * u + 1) := by positivity
  nlinarith

theorem mordellHalfE_poly_approx (σ u0 β w Y : ℝ) (n : ℕ) (hσ : 0 < σ)
    (hw : 0 ≤ w) (hY : 0 ≤ Y) (hu0 : 0 ≤ 2 * u0 + 1) (x : ℝ) (hx0 : 0 ≤ x) (hxw : x ≤ w)
    (hux : 0 ≤ 2 * (u0 + β * x) + 1) :
    ‖mordellHalfE σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range n, edgeCoef σ u0 β Y k * (x : ℂ) ^ k‖ ≤
      gaussTail σ Y + Y * (Real.exp (2 * Real.pi * |β| * w * Y) -
        ∑ m ∈ range n, (2 * Real.pi * |β| * w * Y) ^ m / m.factorial) := by
  set H : ℝ → ℂ := fun y => edgeG σ u0 y * Complex.exp (edgeZ β x y) with hH
  have hcontG : Continuous (edgeG σ u0) := by
    unfold edgeG; fun_prop
  have hcontZ : Continuous (edgeZ β x) := by
    unfold edgeZ; fun_prop
  have hcontH : Continuous H := hcontG.mul (Complex.continuous_exp.comp hcontZ)
  have hHb : ∀ y : ℝ, 0 ≤ y → ‖H y‖ ≤ Real.exp (-(Real.pi * σ) * y ^ 2) := by
    intro y hy
    rw [hH]; simp only
    rw [← num_mul_eq_edge σ u0 β x y]
    exact norm_halfE_integrand_le σ (u0 + β * x) y hy hux
  have hE : mordellHalfE σ (((u0 + β * x : ℝ)) : ℂ) = ∫ y in Set.Ioi (0 : ℝ), H y := by
    unfold mordellHalfE
    rw [← MeasureTheory.integral_indicator measurableSet_Ioi]
    refine integral_congr_ae (ae_of_all _ fun y => ?_)
    by_cases hy : 0 < y
    · show (if 0 < y then _ else _) = _
      rw [if_pos hy, Set.indicator_of_mem (Set.mem_Ioi.2 hy)]
      exact num_mul_eq_edge σ u0 β x y
    · show (if 0 < y then _ else _) = _
      rw [if_neg hy, Set.indicator_of_notMem (by simpa using hy : y ∉ Set.Ioi (0:ℝ))]
  have hIntG := integrable_gauss_Ioi σ hσ
  have hIntH : IntegrableOn H (Set.Ioi 0) := by
    refine Integrable.mono' hIntG.integrableOn hcontH.aestronglyMeasurable ?_
    rw [ae_restrict_iff' measurableSet_Ioi]
    exact ae_of_all _ fun y hy => hHb y (le_of_lt hy)
  have hsplit : Set.Ioi (0 : ℝ) = Set.Ioc 0 Y ∪ Set.Ioi Y := by
    rcases hY.eq_or_lt with h | h
    · subst h; simp
    · ext t; simp only [Set.mem_Ioi, Set.mem_union, Set.mem_Ioc]
      constructor
      · intro ht; by_cases h2 : t ≤ Y
        · left; exact ⟨ht, h2⟩
        · right; linarith
      · rintro (⟨h1, _⟩ | h1)
        · exact h1
        · linarith
  have hdisj : Disjoint (Set.Ioc (0 : ℝ) Y) (Set.Ioi Y) := by
    rw [Set.disjoint_left]; intro t h1 h2; exact absurd h1.2 (not_le.2 (Set.mem_Ioi.1 h2))
  rw [hE, hsplit, setIntegral_union hdisj measurableSet_Ioi
    (hIntH.mono_set (by intro t ht; exact Set.mem_Ioi.2 ht.1))
    (hIntH.mono_set (by intro t ht; exact Set.mem_Ioi.2 (lt_of_le_of_lt hY ht)))]
  have hcontS : Continuous fun y : ℝ => edgeG σ u0 y *
      ∑ k ∈ range n, (edgeZ β x y) ^ k / (k.factorial : ℂ) :=
    hcontG.mul (continuous_finsetSum _ (fun k _ => (hcontZ.pow k).div_const _))
  have hterm : ∀ k : ℕ, Continuous fun y : ℝ => edgeG σ u0 y * ((edgeZ β x y) ^ k / (k.factorial : ℂ)) :=
    fun k => hcontG.mul ((hcontZ.pow k).div_const _)
  have hkey : ∀ k : ℕ, (∫ y in (0 : ℝ)..Y, edgeG σ u0 y * ((edgeZ β x y) ^ k / (k.factorial : ℂ))) =
      edgeCoef σ u0 β Y k * (x : ℂ) ^ k := by
    intro k
    unfold edgeCoef
    rw [← intervalIntegral.integral_mul_const]
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    unfold edgeZ
    show _ = _
    rw [mul_pow]; ring
  have hmain : ∑ k ∈ range n, edgeCoef σ u0 β Y k * (x : ℂ) ^ k =
      ∫ y in (0 : ℝ)..Y, edgeG σ u0 y * ∑ k ∈ range n, (edgeZ β x y) ^ k / (k.factorial : ℂ) := by
    calc _ = ∑ k ∈ range n, ∫ y in (0 : ℝ)..Y, edgeG σ u0 y *
          ((edgeZ β x y) ^ k / (k.factorial : ℂ)) := Finset.sum_congr rfl (fun k _ => (hkey k).symm)
      _ = ∫ y in (0 : ℝ)..Y, ∑ k ∈ range n, edgeG σ u0 y *
          ((edgeZ β x y) ^ k / (k.factorial : ℂ)) :=
          (intervalIntegral.integral_finsetSum (fun k _ => (hterm k).intervalIntegrable _ _)).symm
      _ = _ := by
          refine intervalIntegral.integral_congr (fun y _ => ?_)
          show _ = _
          rw [Finset.mul_sum]
  have hpart : ‖(∫ y in Set.Ioc (0 : ℝ) Y, H y) -
      ∑ k ∈ range n, edgeCoef σ u0 β Y k * (x : ℂ) ^ k‖ ≤
      Y * (Real.exp (2 * Real.pi * |β| * w * Y) -
        ∑ m ∈ range n, (2 * Real.pi * |β| * w * Y) ^ m / m.factorial) := by
    rw [hmain, ← intervalIntegral.integral_of_le hY, ← intervalIntegral.integral_sub
      (hcontH.intervalIntegrable _ _) (hcontS.intervalIntegrable _ _)]
    refine (intervalIntegral.norm_integral_le_of_norm_le_const (C := Real.exp (2 * Real.pi * |β| * w * Y) -
        ∑ m ∈ range n, (2 * Real.pi * |β| * w * Y) ^ m / m.factorial) (fun y hy => ?_)).trans
      (by rw [sub_zero, abs_of_nonneg hY, mul_comm])
    rw [Set.uIoc_of_le hY] at hy
    have hy0 : 0 ≤ y := hy.1.le
    have hrw : H y - edgeG σ u0 y * ∑ k ∈ range n, (edgeZ β x y) ^ k / (k.factorial : ℂ) =
        edgeG σ u0 y * (Complex.exp (edgeZ β x y) -
          ∑ k ∈ range n, (edgeZ β x y) ^ k / (k.factorial : ℂ)) := by
      rw [hH]; simp only; ring
    show ‖H y - _‖ ≤ _
    rw [hrw, norm_mul]
    have hG1 : ‖edgeG σ u0 y‖ ≤ 1 := by
      refine (norm_edgeG_le σ u0 y hy0 hu0).trans ?_
      apply Real.exp_le_one_iff.mpr
      have : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
      nlinarith
    have hT := Complex.norm_exp_sub_sum_le_exp_norm_sub_sum (edgeZ β x y) n
    have hz : ‖edgeZ β x y‖ = 2 * Real.pi * |β| * y * x := norm_edgeZ β x y hx0 hy0
    have hzle : ‖edgeZ β x y‖ ≤ 2 * Real.pi * |β| * w * Y := by
      rw [hz]
      have h1 : y * x ≤ Y * w := mul_le_mul hy.2 hxw hx0 hY
      have : 0 ≤ 2 * Real.pi * |β| := by positivity
      nlinarith
    have hT2 := expTail_mono n (norm_nonneg _) hzle
    calc ‖edgeG σ u0 y‖ * ‖Complex.exp (edgeZ β x y) -
          ∑ k ∈ range n, (edgeZ β x y) ^ k / (k.factorial : ℂ)‖
        ≤ 1 * (Real.exp (2 * Real.pi * |β| * w * Y) -
          ∑ m ∈ range n, (2 * Real.pi * |β| * w * Y) ^ m / m.factorial) :=
          mul_le_mul hG1 (hT.trans hT2) (norm_nonneg _) zero_le_one
      _ = _ := one_mul _
  have htail : ‖∫ y in Set.Ioi Y, H y‖ ≤ gaussTail σ Y := by
    unfold gaussTail
    refine norm_integral_le_of_norm_le (hIntG.integrableOn) ?_
    rw [ae_restrict_iff' measurableSet_Ioi]
    exact ae_of_all _ fun y hy => hHb y (hY.trans (le_of_lt hy))
  calc _ = ‖((∫ y in Set.Ioc (0 : ℝ) Y, H y) -
        ∑ k ∈ range n, edgeCoef σ u0 β Y k * (x : ℂ) ^ k) + ∫ y in Set.Ioi Y, H y‖ := by
        congr 1; ring
    _ ≤ _ := (norm_add_le _ _).trans (by linarith)

theorem gaussTail_anti (σ : ℝ) (hσ : 0 < σ) {Y Y' : ℝ} (h : Y ≤ Y') : gaussTail σ Y' ≤ gaussTail σ Y := by
  unfold gaussTail
  exact setIntegral_mono_set (integrable_gauss_Ioi σ hσ).integrableOn
    (Filter.Eventually.of_forall (fun y => (Real.exp_pos _).le))
    (Filter.Eventually.of_forall (Set.Ioi_subset_Ioi h))

theorem gaussTail_small (σ ε : ℝ) (hσ : 0 < σ) (hε : 0 < ε) :
    ∃ Y0 : ℝ, 0 ≤ Y0 ∧ ∀ Y : ℝ, Y0 ≤ Y → gaussTail σ Y ≤ ε := by
  have hint := integrable_gauss_Ioi σ hσ
  have L : Filter.Tendsto (fun n : ℕ => ∫ y in Set.Ioi (n : ℝ), Real.exp (-(Real.pi * σ) * y ^ 2))
      Filter.atTop (nhds (∫ y in ⋂ n : ℕ, Set.Ioi (n : ℝ), Real.exp (-(Real.pi * σ) * y ^ 2))) := by
    apply tendsto_setIntegral_of_antitone (fun n => measurableSet_Ioi)
    · intro m n hmn
      exact Set.Ioi_subset_Ioi (Nat.cast_le.mpr hmn)
    · exact ⟨0, hint.integrableOn⟩
  have B : (⋂ n : ℕ, Set.Ioi (n : ℝ)) = ∅ := by
    apply Set.eq_empty_of_forall_notMem (fun x => ?_)
    simpa only [Set.mem_iInter, Set.mem_Ioi, not_forall, not_lt] using
      (exists_nat_ge x)
  simp only [B, Measure.restrict_empty, integral_zero_measure] at L
  obtain ⟨n, hn⟩ := ((tendsto_order.1 L).2 ε hε).exists
  refine ⟨(n : ℝ), Nat.cast_nonneg n, fun Y hY => ?_⟩
  exact (gaussTail_anti σ hσ hY).trans hn.le

/-- **Uniform polynomial approximation of `E` in `x`, to any accuracy.** -/
theorem mordellHalfE_poly_exists (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w)
    (hu0 : 0 ≤ 2 * u0 + 1) (hux : ∀ x : ℝ, 0 ≤ x → x ≤ w → 0 ≤ 2 * (u0 + β * x) + 1)
    (hδ : 0 < δ) :
    ∃ (Y : ℝ) (n : ℕ), 0 ≤ Y ∧ ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellHalfE σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range n, edgeCoef σ u0 β Y k * (x : ℂ) ^ k‖ ≤ δ := by
  obtain ⟨Y, hY0, hY⟩ := gaussTail_small σ (δ / 2) hσ (by positivity)
  have hYY := hY Y le_rfl
  obtain ⟨n, hn⟩ := expTail_small (2 * Real.pi * |β| * w * Y) (δ / (2 * (Y + 1))) (by positivity)
  refine ⟨Y, n, hY0, fun x hx0 hxw => ?_⟩
  refine (mordellHalfE_poly_approx σ u0 β w Y n hσ hw hY0 hu0 x hx0 hxw (hux x hx0 hxw)).trans ?_
  have h2 : Y * (Real.exp (2 * Real.pi * |β| * w * Y) -
      ∑ m ∈ range n, (2 * Real.pi * |β| * w * Y) ^ m / m.factorial) ≤ δ / 2 := by
    calc _ ≤ Y * (δ / (2 * (Y + 1))) := mul_le_mul_of_nonneg_left hn hY0
      _ ≤ (Y + 1) * (δ / (2 * (Y + 1))) := mul_le_mul_of_nonneg_right (by linarith) (by positivity)
      _ = δ / 2 := by field_simp
  linarith

end ThreeTen
end DirichletDivisor
