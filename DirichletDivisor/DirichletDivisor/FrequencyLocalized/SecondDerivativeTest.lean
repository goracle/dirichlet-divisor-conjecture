module

public import DirichletDivisor.FrequencyLocalized.FirstDerivativeTest

@[expose] public section

set_option linter.style.whitespace false

/-!
# Second-derivative (van der Corput) test, weighted

If `φ'' ≥ μ > 0` on `[a,b]`, then `‖∫_a^b g e(φ)‖ ≤ 4 g(b)/√μ` for a nonnegative nondecreasing `C¹`
weight `g`.  This is the stationary-phase size bound for the `y`-integrals of Hiary's Lemma 5.5
when a saddle point lies in the range.  Proof: pick the point `p` where `φ'` changes sign (or an
endpoint), cut out a window of radius `δ = 1/√μ` around `p`, bound the window trivially, and bound
the two outer pieces by the first-derivative test (`φ'` has size `≥ μδ` there).
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem phi'_growth (φ' φ'' : ℝ → ℝ) (a b μ : ℝ)
    (hφ' : ∀ x, HasDerivAt φ' (φ'' x) x)
    (hμ : ∀ x ∈ Set.Icc a b, μ ≤ φ'' x) :
    ∀ x ∈ Set.Icc a b, ∀ y ∈ Set.Icc a b, x ≤ y →
      μ * (y - x) ≤ φ' y - φ' x := by
  have hc : ContinuousOn φ' (Set.Icc a b) :=
    (continuous_iff_continuousAt.2 fun x => (hφ' x).continuousAt).continuousOn
  have hd : DifferentiableOn ℝ φ' (interior (Set.Icc a b)) :=
    fun x _ => (hφ' x).differentiableAt.differentiableWithinAt
  exact (convex_Icc a b).mul_sub_le_image_sub_of_le_deriv hc hd
    (fun x hx => by
      rw [(hφ' x).deriv]
      exact hμ x (interior_subset hx))

theorem weight_mono (g g' : ℝ → ℝ) (a b : ℝ)
    (hg : ∀ x, HasDerivAt g (g' x) x)
    (hgm : ∀ x ∈ Set.Icc a b, 0 ≤ g' x) :
    ∀ x ∈ Set.Icc a b, ∀ y ∈ Set.Icc a b, x ≤ y → g x ≤ g y := by
  have hc : ContinuousOn g (Set.Icc a b) :=
    (continuous_iff_continuousAt.2 fun x => (hg x).continuousAt).continuousOn
  have hd : DifferentiableOn ℝ g (interior (Set.Icc a b)) :=
    fun x _ => (hg x).differentiableAt.differentiableWithinAt
  have hmono : MonotoneOn g (Set.Icc a b) :=
    monotoneOn_of_deriv_nonneg (convex_Icc a b) hc hd (fun x hx => by
      rw [(hg x).deriv]
      exact hgm x (interior_subset hx))
  exact fun x hx y hy hxy => hmono hx hy hxy

/-- Core: with a sign-change point `p` and linear growth of `φ'` on both sides. -/
theorem vdc_second_core (φ φ' φ'' g g' : ℝ → ℝ) (a b p μ δ : ℝ)
    (hab : a ≤ b) (hp : p ∈ Set.Icc a b) (hμ : 0 < μ) (hδ : 0 < δ)
    (hφ : ∀ x, HasDerivAt φ (φ' x) x) (hφ' : ∀ x, HasDerivAt φ' (φ'' x) x)
    (hφ'' : Continuous φ'')
    (hlow : ∀ x ∈ Set.Icc a b, μ ≤ φ'' x)
    (hright : ∀ y ∈ Set.Icc p b, p < y → μ * (y - p) ≤ φ' y)
    (hleft : ∀ y ∈ Set.Icc a p, y < p → φ' y ≤ -(μ * (p - y)))
    (hg : ∀ x, HasDerivAt g (g' x) x) (hg' : Continuous g')
    (hg0 : ∀ x ∈ Set.Icc a b, 0 ≤ g x)
    (hgm : ∀ x ∈ Set.Icc a b, 0 ≤ g' x) :
    ‖∫ x in a..b, (g x : ℂ) * vdcE φ x‖ ≤
      2 * δ * g b + 4 * g b * (3 / (2 * Real.pi * (μ * δ))) := by
  have hpi : (0 : ℝ) < Real.pi := Real.pi_pos
  have hμδ : 0 < μ * δ := mul_pos hμ hδ
  set C : ℝ := 3 / (2 * Real.pi * (μ * δ)) with hCdef
  have hC : 0 ≤ C := by positivity
  have hEc := vdcE_continuous φ φ' hφ
  have hgc : Continuous g :=
    continuous_iff_continuousAt.2 fun x => (hg x).continuousAt
  have hcont : Continuous (fun x => (g x : ℂ) * vdcE φ x) :=
    (Complex.continuous_ofReal.comp hgc).mul hEc
  have hgmono := weight_mono g g' a b hg hgm
  have hgb0 : 0 ≤ g b := hg0 b ⟨hab, le_rfl⟩
  set r1 := max a (p - δ) with hr1
  set r2 := min b (p + δ) with hr2
  have har1 : a ≤ r1 := le_max_left _ _
  have hr1p : r1 ≤ p := max_le hp.1 (by linarith)
  have hpr2 : p ≤ r2 := le_min hp.2 (by linarith)
  have hr2b : r2 ≤ b := min_le_left _ _
  have hr1b : r1 ≤ b := hr1p.trans hp.2
  have hr1ge : p - δ ≤ r1 := le_max_right _ _
  have hr2le : r2 ≤ p + δ := min_le_right _ _
  have hI : ∀ u v : ℝ, IntervalIntegrable (fun x => (g x : ℂ) * vdcE φ x)
      MeasureTheory.volume u v := fun u v => hcont.intervalIntegrable u v
  have hsplit : ∫ x in a..b, (g x : ℂ) * vdcE φ x =
      (∫ x in a..r1, (g x : ℂ) * vdcE φ x) +
      (∫ x in r1..r2, (g x : ℂ) * vdcE φ x) +
      (∫ x in r2..b, (g x : ℂ) * vdcE φ x) := by
    rw [intervalIntegral.integral_add_adjacent_intervals (hI a r1) (hI r1 r2),
      intervalIntegral.integral_add_adjacent_intervals (hI a r2) (hI r2 b)]
  -- left piece
  have hL : ‖∫ x in a..r1, (g x : ℂ) * vdcE φ x‖ ≤ 2 * g b * C := by
    rcases le_or_gt (p - δ) a with h | h
    · have : r1 = a := max_eq_left h
      rw [this, intervalIntegral.integral_same, norm_zero]
      positivity
    · have hr : r1 = p - δ := max_eq_right h.le
      have hsub : ∀ x ∈ Set.Icc a r1, x ∈ Set.Icc a b :=
        fun x hx => ⟨hx.1, hx.2.trans hr1b⟩
      have := vdc_weighted_neg φ φ' φ'' g g' a r1 (μ * δ) har1 hμδ hφ hφ' hφ''
        (fun y hy => by
          have hy1 : y < p := by linarith [hy.2]
          have h1 := hleft y ⟨hy.1, hy1.le⟩ hy1
          have h2 : δ ≤ p - y := by linarith [hy.2]
          nlinarith [mul_le_mul_of_nonneg_left h2 hμ.le])
        (Or.inl (fun x hx => by linarith [hlow x (hsub x hx), hμ]))
        hg hg' (fun x hx => hg0 x (hsub x hx)) (fun x hx => hgm x (hsub x hx))
      refine this.trans ?_
      have hgr : g r1 ≤ g b := hgmono r1 ⟨har1, hr1b⟩ b ⟨hab, le_rfl⟩ hr1b
      exact mul_le_mul_of_nonneg_right (by linarith) hC
  -- right piece
  have hR : ‖∫ x in r2..b, (g x : ℂ) * vdcE φ x‖ ≤ 2 * g b * C := by
    rcases le_or_gt b (p + δ) with h | h
    · have : r2 = b := min_eq_left h
      rw [this, intervalIntegral.integral_same, norm_zero]
      positivity
    · have hr : r2 = p + δ := min_eq_right h.le
      have hsub : ∀ x ∈ Set.Icc r2 b, x ∈ Set.Icc a b :=
        fun x hx => ⟨le_trans (har1.trans (hr1p.trans hpr2)) hx.1, hx.2⟩
      have := vdc_weighted φ φ' φ'' g g' r2 b (μ * δ) hr2b hμδ hφ hφ' hφ''
        (fun y hy => by
          have hy1 : p < y := by linarith [hy.1]
          have h1 := hright y ⟨hpr2.trans hy.1, hy.2⟩ hy1
          have h2 : δ ≤ y - p := by linarith [hy.1]
          nlinarith [mul_le_mul_of_nonneg_left h2 hμ.le])
        (Or.inl (fun x hx => by linarith [hlow x (hsub x hx), hμ]))
        hg hg' (fun x hx => hg0 x (hsub x hx)) (fun x hx => hgm x (hsub x hx))
      exact this
  -- middle piece
  have hM : ‖∫ x in r1..r2, (g x : ℂ) * vdcE φ x‖ ≤ 2 * δ * g b := by
    have h1 := intervalIntegral.norm_integral_le_of_norm_le_const
      (a := r1) (b := r2) (f := fun x => (g x : ℂ) * vdcE φ x) (C := g b)
      (fun x hx => by
        rw [Set.uIoc_of_le (hr1p.trans hpr2)] at hx
        have hx' : x ∈ Set.Icc a b :=
          ⟨har1.trans hx.1.le, hx.2.trans hr2b⟩
        rw [norm_mul, Complex.norm_real, vdcE_norm, mul_one,
          Real.norm_of_nonneg (hg0 x hx')]
        exact hgmono x hx' b ⟨hab, le_rfl⟩ (hx'.2.trans le_rfl))
    refine h1.trans ?_
    rw [abs_of_nonneg (by linarith)]
    nlinarith
  rw [hsplit]
  calc
    ‖(∫ x in a..r1, (g x : ℂ) * vdcE φ x) +
        (∫ x in r1..r2, (g x : ℂ) * vdcE φ x) +
        (∫ x in r2..b, (g x : ℂ) * vdcE φ x)‖
        ≤ ‖∫ x in a..r1, (g x : ℂ) * vdcE φ x‖ +
          ‖∫ x in r1..r2, (g x : ℂ) * vdcE φ x‖ +
          ‖∫ x in r2..b, (g x : ℂ) * vdcE φ x‖ := by
      refine (norm_add_le _ _).trans ?_
      have := norm_add_le (∫ x in a..r1, (g x : ℂ) * vdcE φ x)
        (∫ x in r1..r2, (g x : ℂ) * vdcE φ x)
      linarith
    _ ≤ 2 * g b * C + 2 * δ * g b + 2 * g b * C := by linarith
    _ = 2 * δ * g b + 4 * g b * C := by ring

/-- **Weighted second-derivative test.**  If `φ'' ≥ μ > 0` on `[a,b]` and `g ≥ 0` is `C¹`
nondecreasing, then `‖∫_a^b g e(φ)‖ ≤ 4 g(b) / √μ`. -/
theorem vdc_second_weighted (φ φ' φ'' g g' : ℝ → ℝ) (a b μ : ℝ)
    (hab : a ≤ b) (hμ : 0 < μ)
    (hφ : ∀ x, HasDerivAt φ (φ' x) x) (hφ' : ∀ x, HasDerivAt φ' (φ'' x) x)
    (hφ'' : Continuous φ'')
    (hlow : ∀ x ∈ Set.Icc a b, μ ≤ φ'' x)
    (hg : ∀ x, HasDerivAt g (g' x) x) (hg' : Continuous g')
    (hg0 : ∀ x ∈ Set.Icc a b, 0 ≤ g x)
    (hgm : ∀ x ∈ Set.Icc a b, 0 ≤ g' x) :
    ‖∫ x in a..b, (g x : ℂ) * vdcE φ x‖ ≤ 4 * g b / Real.sqrt μ := by
  have hgrow := phi'_growth φ' φ'' a b μ hφ' hlow
  have hφ'c : Continuous φ' :=
    continuous_iff_continuousAt.2 fun x => (hφ' x).continuousAt
  have hsq : 0 < Real.sqrt μ := Real.sqrt_pos.mpr hμ
  have hss : Real.sqrt μ * Real.sqrt μ = μ := Real.mul_self_sqrt hμ.le
  have hgb0 : 0 ≤ g b := hg0 b ⟨hab, le_rfl⟩
  -- a sign-change point
  obtain ⟨p, hp, hright, hleft⟩ : ∃ p ∈ Set.Icc a b,
      (∀ y ∈ Set.Icc p b, p < y → μ * (y - p) ≤ φ' y) ∧
      (∀ y ∈ Set.Icc a p, y < p → φ' y ≤ -(μ * (p - y))) := by
    by_cases h1 : 0 ≤ φ' a
    · refine ⟨a, ⟨le_rfl, hab⟩, ?_, ?_⟩
      · intro y hy _
        have := hgrow a ⟨le_rfl, hab⟩ y ⟨hy.1, hy.2⟩ hy.1
        linarith
      · intro y hy hlt
        exact absurd hy.1 (not_le.mpr hlt)
    · by_cases h2 : φ' b ≤ 0
      · refine ⟨b, ⟨hab, le_rfl⟩, ?_, ?_⟩
        · intro y hy hlt
          linarith [hy.2]
        · intro y hy _
          have := hgrow y ⟨hy.1, hy.2⟩ b ⟨hab, le_rfl⟩ hy.2
          linarith
      · push Not at h1 h2
        have hmem : (0 : ℝ) ∈ Set.Icc (φ' a) (φ' b) := ⟨h1.le, h2.le⟩
        obtain ⟨p, hp, hp0⟩ := intermediate_value_Icc hab hφ'c.continuousOn hmem
        refine ⟨p, hp, ?_, ?_⟩
        · intro y hy _
          have := hgrow p hp y ⟨hp.1.trans hy.1, hy.2⟩ hy.1
          linarith
        · intro y hy _
          have := hgrow y ⟨hy.1, hy.2.trans hp.2⟩ p hp hy.2
          linarith
  have hcore := vdc_second_core φ φ' φ'' g g' a b p μ (1 / Real.sqrt μ) hab hp hμ
    (by positivity) hφ hφ' hφ'' hlow hright hleft hg hg' hg0 hgm
  refine hcore.trans ?_
  have hmd : μ * (1 / Real.sqrt μ) = Real.sqrt μ := by
    field_simp
    linarith
  rw [hmd]
  have h3 : 3 / (2 * Real.pi * Real.sqrt μ) ≤ 1 / (2 * Real.sqrt μ) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_le_mul_of_nonneg_right Real.pi_gt_three.le hsq.le]
  have h4 : 4 * g b * (3 / (2 * Real.pi * Real.sqrt μ)) ≤
      4 * g b * (1 / (2 * Real.sqrt μ)) :=
    mul_le_mul_of_nonneg_left h3 (by positivity)
  have h5 : 2 * (1 / Real.sqrt μ) * g b + 4 * g b * (1 / (2 * Real.sqrt μ)) =
      4 * g b / Real.sqrt μ := by
    field_simp
    ring
  linarith

/-- **Cubic-phase weighted bound with curvature.**  For `φ(y) = c y³ + d y² + e y` with
`φ'' = 6 c y + 2 d ≥ μ > 0` on `[a,b] ⊂ [0,∞)` and weight `(y/K₁)^j`,
the oscillatory integral is at most `4 (b/K₁)^j / √μ` (whether or not `φ'` vanishes). -/
theorem cubic_vdc_second (c d e : ℝ) (a b μ K1 : ℝ) (j : ℕ)
    (hab : a ≤ b) (ha : 0 ≤ a) (hμ : 0 < μ) (hK1 : 0 < K1)
    (hlow : ∀ x ∈ Set.Icc a b, μ ≤ 6 * c * x + 2 * d) :
    ‖∫ x in a..b, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x‖ ≤
      4 * (b / K1) ^ j / Real.sqrt μ := by
  have hφ : ∀ x : ℝ, HasDerivAt (fun y : ℝ => c * y ^ 3 + d * y ^ 2 + e * y)
      (3 * c * x ^ 2 + 2 * d * x + e) x := by
    intro x
    have h := (((hasDerivAt_pow 3 x).const_mul c).add
      ((hasDerivAt_pow 2 x).const_mul d)).add ((hasDerivAt_id x).const_mul e)
    refine h.congr_deriv ?_
    first
      | (norm_num <;> ring)
      | ring
  have hφ' : ∀ x : ℝ, HasDerivAt (fun y : ℝ => 3 * c * y ^ 2 + 2 * d * y + e)
      (6 * c * x + 2 * d) x := by
    intro x
    have h := ((((hasDerivAt_pow 2 x).const_mul (3 * c)).add
      ((hasDerivAt_id x).const_mul (2 * d))).add_const e)
    refine h.congr_deriv ?_
    first
      | (norm_num <;> ring)
      | ring
  have hφ'' : Continuous (fun x : ℝ => 6 * c * x + 2 * d) := by fun_prop
  have hg : ∀ x : ℝ, HasDerivAt (fun y : ℝ => (y / K1) ^ j)
      ((j : ℝ) * (x / K1) ^ (j - 1) * (1 / K1)) x := by
    intro x
    have h := (hasDerivAt_pow j (x / K1)).comp x
      ((hasDerivAt_id x).div_const K1)
    exact h.congr_deriv (by first | rfl | simp)
  have hg' : Continuous (fun x : ℝ => (j : ℝ) * (x / K1) ^ (j - 1) * (1 / K1)) := by
    fun_prop
  exact vdc_second_weighted (fun y => c * y ^ 3 + d * y ^ 2 + e * y)
    (fun y => 3 * c * y ^ 2 + 2 * d * y + e) (fun x => 6 * c * x + 2 * d)
    (fun y => (y / K1) ^ j) (fun x => (j : ℝ) * (x / K1) ^ (j - 1) * (1 / K1))
    a b μ hab hμ hφ hφ' hφ'' hlow hg hg'
    (fun x hx => by
      have : 0 ≤ x := ha.trans hx.1
      positivity)
    (fun x hx => by
      have : 0 ≤ x := ha.trans hx.1
      positivity)

/-- Negating the phase conjugates the integral, so its norm is unchanged. -/
theorem vdc_norm_neg_phase (φ g : ℝ → ℝ) (a b : ℝ) (hab : a ≤ b) :
    ‖∫ x in a..b, (g x : ℂ) * vdcE φ x‖ =
      ‖∫ x in a..b, (g x : ℂ) * vdcE (fun y => -φ y) x‖ := by
  have hconj : ∫ x in a..b, (g x : ℂ) * vdcE φ x =
      (starRingEnd ℂ) (∫ x in a..b, (g x : ℂ) * vdcE (fun y => -φ y) x) := by
    have hc : ∫ x in Set.Ioc a b,
        (starRingEnd ℂ) ((g x : ℂ) * vdcE (fun y => -φ y) x) =
        (starRingEnd ℂ) (∫ x in Set.Ioc a b,
          (g x : ℂ) * vdcE (fun y => -φ y) x) := by
      first
        | exact integral_conj
        | exact MeasureTheory.integral_conj
    rw [intervalIntegral.integral_of_le hab, intervalIntegral.integral_of_le hab,
      ← hc]
    refine MeasureTheory.setIntegral_congr_fun measurableSet_Ioc (fun x _ => ?_)
    show (g x : ℂ) * vdcE φ x =
      (starRingEnd ℂ) ((g x : ℂ) * vdcE (fun y => -φ y) x)
    rw [vdcE_neg_conj φ x, map_mul, Complex.conj_ofReal]
  rw [hconj, RCLike.norm_conj]

/-- **Mirror weighted second-derivative test** (`φ'' ≤ -μ < 0`). -/
theorem vdc_second_weighted_neg (φ φ' φ'' g g' : ℝ → ℝ) (a b μ : ℝ)
    (hab : a ≤ b) (hμ : 0 < μ)
    (hφ : ∀ x, HasDerivAt φ (φ' x) x) (hφ' : ∀ x, HasDerivAt φ' (φ'' x) x)
    (hφ'' : Continuous φ'')
    (hup : ∀ x ∈ Set.Icc a b, φ'' x ≤ -μ)
    (hg : ∀ x, HasDerivAt g (g' x) x) (hg' : Continuous g')
    (hg0 : ∀ x ∈ Set.Icc a b, 0 ≤ g x)
    (hgm : ∀ x ∈ Set.Icc a b, 0 ≤ g' x) :
    ‖∫ x in a..b, (g x : ℂ) * vdcE φ x‖ ≤ 4 * g b / Real.sqrt μ := by
  rw [vdc_norm_neg_phase φ g a b hab]
  exact vdc_second_weighted (fun y => -φ y) (fun y => -φ' y) (fun y => -φ'' y)
    g g' a b μ hab hμ (fun x => (hφ x).neg) (fun x => (hφ' x).neg) hφ''.neg
    (fun x hx => by have := hup x hx; linarith) hg hg' hg0 hgm

/-- Cubic phase with `φ'' = 6 c y + 2 d ≤ -μ < 0` on `[a,b] ⊂ [0,∞)`. -/
theorem cubic_vdc_second_neg (c d e : ℝ) (a b μ K1 : ℝ) (j : ℕ)
    (hab : a ≤ b) (ha : 0 ≤ a) (hμ : 0 < μ) (hK1 : 0 < K1)
    (hup : ∀ x ∈ Set.Icc a b, 6 * c * x + 2 * d ≤ -μ) :
    ‖∫ x in a..b, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x‖ ≤
      4 * (b / K1) ^ j / Real.sqrt μ := by
  have h := cubic_vdc_second (-c) (-d) (-e) a b μ K1 j hab ha hμ hK1
    (fun x hx => by have := hup x hx; linarith)
  have hφeq : (fun y : ℝ => -(c * y ^ 3 + d * y ^ 2 + e * y)) =
      fun y : ℝ => -c * y ^ 3 + -d * y ^ 2 + -e * y := by
    funext y; ring
  have e1 := vdc_norm_neg_phase (fun y : ℝ => c * y ^ 3 + d * y ^ 2 + e * y)
    (fun x : ℝ => (x / K1) ^ j) a b hab
  rw [hφeq] at e1
  exact e1.trans_le h

end ThreeTen
end DirichletDivisor
