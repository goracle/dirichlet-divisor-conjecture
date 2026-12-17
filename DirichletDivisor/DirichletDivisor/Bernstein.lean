module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor

open Polynomial

/-! ## Bernstein-ellipse Chebyshev approximation on `[0,1]`

Used twice in the note: Gauss–Legendre error (§4, eq. 8) and the block polynomial
approximation (§5, eq. 18).  Numerically sanity-checked (constants `2 M 2^{-d}` and
coefficient bound `2 M 2^{-k}` hold on test functions; ellipse has `Re t ≥ -1/8`,
`|Im t| ≤ 3/8` as in the note).

Structure: `laurent_cos` (proved, via `unit_circle_series`) is a statement purely about a function `g` on the
annulus `1/2 ≤ |z| ≤ 2` with `g(z) = g(1/z)`; `chebyshev_approx_E2` pulls `f` back along the
Joukowski map and folds the Laurent series into a cosine series. -/

/-- Joukowski parametrisation of the Bernstein ellipse family for `[0,1]`. -/
noncomputable def jouk01 (z : ℂ) : ℂ := 1 / 2 + (z + z⁻¹) / 4

/-- The filled Bernstein ellipse `E₂` (image of the closed annulus `1/2 ≤ |z| ≤ 2`). -/
def filledE2 : Set ℂ := {t | ∃ z : ℂ, 1 / 2 ≤ ‖z‖ ∧ ‖z‖ ≤ 2 ∧ t = jouk01 z}

theorem jouk01_inv (z : ℂ) : jouk01 z⁻¹ = jouk01 z := by
  simp only [jouk01, inv_inv]
  ring

theorem jouk01_mem {z : ℂ} (h1 : 1 / 2 ≤ ‖z‖) (h2 : ‖z‖ ≤ 2) : jouk01 z ∈ filledE2 :=
  ⟨z, h1, h2, rfl⟩

theorem jouk01_continuousOn : ContinuousOn jouk01 {z : ℂ | z ≠ 0} := by
  intro z hz
  have h : ContinuousAt (fun w : ℂ => 1 / 2 + (w + w⁻¹) / 4) z :=
    continuousAt_const.add ((continuousAt_id.add (continuousAt_id.inv₀ hz)).div_const 4)
  exact h.continuousWithinAt

theorem jouk01_differentiableAt {z : ℂ} (hz : z ≠ 0) : DifferentiableAt ℂ jouk01 z := by
  have h : DifferentiableAt ℂ (fun w : ℂ => 1 / 2 + (w + w⁻¹) / 4) z :=
    (differentiableAt_const _).add
      ((differentiableAt_id.add (differentiableAt_id.inv hz)).div_const 4)
  exact h

/-! ### Laurent coefficients on circles -/

/-- `k`-th Laurent coefficient of `g` computed on the circle of radius `R`. -/
noncomputable def laurentCoef (g : ℂ → ℂ) (R : ℝ) (k : ℤ) : ℂ :=
  (2 * (Real.pi : ℂ) * Complex.I)⁻¹ • ∮ z in C(0, R), z ^ (-(k + 1)) • g z

theorem laurentCoef_le (g : ℂ → ℂ) (M : ℝ)
    (hM : ∀ z : ℂ, 1 / 2 ≤ ‖z‖ → ‖z‖ ≤ 2 → ‖g z‖ ≤ M)
    (R : ℝ) (hR0 : 0 < R) (hR1 : 1 / 2 ≤ R) (hR2 : R ≤ 2) (k : ℤ) :
    ‖laurentCoef g R k‖ ≤ M * R ^ (-k) := by
  have hb := circleIntegral.norm_two_pi_i_inv_smul_integral_le_of_norm_le_const
    (c := (0 : ℂ)) (f := fun z : ℂ => z ^ (-(k + 1)) • g z) (R := R)
    (C := R ^ (-(k + 1)) * M) hR0.le (by
      intro z hz
      have hzn : ‖z‖ = R := mem_sphere_zero_iff_norm.mp hz
      rw [norm_smul, norm_zpow, hzn]
      exact mul_le_mul_of_nonneg_left (hM z (by rw [hzn]; exact hR1) (by rw [hzn]; exact hR2))
        (zpow_nonneg hR0.le _))
  have hpow : R * R ^ (-(k + 1)) = R ^ (-k) := by
    rw [← zpow_one_add₀ hR0.ne']
    congr 1
    ring
  calc ‖laurentCoef g R k‖ ≤ R * (R ^ (-(k + 1)) * M) := hb
    _ = M * R ^ (-k) := by rw [← mul_assoc, hpow]; ring

theorem laurentCoef_shift (g : ℂ → ℂ) (V : Set ℂ) (hV : IsOpen V)
    (hAV : {z : ℂ | 1 / 2 ≤ ‖z‖ ∧ ‖z‖ ≤ 2} ⊆ V) (hg : DifferentiableOn ℂ g V) (k : ℤ) :
    laurentCoef g 2 k = laurentCoef g (1 / 2) k := by
  unfold laurentCoef
  congr 1
  have hc : ContinuousOn (fun z : ℂ => z ^ (-(k + 1)) • g z)
      (Metric.closedBall (0 : ℂ) 2 \ Metric.ball 0 (1 / 2)) := by
    intro z hz
    have hz1 : ‖z‖ ≤ 2 := by simpa using hz.1
    have hz2 : 1 / 2 ≤ ‖z‖ := by
      have h := hz.2
      simpa using h
    have hz0 : z ≠ 0 := norm_pos_iff.mp (lt_of_lt_of_le (by norm_num) hz2)
    have hzV : V ∈ nhds z := hV.mem_nhds (hAV ⟨hz2, hz1⟩)
    have h : ContinuousAt (fun z : ℂ => z ^ (-(k + 1)) • g z) z :=
      (continuousAt_zpow₀ z _ (Or.inl hz0)).smul (hg.continuousOn.continuousAt hzV)
    exact h.continuousWithinAt
  have hd : ∀ z ∈ Metric.ball (0 : ℂ) 2 \ Metric.closedBall 0 (1 / 2),
      DifferentiableAt ℂ (fun z : ℂ => z ^ (-(k + 1)) • g z) z := by
    intro z hz
    have hz1 : ‖z‖ < 2 := by simpa using hz.1
    have hz2 : 1 / 2 < ‖z‖ := by
      have h := hz.2
      simpa using h
    have hz0 : z ≠ 0 := norm_pos_iff.mp (lt_trans (by norm_num) hz2)
    have hzV : V ∈ nhds z := hV.mem_nhds (hAV ⟨hz2.le, hz1.le⟩)
    exact (differentiableAt_zpow.2 (Or.inl hz0)).smul (hg.differentiableAt hzV)
  exact Complex.circleIntegral_eq_of_differentiable_on_annulus_off_countable
    (by norm_num) (by norm_num) Set.countable_empty hc (fun z hz => hd z hz.1)

theorem summable_geometric_int (M : ℝ) :
    Summable (fun k : ℤ => M * (1 / 2 : ℝ) ^ k.natAbs) := by
  have hpow : Summable (fun n : ℕ => (1 / 2 : ℝ) ^ n) :=
    summable_geometric_of_lt_one (by norm_num) (by norm_num)
  have hpowM : Summable (fun n : ℕ => M * (1 / 2 : ℝ) ^ n) := hpow.mul_left M
  rw [summable_int_iff_summable_nat_and_neg]
  constructor <;> simpa using hpowM

/-! ### Folding a two-sided exponential series into a cosine series -/

theorem term_id (p q x : ℂ) :
    (p * Complex.exp (x * Complex.I) + q * Complex.exp (-x * Complex.I)
      + (q * Complex.exp (x * Complex.I) + p * Complex.exp (-x * Complex.I))) / 2
      = (p + q) * Complex.cos x := by
  have h := Complex.two_cos x
  linear_combination (-(p + q) / 2) * h

theorem fold_term (a : ℤ → ℂ) (m : ℤ) (θ : ℝ) :
    ((a m * Complex.exp ((m : ℂ) * (θ : ℂ) * Complex.I)
        + a (-m) * Complex.exp (((-m : ℤ) : ℂ) * (θ : ℂ) * Complex.I))
      + (a (-m) * Complex.exp ((m : ℂ) * (θ : ℂ) * Complex.I)
        + a (-(-m)) * Complex.exp (((-m : ℤ) : ℂ) * (θ : ℂ) * Complex.I))) / 2
      = (a m + a (-m)) * Complex.cos ((m : ℂ) * (θ : ℂ)) := by
  rw [neg_neg]
  have e2 : Complex.exp (((-m : ℤ) : ℂ) * (θ : ℂ) * Complex.I)
      = Complex.exp (-((m : ℂ) * (θ : ℂ)) * Complex.I) := by
    congr 1
    push_cast
    ring
  rw [e2]
  exact term_id (a m) (a (-m)) ((m : ℂ) * (θ : ℂ))

/-- Cosine-series coefficients obtained from a two-sided sequence. -/
noncomputable def foldCoef (a : ℤ → ℂ) (n : ℕ) : ℂ :=
  if n = 0 then a 0 else a n + a (-n)

theorem fold_cos (a : ℤ → ℂ) (θ : ℝ) (G : ℂ)
    (h1 : HasSum (fun k : ℤ => a k * Complex.exp ((k : ℂ) * (θ : ℂ) * Complex.I)) G)
    (h2 : HasSum (fun k : ℤ => a (-k) * Complex.exp ((k : ℂ) * (θ : ℂ) * Complex.I)) G) :
    HasSum (fun n : ℕ => foldCoef a n * Complex.cos ((n : ℂ) * (θ : ℂ))) G := by
  have u1 := (hasSum_nat_add_iff' 1).2 h1.nat_add_neg
  have u2 := (hasSum_nat_add_iff' 1).2 h2.nat_add_neg
  have hsum := (u1.add u2).div_const 2
  rw [← hasSum_nat_add_iff' 1]
  convert hsum using 1
  · funext n
    have h := fold_term a ((n + 1 : ℕ) : ℤ) θ
    simp only [Int.cast_natCast] at h
    simp only [foldCoef, Nat.succ_ne_zero, if_false]
    simpa only [Int.cast_natCast] using h.symm
  · simp [foldCoef]

/-! ### The Fourier bridge -/

instance fact_zero_lt_two_pi : Fact (0 < 2 * Real.pi) := ⟨Real.two_pi_pos⟩

-- Mathlib moved `AddCircle.fourier`, `AddCircle.fourierCoeff`, ... into the `AddCircle` namespace (Nov 2026);
-- opening it makes the unqualified names below resolve on both sides of that move.
open AddCircle

/-- Contour shift between any two radii in `[1/2, 2]`. -/
theorem laurentCoef_shift_gen (g : ℂ → ℂ) (V : Set ℂ) (hV : IsOpen V)
    (hAV : {z : ℂ | 1 / 2 ≤ ‖z‖ ∧ ‖z‖ ≤ 2} ⊆ V) (hg : DifferentiableOn ℂ g V)
    (r R : ℝ) (hr : 1 / 2 ≤ r) (hrR : r ≤ R) (hR : R ≤ 2) (k : ℤ) :
    laurentCoef g R k = laurentCoef g r k := by
  unfold laurentCoef
  congr 1
  have hr0 : 0 < r := lt_of_lt_of_le (by norm_num) hr
  have hc : ContinuousOn (fun z : ℂ => z ^ (-(k + 1)) • g z)
      (Metric.closedBall (0 : ℂ) R \ Metric.ball 0 r) := by
    intro z hz
    have hz1 : ‖z‖ ≤ R := by simpa using hz.1
    have hz2 : r ≤ ‖z‖ := by
      have h := hz.2
      simpa using h
    have hz0 : z ≠ 0 := norm_pos_iff.mp (lt_of_lt_of_le hr0 hz2)
    have hzV : V ∈ nhds z := hV.mem_nhds (hAV ⟨le_trans hr hz2, le_trans hz1 hR⟩)
    have h : ContinuousAt (fun z : ℂ => z ^ (-(k + 1)) • g z) z :=
      (continuousAt_zpow₀ z _ (Or.inl hz0)).smul (hg.continuousOn.continuousAt hzV)
    exact h.continuousWithinAt
  have hd : ∀ z ∈ Metric.ball (0 : ℂ) R \ Metric.closedBall 0 r,
      DifferentiableAt ℂ (fun z : ℂ => z ^ (-(k + 1)) • g z) z := by
    intro z hz
    have hz1 : ‖z‖ < R := by simpa using hz.1
    have hz2 : r < ‖z‖ := by
      have h := hz.2
      simpa using h
    have hz0 : z ≠ 0 := norm_pos_iff.mp (lt_trans hr0 hz2)
    have hzV : V ∈ nhds z :=
      hV.mem_nhds (hAV ⟨le_trans hr hz2.le, le_trans hz1.le hR⟩)
    exact (differentiableAt_zpow.2 (Or.inl hz0)).smul (hg.differentiableAt hzV)
  exact Complex.circleIntegral_eq_of_differentiable_on_annulus_off_countable
    hr0 hrR Set.countable_empty hc (fun z hz => hd z hz.1)

/-- Boundary values of `g` on the unit circle. -/
noncomputable def circlePullback (g : ℂ → ℂ) (t : ℝ) : ℂ :=
  g (Complex.exp ((t : ℂ) * Complex.I))

theorem exp_mem_annulus (t : ℝ) :
    Complex.exp ((t : ℂ) * Complex.I) ∈ {z : ℂ | 1 / 2 ≤ ‖z‖ ∧ ‖z‖ ≤ 2} := by
  simp only [Set.mem_setOf_eq, Complex.norm_exp_ofReal_mul_I]
  norm_num

theorem continuous_circlePullback (g : ℂ → ℂ) (V : Set ℂ)
    (hAV : {z : ℂ | 1 / 2 ≤ ‖z‖ ∧ ‖z‖ ≤ 2} ⊆ V) (hg : DifferentiableOn ℂ g V) :
    Continuous (circlePullback g) := by
  have hcont : Continuous (fun t : ℝ => Complex.exp ((t : ℂ) * Complex.I)) :=
    Complex.continuous_exp.comp (Complex.continuous_ofReal.mul continuous_const)
  exact hg.continuousOn.comp_continuous hcont (fun t => hAV (exp_mem_annulus t))

theorem periodic_circlePullback (g : ℂ → ℂ) :
    Function.Periodic (circlePullback g) (2 * Real.pi) := by
  intro t
  have h : Complex.exp (((t + 2 * Real.pi : ℝ) : ℂ) * Complex.I)
      = Complex.exp ((t : ℂ) * Complex.I) := by
    rw [show ((t + 2 * Real.pi : ℝ) : ℂ) * Complex.I
        = (t : ℂ) * Complex.I + 2 * (Real.pi : ℂ) * Complex.I by push_cast; ring,
      Complex.exp_add, Complex.exp_two_pi_mul_I, mul_one]
  unfold circlePullback
  rw [h]

/-- Radius-one Laurent coefficient as a Fourier-type interval integral. -/
theorem laurentCoef_one_eq (g : ℂ → ℂ) (k : ℤ) :
    laurentCoef g 1 k
      = (2 * (Real.pi : ℂ))⁻¹ * ∫ θ in (0 : ℝ)..(2 * Real.pi),
          Complex.exp (-((k : ℂ) * (θ : ℂ) * Complex.I)) * circlePullback g θ := by
  have hint : ∀ θ : ℝ,
      deriv (circleMap 0 1) θ • ((fun z : ℂ => z ^ (-(k + 1)) • g z) (circleMap 0 1 θ))
        = Complex.I * (Complex.exp (-((k : ℂ) * (θ : ℂ) * Complex.I)) * circlePullback g θ) := by
    intro θ
    have he : circleMap 0 1 θ = Complex.exp ((θ : ℂ) * Complex.I) := by
      simp [circleMap]
    rw [deriv_circleMap, he]
    have hne : Complex.exp ((θ : ℂ) * Complex.I) ≠ 0 := Complex.exp_ne_zero _
    have h1 : Complex.exp ((θ : ℂ) * Complex.I) * Complex.exp ((θ : ℂ) * Complex.I) ^ (-(k + 1))
        = Complex.exp ((θ : ℂ) * Complex.I) ^ (-k) := by
      rw [← zpow_one_add₀ hne]
      congr 1
      ring
    have h2 : Complex.exp ((θ : ℂ) * Complex.I) ^ (-k)
        = Complex.exp (-((k : ℂ) * (θ : ℂ) * Complex.I)) := by
      rw [← Complex.exp_int_mul]
      congr 1
      push_cast
      ring
    show (Complex.exp ((θ : ℂ) * Complex.I) * Complex.I)
        • (Complex.exp ((θ : ℂ) * Complex.I) ^ (-(k + 1)) • g (Complex.exp ((θ : ℂ) * Complex.I)))
        = Complex.I * (Complex.exp (-((k : ℂ) * (θ : ℂ) * Complex.I))
          * g (Complex.exp ((θ : ℂ) * Complex.I)))
    simp only [smul_eq_mul]
    calc Complex.exp ((θ : ℂ) * Complex.I) * Complex.I
          * (Complex.exp ((θ : ℂ) * Complex.I) ^ (-(k + 1)) * g (Complex.exp ((θ : ℂ) * Complex.I)))
        = Complex.I * ((Complex.exp ((θ : ℂ) * Complex.I)
            * Complex.exp ((θ : ℂ) * Complex.I) ^ (-(k + 1)))
            * g (Complex.exp ((θ : ℂ) * Complex.I))) := by ring
      _ = _ := by rw [h1, h2]
  have hci : (∮ z in C(0, 1), z ^ (-(k + 1)) • g z)
      = ∫ θ in (0 : ℝ)..(2 * Real.pi),
          Complex.I * (Complex.exp (-((k : ℂ) * (θ : ℂ) * Complex.I)) * circlePullback g θ) := by
    rw [circleIntegral]
    exact intervalIntegral.integral_congr (fun θ _ => hint θ)
  unfold laurentCoef
  rw [hci, intervalIntegral.integral_const_mul, smul_eq_mul]
  have hI : Complex.I ≠ 0 := Complex.I_ne_zero
  have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
  first
    | (field_simp; ring)
    | field_simp

theorem fourier_two_pi (n : ℤ) (x : ℝ) :
    AddCircle.AddCircle.fourier (T := 2 * Real.pi) n (x : AddCircle (2 * Real.pi))
      = Complex.exp ((n : ℂ) * (x : ℂ) * Complex.I) := by
  rw [AddCircle.fourier_coe_apply]
  congr 1
  have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
  push_cast
  first
    | (field_simp; ring)
    | field_simp

theorem fourier_two_pi_neg (k : ℤ) (x : ℝ) :
    AddCircle.AddCircle.fourier (T := 2 * Real.pi) (-k) (x : AddCircle (2 * Real.pi))
      = Complex.exp (-((k : ℂ) * (x : ℂ) * Complex.I)) := by
  rw [fourier_two_pi]
  congr 1
  push_cast
  ring_nf

/-- The lift of a `2π`-periodic function to `AddCircle (2π)` agrees with it on all reals. -/
theorem liftIoc_apply_of_periodic (F : ℝ → ℂ) (hper : Function.Periodic F (2 * Real.pi))
    (θ : ℝ) :
    AddCircle.liftIoc (2 * Real.pi) 0 F (θ : AddCircle (2 * Real.pi)) = F θ := by
  obtain ⟨b, hb, hbθ⟩ := AddCircle.eq_coe_Ioc (p := 2 * Real.pi) (θ : AddCircle (2 * Real.pi))
  rw [← hbθ, AddCircle.liftIoc_zero_coe_apply hb]
  have h0 : ((θ - b : ℝ) : AddCircle (2 * Real.pi)) = 0 := by
    rw [AddCircle.coe_sub, ← hbθ, sub_self]
  obtain ⟨n, hn⟩ := (AddCircle.coe_eq_zero_iff (2 * Real.pi)).1 h0
  rw [zsmul_eq_mul] at hn
  calc F b = F (b + (n : ℝ) * (2 * Real.pi)) := ((hper.int_mul n) b).symm
    _ = F θ := by congr 1; linarith

/-- **Fourier bridge.** On the unit circle `g(e^{iθ}) = ∑ a_k e^{ikθ}` where
`a_k` are the Laurent coefficients (radius 2) and `a` is summable.
Route: contour shift to radius 1, `circleIntegral_def_Icc`/`deriv_circleMap` to identify `a k`
with `AddCircle.AddCircle.fourierCoeff` of `θ ↦ g(e^{iθ})` (period `2π`), then
`AddCircle.AddCircle.hasSum_fourier_series_apply_of_summable`. -/
theorem unit_circle_series (g : ℂ → ℂ) (V : Set ℂ) (hV : IsOpen V)
    (hAV : {z : ℂ | 1 / 2 ≤ ‖z‖ ∧ ‖z‖ ≤ 2} ⊆ V) (hg : DifferentiableOn ℂ g V)
    (a : ℤ → ℂ) (ha : a = laurentCoef g 2) (hs : Summable a) (θ : ℝ) :
    HasSum (fun k : ℤ => a k * Complex.exp ((k : ℂ) * (θ : ℂ) * Complex.I))
      (g (Complex.exp ((θ : ℂ) * Complex.I))) := by
  subst ha
  have hcont := continuous_circlePullback g V hAV hg
  have hper := periodic_circlePullback g
  obtain ⟨f, hf⟩ : ∃ f : C(AddCircle (2 * Real.pi), ℂ),
      ∀ x : ℝ, f (x : AddCircle (2 * Real.pi)) = circlePullback g x :=
    ⟨⟨AddCircle.liftIoc (2 * Real.pi) 0 (circlePullback g),
      AddCircle.liftIoc_zero_continuous (p := 2 * Real.pi)
        (by simpa using (hper 0).symm) hcont.continuousOn⟩,
      fun x => liftIoc_apply_of_periodic _ hper x⟩
  have hcoef : ∀ k : ℤ, AddCircle.fourierCoeff (⇑f) k = laurentCoef g 2 k := by
    intro k
    rw [AddCircle.fourierCoeff_eq_intervalIntegral _ k 0,
      laurentCoef_shift_gen g V hV hAV hg 1 2 (by norm_num) (by norm_num) (by norm_num) k,
      laurentCoef_one_eq]
    simp only [zero_add]
    have hI : ∫ x in (0 : ℝ)..(2 * Real.pi),
          AddCircle.fourier (T := 2 * Real.pi) (-k) (x : AddCircle (2 * Real.pi))
            • f (x : AddCircle (2 * Real.pi))
        = ∫ x in (0 : ℝ)..(2 * Real.pi),
          Complex.exp (-((k : ℂ) * (x : ℂ) * Complex.I)) * circlePullback g x :=
      intervalIntegral.integral_congr (fun x _ => by
        simp only [hf, fourier_two_pi_neg, smul_eq_mul])
    rw [hI, Complex.real_smul]
    congr 1
    push_cast
    ring
  have hsc : Summable (AddCircle.fourierCoeff (⇑f)) := by
    have : AddCircle.fourierCoeff (⇑f) = laurentCoef g 2 := funext hcoef
    rw [this]
    exact hs
  have hsum : HasSum (fun i : ℤ => AddCircle.fourierCoeff (⇑f) i
        • (AddCircle.fourier i : C(AddCircle (2 * Real.pi), ℂ)) (θ : AddCircle (2 * Real.pi)))
      (f (θ : AddCircle (2 * Real.pi))) := by
    first
      | exact AddCircle.hasSum_fourier_series_apply_of_summable hsc _
      | exact AddCircle.hasSum_fourier_series_apply_of_summable hsc _
  rw [hf θ] at hsum
  simp only [hcoef, fourier_two_pi, smul_eq_mul] at hsum
  exact hsum

/-- **Laurent / Fourier step** (assembled from the lemmas above and `unit_circle_series`).
A function holomorphic near the closed annulus `1/2 ≤ |z| ≤ 2`, bounded by `M` there and
symmetric under `z ↦ 1/z`, has a cosine expansion on the unit circle with coefficients
`‖c k‖ ≤ 2 M 2^{-k}`.

Proof route: `a k = (2πi)⁻¹ ∮_{|z|=2} z^{-(k+1)} g z`; contour shift
(`Complex.circleIntegral_eq_of_differentiable_on_annulus_off_countable`) to radius `1/2` for
the `k < 0` bound and to radius `1` to identify `a k` with `AddCircle.AddCircle.fourierCoeff`;
`AddCircle.AddCircle.hasSum_fourier_series_apply_of_summable` gives `g(e^{iθ}) = ∑ a k e^{ikθ}`;
symmetrise `b k = (a k + a (-k))/2` (using evenness of `θ ↦ g(e^{iθ})`) and fold:
`c 0 = b 0`, `c k = 2 b k`. -/
theorem laurent_cos (g : ℂ → ℂ) (V : Set ℂ) (hV : IsOpen V)
    (hAV : {z : ℂ | 1 / 2 ≤ ‖z‖ ∧ ‖z‖ ≤ 2} ⊆ V) (hg : DifferentiableOn ℂ g V) (M : ℝ)
    (hM : ∀ z : ℂ, 1 / 2 ≤ ‖z‖ → ‖z‖ ≤ 2 → ‖g z‖ ≤ M)
    (hsymm : ∀ z : ℂ, 1 / 2 ≤ ‖z‖ → ‖z‖ ≤ 2 → g z⁻¹ = g z) :
    ∃ c : ℕ → ℂ, (∀ k : ℕ, ‖c k‖ ≤ 2 * M * (1 / 2 : ℝ) ^ k) ∧
      ∀ θ : ℝ, HasSum (fun k : ℕ => c k * Complex.cos ((k : ℂ) * (θ : ℂ)))
        (g (Complex.exp ((θ : ℂ) * Complex.I))) := by
  have hM0 : 0 ≤ M := (norm_nonneg _).trans (hM 1 (by norm_num) (by norm_num))
  obtain ⟨a, ha⟩ : ∃ a : ℤ → ℂ, a = laurentCoef g 2 := ⟨_, rfl⟩
  -- two-sided geometric bound on the coefficients
  have hbd : ∀ k : ℤ, ‖a k‖ ≤ M * (1 / 2 : ℝ) ^ k.natAbs := by
    intro k
    rcases Int.eq_nat_or_neg k with ⟨n, rfl | rfl⟩
    · have h := laurentCoef_le g M hM 2 (by norm_num) (by norm_num) (by norm_num) (n : ℤ)
      rw [ha]
      calc ‖laurentCoef g 2 (n : ℤ)‖ ≤ M * (2 : ℝ) ^ (-(n : ℤ)) := h
        _ = M * (1 / 2 : ℝ) ^ (Int.natAbs (n : ℤ)) := by
          rw [Int.natAbs_natCast, zpow_neg, zpow_natCast, one_div, inv_pow]
    · have h := laurentCoef_le g M hM (1 / 2) (by norm_num) (by norm_num) (by norm_num)
        (-(n : ℤ))
      rw [ha]
      calc ‖laurentCoef g 2 (-(n : ℤ))‖ = ‖laurentCoef g (1 / 2) (-(n : ℤ))‖ := by
            rw [laurentCoef_shift g V hV hAV hg]
        _ ≤ M * (1 / 2 : ℝ) ^ (-(-(n : ℤ))) := h
        _ = M * (1 / 2 : ℝ) ^ (Int.natAbs (-(n : ℤ))) := by
          rw [neg_neg, zpow_natCast, Int.natAbs_neg, Int.natAbs_natCast]
  have hs : Summable a := Summable.of_norm_bounded (summable_geometric_int M) hbd
  have hser := unit_circle_series g V hV hAV hg a ha hs
  -- the reflected series
  have h2 : ∀ θ : ℝ, HasSum (fun k : ℤ => a (-k) * Complex.exp ((k : ℂ) * (θ : ℂ) * Complex.I))
      (g (Complex.exp ((θ : ℂ) * Complex.I))) := by
    intro θ
    have h' := hser (-θ)
    have e : Complex.exp (((-θ : ℝ) : ℂ) * Complex.I) = (Complex.exp ((θ : ℂ) * Complex.I))⁻¹ := by
      rw [← Complex.exp_neg]
      congr 1
      push_cast
      ring
    have hn1 : ‖Complex.exp ((θ : ℂ) * Complex.I)‖ = 1 := Complex.norm_exp_ofReal_mul_I θ
    have hsy : g (Complex.exp ((θ : ℂ) * Complex.I))⁻¹ = g (Complex.exp ((θ : ℂ) * Complex.I)) :=
      hsymm _ (by rw [hn1]; norm_num) (by rw [hn1]; norm_num)
    rw [e, hsy] at h'
    have hfun : (fun k : ℤ => a (-k) * Complex.exp ((k : ℂ) * (θ : ℂ) * Complex.I))
        = (fun k : ℤ => a k * Complex.exp ((k : ℂ) * ((-θ : ℝ) : ℂ) * Complex.I))
          ∘ (Equiv.neg ℤ) := by
      funext k
      simp only [Function.comp, Equiv.neg_apply]
      rw [show ((-k : ℤ) : ℂ) * ((-θ : ℝ) : ℂ) * Complex.I = (k : ℂ) * (θ : ℂ) * Complex.I by
        push_cast; ring]
    rw [hfun]
    exact (Equiv.neg ℤ).hasSum_iff.2 h'
  refine ⟨foldCoef a, ?_, fun θ => fold_cos a θ _ (hser θ) (h2 θ)⟩
  intro n
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · have h := hbd 0
    simp only [foldCoef, ↓reduceIte, pow_zero, mul_one]
    simp only [Int.natAbs_zero, pow_zero, mul_one] at h
    linarith
  · have h1 := hbd (n : ℤ)
    have h2' := hbd (-(n : ℤ))
    simp only [Int.natAbs_natCast, Int.natAbs_neg] at h1 h2'
    simp only [foldCoef, Nat.pos_iff_ne_zero.1 hn, if_false]
    calc ‖a n + a (-n)‖ ≤ ‖a n‖ + ‖a (-n)‖ := norm_add_le _ _
      _ ≤ 2 * M * (1 / 2 : ℝ) ^ n := by linarith

theorem norm_cos_nat_mul_le (k : ℕ) (θ : ℝ) : ‖Complex.cos ((k : ℂ) * (θ : ℂ))‖ ≤ 1 := by
  have h : (k : ℂ) * (θ : ℂ) = ((k * θ : ℝ) : ℂ) := by push_cast; ring
  rw [h, ← Complex.ofReal_cos, Complex.norm_real, Real.norm_eq_abs]
  exact Real.abs_cos_le_one _

/-- The Joukowski image of `e^{iθ}` is `(1 + cos θ)/2`. -/
theorem jouk01_exp (x θ : ℝ) (hcos : Real.cos θ = 2 * x - 1) :
    jouk01 (Complex.exp ((θ : ℂ) * Complex.I)) = (x : ℂ) := by
  have hinv : (Complex.exp ((θ : ℂ) * Complex.I))⁻¹ = Complex.exp (-(θ : ℂ) * Complex.I) := by
    rw [← Complex.exp_neg, neg_mul]
  have h2 : 2 * Complex.cos (θ : ℂ)
      = Complex.exp ((θ : ℂ) * Complex.I) + (Complex.exp ((θ : ℂ) * Complex.I))⁻¹ := by
    rw [Complex.two_cos, hinv]
  have h3 : Complex.cos (θ : ℂ) = 2 * (x : ℂ) - 1 := by
    rw [← Complex.ofReal_cos, hcos]
    push_cast
    ring
  unfold jouk01
  rw [← h2, h3]
  ring

/-- **Chebyshev coefficients decay geometrically on `E₂`.**
If `f` is holomorphic on an open set containing `E₂` and bounded by `M` there, then
`f = ∑ c_k T_k(2t-1)` on `[0,1]` with `‖c_k‖ ≤ 2 M 2^{-k}`, and every truncation has uniform
error at most `2 M 2^{-d}`. -/
theorem chebyshev_approx_E2 (f : ℂ → ℂ) (U : Set ℂ) (hU : IsOpen U)
    (hf : DifferentiableOn ℂ f U) (hsub : filledE2 ⊆ U) (M : ℝ)
    (hM : ∀ t ∈ filledE2, ‖f t‖ ≤ M) :
    ∃ c : ℕ → ℂ, (∀ k : ℕ, ‖c k‖ ≤ 2 * M * (1 / 2 : ℝ) ^ k) ∧
      ∀ (d : ℕ) (x : ℝ), 0 ≤ x → x ≤ 1 →
        ‖f (x : ℂ) - ∑ k ∈ Finset.range (d + 1),
            c k * (Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * (x : ℂ) - 1)‖
          ≤ 2 * M * (1 / 2 : ℝ) ^ d := by
  -- the pulled-back function and its open domain
  set V : Set ℂ := {z : ℂ | z ≠ 0} ∩ jouk01 ⁻¹' U with hVdef
  have hVopen : IsOpen V :=
    jouk01_continuousOn.isOpen_inter_preimage isOpen_compl_singleton hU
  have hAV : {z : ℂ | 1 / 2 ≤ ‖z‖ ∧ ‖z‖ ≤ 2} ⊆ V := by
    intro z hz
    have hz0 : z ≠ 0 := norm_pos_iff.mp (lt_of_lt_of_le (by norm_num) hz.1)
    exact ⟨hz0, hsub (jouk01_mem hz.1 hz.2)⟩
  have hjd : DifferentiableOn ℂ jouk01 V :=
    fun z hz => (jouk01_differentiableAt hz.1).differentiableWithinAt
  have hgV : DifferentiableOn ℂ (fun z => f (jouk01 z)) V :=
    hf.comp hjd (fun z hz => hz.2)
  obtain ⟨c, hc, hsum⟩ := laurent_cos (fun z => f (jouk01 z)) V hVopen hAV hgV M
    (fun z h1 h2 => hM _ (jouk01_mem h1 h2))
    (fun z _ _ => by simp only [jouk01_inv])
  refine ⟨c, hc, ?_⟩
  intro d x hx0 hx1
  set θ : ℝ := Real.arccos (2 * x - 1) with hθ
  have hcos : Real.cos θ = 2 * x - 1 := Real.cos_arccos (by linarith) (by linarith)
  have hpt := jouk01_exp x θ hcos
  have hs := hsum θ
  simp only [hpt] at hs
  -- Chebyshev polynomials evaluate to cosines
  have h3 : Complex.cos (θ : ℂ) = 2 * (x : ℂ) - 1 := by
    rw [← Complex.ofReal_cos, hcos]
    push_cast
    ring
  have hT : ∀ k : ℕ, (Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * (x : ℂ) - 1)
      = Complex.cos ((k : ℂ) * (θ : ℂ)) := by
    intro k
    rw [← h3, Polynomial.Chebyshev.T_complex_cos]
    simp
  have hsumeq : ∑ k ∈ Finset.range (d + 1),
        c k * (Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * (x : ℂ) - 1)
      = ∑ k ∈ Finset.range (d + 1), c k * Complex.cos ((k : ℂ) * (θ : ℂ)) :=
    Finset.sum_congr rfl (fun k _ => by rw [hT k])
  rw [hsumeq]
  -- tail
  have htail := (hasSum_nat_add_iff' (d + 1)).2 hs
  have hgeom : HasSum (fun i : ℕ => 2 * M * (1 / 2 : ℝ) ^ (d + 1) * (1 / 2 : ℝ) ^ i)
      (2 * M * (1 / 2 : ℝ) ^ (d + 1) * 2) :=
    hasSum_geometric_two.mul_left _
  have hbound := htail.norm_le_of_bounded hgeom (fun i => by
    calc ‖c (i + (d + 1)) * Complex.cos (((i + (d + 1) : ℕ) : ℂ) * (θ : ℂ))‖
        ≤ ‖c (i + (d + 1))‖ := by
          rw [norm_mul]
          exact mul_le_of_le_one_right (norm_nonneg _) (norm_cos_nat_mul_le _ _)
      _ ≤ 2 * M * (1 / 2 : ℝ) ^ (i + (d + 1)) := hc _
      _ = 2 * M * (1 / 2 : ℝ) ^ (d + 1) * (1 / 2 : ℝ) ^ i := by rw [pow_add]; ring)
  have e : 2 * M * (1 / 2 : ℝ) ^ (d + 1) * 2 = 2 * M * (1 / 2 : ℝ) ^ d := by
    rw [pow_succ]; ring
  rw [e] at hbound
  exact hbound

end DirichletDivisor
