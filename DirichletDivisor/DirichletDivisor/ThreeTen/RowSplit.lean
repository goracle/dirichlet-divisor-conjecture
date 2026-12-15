module
public import DirichletDivisor.ThreeTen.ColumnPoisson
public import DirichletDivisor.ThreeTen.UniversalPhase
public import DirichletDivisor.ThreeTen.Oscillatory

@[expose] public section
set_option linter.style.whitespace false

/-!
# Splitting a Poisson row into its stationary and non-stationary phases

The Poisson rows of `gcol_poisson` are `∫ cos(2πkt) g_n(t) dt` with
`g_n(t) = A(t) cos(2πnN/t)` and amplitude `A(t) = t · sinc(2πnh/t)^r` (`ampR`).  By
`cos α cos β = (cos(α+β) + cos(α−β))/2`:

* the `α + β` part has phase `kt + nN/t`, i.e. `cos(2π F(t))` with
  `F = Fphase (nN) k = −nN/t − kt` — the phase with a saddle at `t = √(nN/k)`, handled by
  `row_assembly` and the window lemma; it is written as `Re ∫ A e(F)`;
* the `α − β` part has phase `kt − nN/t` (`FmR`), whose derivative `k + nN/t² ≥ k` never
  vanishes — handled by Lemma A alone.

`row_integral_split` is the exact identity.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Real Complex

/-- The row amplitude `A(t) = t · sinc(2πnh/t)^r`. -/
noncomputable def ampR (h : ℝ) (r n : ℕ) (t : ℝ) : ℝ :=
  t * (Real.sin (2 * π * (n / t) * h) / (2 * π * (n / t) * h)) ^ r

/-- The non-stationary phase `kt − nN/t` (as `ν t − c/t`). -/
noncomputable def FmR (c ν t : ℝ) : ℝ := ν * t - c / t

theorem eF_re (F : ℝ → ℝ) (x : ℝ) : (eF F x).re = Real.cos (2 * π * F x) := by
  unfold eF
  rw [show 2 * (Real.pi : ℂ) * I * ((F x : ℝ) : ℂ) = ((2 * π * F x : ℝ) : ℂ) * I by
    push_cast; ring, Complex.exp_ofReal_mul_I_re]

/-- `∫ A cos(2πF) = Re ∫ A e(F)`. -/
theorem integral_mul_cos_eq_re (A F : ℝ → ℝ) (a b : ℝ) (hab : a ≤ b)
    (hA : ContinuousOn A (Set.Icc a b)) (hF : ContinuousOn F (Set.Icc a b)) :
    ∫ t in a..b, A t * Real.cos (2 * π * F t) = (∫ t in a..b, (A t : ℂ) * eF F t).re := by
  have hi : IntervalIntegrable (fun t => (A t : ℂ) * eF F t) volume a b :=
    ((Complex.continuous_ofReal.comp_continuousOn hA).mul
      (continuousOn_eF F _ hF)).intervalIntegrable_of_Icc hab
  rw [← Complex.reCLM_apply, ← Complex.reCLM.intervalIntegral_comp_comm hi]
  refine intervalIntegral.integral_congr (fun t _ => ?_)
  simp only [Complex.reCLM_apply, Complex.re_ofReal_mul, eF_re]

theorem continuousOn_ampR {h : ℝ} (hh : 0 < h) (r : ℕ) {n : ℕ} (hn : 1 ≤ n) :
    ContinuousOn (ampR h r n) (Set.Ioi 0) := by
  have hn0 : (0 : ℝ) < n := by
    have : (1 : ℝ) ≤ n := by exact_mod_cast hn
    linarith
  have hne : ∀ t ∈ Set.Ioi (0 : ℝ), t ≠ 0 := fun t ht => (Set.mem_Ioi.mp ht).ne'
  have hx : ContinuousOn (fun t : ℝ => 2 * π * (n / t) * h) (Set.Ioi 0) :=
    (continuousOn_const.mul (continuousOn_const.div continuousOn_id hne)).mul continuousOn_const
  have hxne : ∀ t ∈ Set.Ioi (0 : ℝ), 2 * π * (n / t) * h ≠ 0 := by
    intro t ht
    exact (mul_pos (mul_pos (mul_pos two_pos Real.pi_pos)
      (div_pos hn0 (Set.mem_Ioi.mp ht))) hh).ne'
  have hs : ContinuousOn (fun t : ℝ => Real.sin (2 * π * (n / t) * h) / (2 * π * (n / t) * h))
      (Set.Ioi 0) :=
    (Real.continuous_sin.comp_continuousOn hx).div hx hxne
  exact continuousOn_id.mul (hs.pow r)

theorem continuousOn_Fphase (c ν : ℝ) : ContinuousOn (Fphase c ν) (Set.Ioi 0) := by
  have hne : ∀ t ∈ Set.Ioi (0 : ℝ), t ≠ 0 := fun t ht => (Set.mem_Ioi.mp ht).ne'
  show ContinuousOn (fun x : ℝ => -c / x - ν * x) (Set.Ioi 0)
  exact (continuousOn_const.div continuousOn_id hne).sub (continuousOn_const.mul continuousOn_id)

theorem continuousOn_FmR (c ν : ℝ) : ContinuousOn (FmR c ν) (Set.Ioi 0) := by
  have hne : ∀ t ∈ Set.Ioi (0 : ℝ), t ≠ 0 := fun t ht => (Set.mem_Ioi.mp ht).ne'
  show ContinuousOn (fun x : ℝ => ν * x - c / x) (Set.Ioi 0)
  exact (continuousOn_const.mul continuousOn_id).sub (continuousOn_const.div continuousOn_id hne)

/-- Pointwise product-to-sum for one row. -/
theorem cos_mul_gcolR (h : ℝ) (r : ℕ) (N : ℝ) (n k : ℕ) (t : ℝ) :
    Real.cos (2 * π * k * t) * gcolR h r N n t
      = ampR h r n t / 2 * (Real.cos (2 * π * Fphase (n * N) k t)
          + Real.cos (2 * π * FmR (n * N) k t)) := by
  unfold gcolR ampR Fphase FmR
  rw [show 2 * π * (-((n : ℝ) * N) / t - (k : ℝ) * t)
      = -(2 * π * (k : ℝ) * t + 2 * π * (n : ℝ) * N / t) by ring, Real.cos_neg,
    show 2 * π * ((k : ℝ) * t - (n : ℝ) * N / t)
      = 2 * π * (k : ℝ) * t - 2 * π * (n : ℝ) * N / t by ring,
    Real.cos_add, Real.cos_sub]
  ring

/-- **Row split.**  For `n ≥ 1`, `1 ≤ m ≤ Y`:
`∫_m^Y cos(2πkt) g_n = ½ Re ∫_m^Y A e(Fphase (nN) k) + ½ ∫_m^Y A cos(2π(kt − nN/t))`. -/
theorem row_integral_split {h : ℝ} (hh : 0 < h) (r : ℕ) (N : ℝ) {n : ℕ} (hn : 1 ≤ n) (k : ℕ)
    (m Y : ℕ) (hm : 1 ≤ m) (hmY : m ≤ Y) :
    ∫ t in (m : ℝ)..Y, cosW k t * gcol h r N n t
      = (((1 / 2) * (∫ t in (m : ℝ)..Y, (ampR h r n t : ℂ) * eF (Fphase (n * N) k) t).re
          + (1 / 2) * ∫ t in (m : ℝ)..Y, ampR h r n t * Real.cos (2 * π * FmR (n * N) k t)
          : ℝ) : ℂ) := by
  have hm0 : (0 : ℝ) < m := by
    have : (1 : ℝ) ≤ m := by exact_mod_cast hm
    linarith
  have hmY' : (m : ℝ) ≤ Y := by exact_mod_cast hmY
  have hsub : Set.Icc (m : ℝ) Y ⊆ Set.Ioi 0 := fun t ht => lt_of_lt_of_le hm0 ht.1
  have hA := (continuousOn_ampR hh r hn).mono hsub
  have hF1 := (continuousOn_Fphase ((n : ℝ) * N) (k : ℝ)).mono hsub
  have hF2 := (continuousOn_FmR ((n : ℝ) * N) (k : ℝ)).mono hsub
  have hpt : ∀ t : ℝ, cosW k t * gcol h r N n t
      = ((ampR h r n t / 2 * (Real.cos (2 * π * Fphase (n * N) k t)
          + Real.cos (2 * π * FmR (n * N) k t)) : ℝ) : ℂ) := by
    intro t
    unfold cosW gcol
    rw [← Complex.ofReal_mul, cos_mul_gcolR]
  have i1 : IntervalIntegrable
      (fun t => ampR h r n t * Real.cos (2 * π * Fphase (n * N) k t)) volume m Y :=
    (hA.mul (Real.continuous_cos.comp_continuousOn
      (continuousOn_const.mul hF1))).intervalIntegrable_of_Icc hmY'
  have i2 : IntervalIntegrable
      (fun t => ampR h r n t * Real.cos (2 * π * FmR (n * N) k t)) volume m Y :=
    (hA.mul (Real.continuous_cos.comp_continuousOn
      (continuousOn_const.mul hF2))).intervalIntegrable_of_Icc hmY'
  rw [intervalIntegral.integral_congr (fun t _ => hpt t), intervalIntegral.integral_ofReal]
  congr 1
  have e : (fun t : ℝ => ampR h r n t / 2 * (Real.cos (2 * π * Fphase (n * N) k t)
          + Real.cos (2 * π * FmR (n * N) k t)))
      = fun t : ℝ => 1 / 2 * (ampR h r n t * Real.cos (2 * π * Fphase (n * N) k t))
          + 1 / 2 * (ampR h r n t * Real.cos (2 * π * FmR (n * N) k t)) := by
    funext t
    ring
  rw [e, intervalIntegral.integral_add (i1.const_mul _) (i2.const_mul _),
    intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
    integral_mul_cos_eq_re (ampR h r n) (Fphase ((n : ℝ) * N) (k : ℝ)) m Y hmY' hA hF1]

end ThreeTen
end DirichletDivisor
