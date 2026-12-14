import DirichletDivisor.SmoothTaylorBand
import DirichletDivisor.BandSmoothGrowth

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-! # Per-band, per-column smoothed evaluator

For band `T`, column `a`:
* if the Taylor order `d` satisfies `9 c₁ + B ln N + 1 ≤ d` (`c₁ = 16π T r h/a`), the smoothed band
  sum is the Taylor combination of monomial fast columns `tayFast`;
* otherwise the smoothing factor is `≤ N^{-B}` on the whole band and the evaluator is `0`.

Two independent accuracy exponents: `A` (fast columns) and `B` (Taylor / dropping). -/

theorem abs_moment_le {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L) (k : ℕ) :
    |∫ t, t ^ k ∂ψ| ≤ L ^ k := by
  have hprob := h.prob
  have := MeasureTheory.norm_integral_le_of_norm_le_const (μ := ψ) (f := fun t : ℝ => t ^ k)
    (C := L ^ k) (by
      filter_upwards [h.supp] with t ht
      rw [Real.norm_eq_abs, abs_pow]
      exact pow_le_pow_left₀ (abs_nonneg t) ht k)
  rw [Real.norm_eq_abs] at this
  first
    | simpa using this
    | simpa [MeasureTheory.Measure.real, MeasureTheory.measure_univ] using this

theorem coefK_abs_le {h : ℝ} (hh : 0 < h) (r : ℕ) (a : ℝ) (ha : 1 ≤ a) (k : ℕ) :
    |((Complex.I ^ k).re / (k.factorial : ℝ)) * (2 * Real.pi / a) ^ k
        * ∫ t, t ^ k ∂(boxSpline h r)|
      ≤ (2 * Real.pi * ((r : ℝ) * h)) ^ k / (k.factorial : ℝ) := by
  have hpi := Real.pi_pos
  have ha0 : 0 < a := by linarith
  have hre : |(Complex.I ^ k).re| ≤ 1 := by
    calc |(Complex.I ^ k).re| ≤ ‖Complex.I ^ k‖ := Complex.abs_re_le_norm _
      _ = 1 := by simp
  have hmom := abs_moment_le (compactMeanZero_boxSpline hh r) k
  have hfac : (0 : ℝ) < (k.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos k
  have h2a : (2 * Real.pi / a) ^ k ≤ (2 * Real.pi) ^ k :=
    pow_le_pow_left₀ (by positivity) (div_le_self (by positivity) ha) k
  rw [abs_mul, abs_mul, abs_div, abs_of_pos hfac, abs_pow, abs_of_nonneg (by positivity :
    (0 : ℝ) ≤ 2 * Real.pi / a)]
  have h1 : |(Complex.I ^ k).re| / (k.factorial : ℝ) ≤ 1 / (k.factorial : ℝ) :=
    div_le_div_of_nonneg_right hre hfac.le
  have hmom' : |∫ t, t ^ k ∂(boxSpline h r)| ≤ ((r : ℝ) * h) ^ k := hmom
  calc |(Complex.I ^ k).re| / (k.factorial : ℝ) * (2 * Real.pi / a) ^ k
        * |∫ t, t ^ k ∂(boxSpline h r)|
      ≤ 1 / (k.factorial : ℝ) * (2 * Real.pi) ^ k * ((r : ℝ) * h) ^ k := by
        apply mul_le_mul (mul_le_mul h1 h2a (by positivity) (by positivity)) hmom'
          (abs_nonneg _) (by positivity)
    _ = (2 * Real.pi * ((r : ℝ) * h)) ^ k / (k.factorial : ℝ) := by
        rw [mul_pow]; ring

/-- The smoothing Taylor coefficient bound with the column decay retained.
This is sharper than coefK_abs_le by the factor a^(-k). -/
theorem coefK_abs_le_div {h : ℝ} (hh : 0 < h) (r : ℕ) (a : ℝ) (ha : 1 ≤ a) (k : ℕ) :
    |((Complex.I ^ k).re / (k.factorial : ℝ)) * (2 * Real.pi / a) ^ k
        * ∫ t, t ^ k ∂(boxSpline h r)|
      ≤ (2 * Real.pi * ((r : ℝ) * h) / a) ^ k / (k.factorial : ℝ) := by
  have hpi := Real.pi_pos
  have ha0 : 0 < a := by linarith
  have hre : |(Complex.I ^ k).re| ≤ 1 := by
    calc |(Complex.I ^ k).re| ≤ ‖Complex.I ^ k‖ := Complex.abs_re_le_norm _
      _ = 1 := by simp
  have hmom := abs_moment_le (compactMeanZero_boxSpline hh r) k
  have hfac : (0 : ℝ) < (k.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos k
  have hL : 0 ≤ (r : ℝ) * h := mul_nonneg (Nat.cast_nonneg r) hh.le
  rw [abs_mul, abs_mul, abs_div, abs_of_pos hfac, abs_pow,
    abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * Real.pi / a)]
  have h1 : |(Complex.I ^ k).re| / (k.factorial : ℝ) ≤ 1 / (k.factorial : ℝ) :=
    div_le_div_of_nonneg_right hre hfac.le
  have hmom' : |∫ t, t ^ k ∂(boxSpline h r)| ≤ ((r : ℝ) * h) ^ k := hmom
  calc
    |(Complex.I ^ k).re| / (k.factorial : ℝ) * (2 * Real.pi / a) ^ k
        * |∫ t, t ^ k ∂(boxSpline h r)|
      ≤ 1 / (k.factorial : ℝ) * (2 * Real.pi / a) ^ k * ((r : ℝ) * h) ^ k := by
        apply mul_le_mul (mul_le_mul h1 le_rfl (by positivity) (by positivity)) hmom'
          (abs_nonneg _) (by positivity)
    _ = ((2 * Real.pi / a) * ((r : ℝ) * h)) ^ k / (k.factorial : ℝ) := by
        rw [mul_pow]
        ring
    _ = (2 * Real.pi * ((r : ℝ) * h) / a) ^ k / (k.factorial : ℝ) := by
        rw [show (2 * Real.pi / a) * ((r : ℝ) * h) =
          2 * Real.pi * ((r : ℝ) * h) / a by field_simp;]

theorem sigma_pow_small {h c X0 B N : ℝ} (r : ℕ) (hh : 0 < h) (hX0 : 0 < X0)
    (hch : X0 ≤ c * h) (hN : 0 < N) (hXr : N ^ B ≤ X0 ^ r) :
    |cosM (unifH h) c ^ r| ≤ N ^ (-B) := by
  have hcpos : 0 < c := by
    by_contra hc
    push Not at hc
    nlinarith
  have hch0 : 0 < c * h := by linarith
  rw [cosM_unifH hh hcpos.ne', abs_pow]
  have h1 : |Real.sin (c * h) / (c * h)| ≤ 1 / X0 := by
    rw [abs_div, abs_of_pos hch0]
    calc |Real.sin (c * h)| / (c * h) ≤ 1 / (c * h) :=
          div_le_div_of_nonneg_right (Real.abs_sin_le_one _) hch0.le
      _ ≤ 1 / X0 := one_div_le_one_div_of_le hX0 hch
  have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 r
  have hNB : 0 < N ^ B := Real.rpow_pos_of_pos hN B
  have hXpos : 0 < X0 ^ r := pow_pos hX0 r
  calc |Real.sin (c * h) / (c * h)| ^ r ≤ (1 / X0) ^ r := h2
    _ = 1 / X0 ^ r := one_div_pow _ _
    _ ≤ 1 / N ^ B := one_div_le_one_div_of_le hNB hXr
    _ = N ^ (-B) := by rw [Real.rpow_neg hN.le, one_div]

/-- The Taylor combination of monomial fast columns. -/
noncomputable def tayFast (h : ℝ) (r d : ℕ) (T N A : ℝ) (a : ℕ) : ℝ :=
  ∑ k ∈ Finset.range d,
    (((Complex.I ^ k).re / (k.factorial : ℝ)) * (2 * Real.pi / (a : ℝ)) ^ k
        * ∫ t, t ^ k ∂(boxSpline h r))
      * colFastP ((k : ℝ) - 2) T N A (fastOrder N A) a

open Classical in
/-- The per-band, per-column evaluator. -/
noncomputable def evalBand (h : ℝ) (r d : ℕ) (B A T N : ℝ) (a : ℕ) : ℝ :=
  if 9 * (16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ)) + B * Real.log N + 1 ≤ (d : ℝ)
  then tayFast h r d T N A a else 0

/-- Taylor-weighted fast error with the smallest admissible exponent cap
for each monomial.  The legacy parameter S is retained only for API
compatibility; the local cap max(0,k-1) makes the required exponent bound
hold term-by-term. -/
noncomputable def fastErrBand (h : ℝ) (r d : ℕ) (_S A T N : ℝ) : ℝ :=
  ∑ k ∈ Finset.range d,
    (2 * Real.pi * ((r : ℝ) * h)) ^ k / (k.factorial : ℝ)
      * (fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T * N ^ (-A))

/-- Evaluator with a local Taylor/drop cutoff.  The Taylor branch is used only
when 16*pi*T*r*h/a <= 8*r*X0; otherwise the box-spline multiplier is
already small on the whole frequency band. -/
noncomputable def evalBandLocal (h : ℝ) (r d : ℕ) (B A X0 T N : ℝ) (a : ℕ) : ℝ :=
  if 16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ) ≤ 8 * (r : ℝ) * X0
  then tayFast h r d T N A a else 0

/-- Taylor-weighted column error retaining the reciprocal-column decay. -/
noncomputable def fastErrBandAt
    (h : ℝ) (r d : ℕ) (_S A T N a : ℝ) : ℝ :=
  ∑ k ∈ Finset.range d,
    (2 * Real.pi * ((r : ℝ) * h) / a) ^ k / (k.factorial : ℝ) *
      (fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T * N ^ (-A))

/-- The local Taylor error is controlled by an exponential in T*r*h/a. -/
theorem fastErrBandAt_exp_le
    (h : ℝ) (hh : 0 < h) (r d : ℕ) (S A T N a : ℝ)
    (hT : 1 ≤ T) (hN : 0 < N) (ha : 0 < a) :
    fastErrBandAt h r d S A T N a
      ≤ fastGrowthConstant * N ^ (-A) *
          Real.exp (16 * Real.pi * ((r : ℝ) * h) * T / a) := by
  classical
  let z : ℝ := (2 * Real.pi * ((r : ℝ) * h) / a) * (8 * T)
  have hz0 : 0 ≤ z := by dsimp [z]; positivity
  have hz : z = 16 * Real.pi * ((r : ℝ) * h) * T / a := by
    dsimp [z]
    field_simp
    ring
  have hNA : 0 ≤ N ^ (-A) := Real.rpow_nonneg hN.le _
  have hK0 : 0 ≤ fastGrowthConstant := fastGrowthConstant_nonneg
  have hterm : ∀ k ∈ Finset.range d,
      (2 * Real.pi * ((r : ℝ) * h) / a) ^ k / (k.factorial : ℝ) *
          (fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T * N ^ (-A))
        ≤ fastGrowthConstant * N ^ (-A) *
            (z ^ k / (k.factorial : ℝ)) := by
    intro k hk
    have hfast := fastConstP_local_growth_le T k hT
    have hconst :
        fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T * N ^ (-A)
          ≤ fastGrowthConstant * (8 * T) ^ k * N ^ (-A) :=
      mul_le_mul_of_nonneg_right hfast hNA
    have hcoef0 :
        0 ≤ (2 * Real.pi * ((r : ℝ) * h) / a) ^ k / (k.factorial : ℝ) := by
      positivity
    calc
      _ ≤ (2 * Real.pi * ((r : ℝ) * h) / a) ^ k / (k.factorial : ℝ) *
          (fastGrowthConstant * (8 * T) ^ k * N ^ (-A)) :=
        mul_le_mul_of_nonneg_left hconst hcoef0
      _ = fastGrowthConstant * N ^ (-A) *
          (((2 * Real.pi * ((r : ℝ) * h) / a) ^ k * (8 * T) ^ k) /
            (k.factorial : ℝ)) := by
        ring
      _ = fastGrowthConstant * N ^ (-A) *
          (((2 * Real.pi * ((r : ℝ) * h) / a * (8 * T)) ^ k) /
            (k.factorial : ℝ)) := by
        rw [← mul_pow]
  unfold fastErrBandAt
  calc
    ∑ k ∈ Finset.range d,
        (2 * Real.pi * ((r : ℝ) * h) / a) ^ k / (k.factorial : ℝ) *
          (fastConstP (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T * N ^ (-A))
      ≤ ∑ k ∈ Finset.range d,
          fastGrowthConstant * N ^ (-A) *
            (z ^ k / (k.factorial : ℝ)) :=
        Finset.sum_le_sum hterm
    _ = fastGrowthConstant * N ^ (-A) *
        ∑ k ∈ Finset.range d, z ^ k / (k.factorial : ℝ) := by
      rw [← Finset.mul_sum]
    _ ≤ fastGrowthConstant * N ^ (-A) * Real.exp z :=
      mul_le_mul_of_nonneg_left (Real.sum_le_exp_of_nonneg hz0 d)
        (mul_nonneg hK0 hNA)
    _ = fastGrowthConstant * N ^ (-A) *
        Real.exp (16 * Real.pi * ((r : ℝ) * h) * T / a) := by rw [hz]

/-- If the local Taylor exponent is logarithmic, the per-column fast error
is a pure power of N. -/
theorem fastErrBandAt_log_le
    (h : ℝ) (hh : 0 < h) (r d : ℕ) (S A T N a κ : ℝ)
    (hT : 1 ≤ T) (hN : 0 < N) (ha : 0 < a)
    (hscale : 16 * Real.pi * ((r : ℝ) * h) * T / a ≤ κ * Real.log N) :
    fastErrBandAt h r d S A T N a
      ≤ fastGrowthConstant * N ^ (κ - A) := by
  have hexp := fastErrBandAt_exp_le h hh r d S A T N a hT hN ha
  have hExpBase :
      Real.exp (16 * Real.pi * ((r : ℝ) * h) * T / a) ≤ N ^ κ := by
    calc
      Real.exp (16 * Real.pi * ((r : ℝ) * h) * T / a)
          ≤ Real.exp (κ * Real.log N) :=
        Real.exp_le_exp.mpr hscale
      _ = N ^ κ := by
        rw [Real.rpow_def_of_pos hN]
        congr 1
        ring
  have hcoef : 0 ≤ fastGrowthConstant * N ^ (-A) :=
    mul_nonneg fastGrowthConstant_nonneg (Real.rpow_nonneg hN.le _)
  calc
    fastErrBandAt h r d S A T N a
        ≤ fastGrowthConstant * N ^ (-A) *
            Real.exp (16 * Real.pi * ((r : ℝ) * h) * T / a) := hexp
    _ ≤ fastGrowthConstant * N ^ (-A) * N ^ κ :=
      mul_le_mul_of_nonneg_left hExpBase hcoef
    _ = fastGrowthConstant * (N ^ (-A) * N ^ κ) := by ring
    _ = fastGrowthConstant * N ^ (-A + κ) := by
      rw [← Real.rpow_add hN]
    _ = fastGrowthConstant * N ^ (κ - A) := by
      congr 1
      congr 1
      ring

theorem fastErrBand_nonneg (h : ℝ) (hh : 0 < h) (r d : ℕ) (S A T N : ℝ) (hT : 0 ≤ T)
    (hN : 0 < N) : 0 ≤ fastErrBand h r d S A T N := by
  unfold fastErrBand
  apply Finset.sum_nonneg
  intro k _
  have hpi := Real.pi_pos
  have hL : 0 ≤ (r : ℝ) * h := mul_nonneg (Nat.cast_nonneg r) hh.le
  have := fastConstP_nonneg (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T hT
  have := Real.rpow_nonneg hN.le (-A)
  positivity

theorem fastErrBand_mono (h : ℝ) (hh : 0 < h) (r d : ℕ) (S A T T' N : ℝ) (hT : 0 ≤ T)
    (hTT : T ≤ T') (hN : 0 < N) :
    fastErrBand h r d S A T N ≤ fastErrBand h r d S A T' N := by
  unfold fastErrBand
  apply Finset.sum_le_sum
  intro k hk
  have hpi := Real.pi_pos
  have hL : 0 ≤ (r : ℝ) * h := mul_nonneg (Nat.cast_nonneg r) hh.le
  have hc : 0 ≤ (2 * Real.pi * ((r : ℝ) * h)) ^ k / (k.factorial : ℝ) := by positivity
  have hNA := Real.rpow_nonneg hN.le (-A)
  have hm := fastConstP_mono (max 0 ((k : ℝ) - 1)) ((k : ℝ) - 2) T T'
    (by linarith [Nat.cast_nonneg (α := ℝ) k]) hT hTT
  exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hm hNA) hc

theorem band_eval_error {h : ℝ} (hh : 0 < h) (r d : ℕ) (hr : 1 ≤ r)
    (S A B T N X0 : ℝ) (hT : 1 ≤ T) (m M a : ℕ) (ha : 1 ≤ a)
    (hm1 : 1 ≤ m) (hm : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ))
    (hN1 : 1 ≤ N) (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hTl : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ T)
    (hS0 : 0 ≤ S) (hSd : (d : ℝ) ≤ S)
    (hX0 : 0 < X0) (hXr : N ^ B ≤ X0 ^ r)
    (hdX : 72 * (r : ℝ) * X0 + B * Real.log N + 1 ≤ (d : ℝ)) :
    |smBand h r T N m M a - evalBand h r d B A T N a|
      ≤ 2 * N ^ (-B) + fastErrBand h r d S A T N := by
  classical
  have hT0 : 0 < T := by linarith
  have hN0 : 0 < N := by linarith
  have hpi := Real.pi_pos
  have ha1 : (1 : ℝ) ≤ a := by exact_mod_cast ha
  have ha0 : (0 : ℝ) < a := by linarith
  have hlog := Real.log_nonneg hN1
  have hNB : 0 ≤ N ^ (-B) := Real.rpow_nonneg hN0.le _
  have hr0 : (0 : ℝ) < r := by exact_mod_cast hr
  have hfe := fastErrBand_nonneg h hh r d S A T N hT0.le hN0
  have h2T : 2 / T ≤ 2 := by
    rw [div_le_iff₀ hT0]; linarith
  by_cases hcond : 9 * (16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ)) + B * Real.log N + 1
      ≤ (d : ℝ)
  · have hev : evalBand h r d B A T N a = tayFast h r d T N A a := by
      unfold evalBand
      rw [if_pos hcond]
    rw [hev]
    set c1 : ℝ := 16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ) with hc1
    have hc10 : 0 ≤ c1 := by rw [hc1]; positivity
    have hBL : 0 ≤ B * Real.log N := mul_nonneg hB hlog
    obtain ⟨hrad, hpick⟩ := taylor_pick c1 (B * Real.log N) hc10 hBL d hcond
    have hrp : N ^ (-B) = Real.exp (-(B * Real.log N)) := by
      rw [Real.rpow_def_of_pos hN0]; congr 1; ring
    have hTay := band_smooth_taylor hh r d T N hT m M a ha0 hm hMT hrad
    have hTay' : |smBand h r T N m M a - tayBand h r d T N m M a| ≤ 2 * N ^ (-B) := by
      refine hTay.trans ?_
      have h1 : (16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ)) ^ d / (d.factorial : ℝ) * 2
          ≤ N ^ (-B) := by
        rw [hrp]; exact hpick
      calc 2 / T * ((16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ)) ^ d / (d.factorial : ℝ) * 2)
          ≤ 2 / T * N ^ (-B) := mul_le_mul_of_nonneg_left h1 (by positivity)
        _ ≤ 2 * N ^ (-B) := mul_le_mul_of_nonneg_right h2T hNB
    have hdiff : tayBand h r d T N m M a - tayFast h r d T N A a
        = ∑ k ∈ Finset.range d,
          (((Complex.I ^ k).re / (k.factorial : ℝ)) * (2 * Real.pi / (a : ℝ)) ^ k
              * ∫ t, t ^ k ∂(boxSpline h r))
            * (colSumP ((k : ℝ) - 2) T N m M a
                - colFastP ((k : ℝ) - 2) T N A (fastOrder N A) a) := by
      unfold tayBand tayFast
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro k _
      ring
    have hTinv : T⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hT
    have hfast : |tayBand h r d T N m M a - tayFast h r d T N A a|
        ≤ fastErrBand h r d S A T N := by
      rw [hdiff]
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      unfold fastErrBand
      apply Finset.sum_le_sum
      intro k hk
      have hk' : k < d := Finset.mem_range.1 hk
      have hkc : (k : ℝ) + 1 ≤ d := by exact_mod_cast hk'
      rw [abs_mul]
      have hcoef := coefK_abs_le hh r (a : ℝ) ha1 k
      let Sk : ℝ := max 0 ((k : ℝ) - 1)
      have hSk0 : 0 ≤ Sk := by dsimp [Sk]; positivity
      have hSkp : (k : ℝ) - 1 ≤ Sk := by dsimp [Sk]; exact le_max_right _ _
      have hSkp' : (k : ℝ) - 2 + 1 ≤ Sk := by nlinarith [hSkp]
      have hcol := column_fast_errorP_pick Sk ((k : ℝ) - 2) T hSk0
        (by linarith [Nat.cast_nonneg (α := ℝ) k]) hSkp'
        hT m M hm1 hm hMT N A hN1 hA hTl a
      have hfc := fastConstP_nonneg Sk ((k : ℝ) - 2) T hT0.le
      have hNA := Real.rpow_nonneg hN0.le (-A)
      have hc0 : 0 ≤ (2 * Real.pi * ((r : ℝ) * h)) ^ k / (k.factorial : ℝ) := by positivity
      refine mul_le_mul hcoef ?_ (abs_nonneg _) hc0
      refine hcol.trans ?_
      calc T⁻¹ * (fastConstP Sk ((k : ℝ) - 2) T * N ^ (-A))
          ≤ 1 * (fastConstP Sk ((k : ℝ) - 2) T * N ^ (-A)) :=
            mul_le_mul_of_nonneg_right hTinv (mul_nonneg hfc hNA)
        _ = _ := one_mul _
    have := abs_sub_le (smBand h r T N m M a) (tayBand h r d T N m M a)
      (tayFast h r d T N A a)
    linarith
  · have hev : evalBand h r d B A T N a = 0 := by
      unfold evalBand
      rw [if_neg hcond]
    rw [hev, sub_zero]
    push Not at hcond
    -- the smoothing factor is tiny on the whole band
    have hc1big : 8 * (r : ℝ) * X0 < 16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ) := by
      have : 72 * (r : ℝ) * X0 + B * Real.log N + 1 ≤ (d : ℝ) := hdX
      have hh9 : 9 * (8 * (r : ℝ) * X0) < 9 * (16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ)) := by
        nlinarith
      linarith
    have hx : X0 < 2 * Real.pi * T * h / (a : ℝ) := by
      have e : 16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ)
          = 8 * (r : ℝ) * (2 * Real.pi * T * h / (a : ℝ)) := by
        field_simp; ring
      rw [e] at hc1big
      have := lt_of_mul_lt_mul_left (by linarith : 8 * (r : ℝ) * X0
          < 8 * (r : ℝ) * (2 * Real.pi * T * h / (a : ℝ))) (by positivity)
      exact this
    have hpt : ∀ n ∈ Ioc m M,
        |partWeight T (n : ℝ) *
          (cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ r
            * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))))|
          ≤ partWeight T (n : ℝ) * N ^ (-B) := by
      intro n hn
      have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
      have hw0 := partWeight_nonneg' T (n : ℝ) hT0 hn0
      by_cases hnT : (n : ℝ) ≤ T
      · rw [partWeight_zero_of_le T hT0 _ hnT]
        simp
      · push Not at hnT
        have hch : X0 ≤ 2 * Real.pi * ((n : ℝ) / (a : ℝ)) * h := by
          have : 2 * Real.pi * T * h / (a : ℝ) ≤ 2 * Real.pi * ((n : ℝ) / (a : ℝ)) * h := by
            rw [show 2 * Real.pi * ((n : ℝ) / (a : ℝ)) * h = 2 * Real.pi * (n : ℝ) * h / (a : ℝ)
              by ring]
            apply div_le_div_of_nonneg_right _ ha0.le
            have h2pi : 0 < 2 * Real.pi := mul_pos (by norm_num) hpi
            have htn : 2 * Real.pi * T < 2 * Real.pi * (n : ℝ) :=
                mul_lt_mul_of_pos_left hnT h2pi
            have htnh : 2 * Real.pi * T * h < 2 * Real.pi * (n : ℝ) * h :=
                mul_lt_mul_of_pos_right htn hh
            linarith
          linarith
        have hs := sigma_pow_small (c := 2 * Real.pi * ((n : ℝ) / (a : ℝ))) r hh hX0 hch hN0 hXr
        rw [abs_mul, abs_of_nonneg hw0, abs_mul]
        have hcosle := Real.abs_cos_le_one (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))
        calc partWeight T (n : ℝ) * (|cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ r|
              * |Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))|)
            ≤ partWeight T (n : ℝ) * (N ^ (-B) * 1) :=
              mul_le_mul_of_nonneg_left (mul_le_mul hs hcosle (abs_nonneg _) hNB) hw0
          _ = partWeight T (n : ℝ) * N ^ (-B) := by rw [mul_one]
    have hsm : |smBand h r T N m M a| ≤ 2 / T * N ^ (-B) := by
      unfold smBand
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      refine (Finset.sum_le_sum hpt).trans ?_
      rw [← Finset.sum_mul]
      exact mul_le_mul_of_nonneg_right (partWeight_sum_le T hT m M hm hMT) hNB
    calc |smBand h r T N m M a| ≤ 2 / T * N ^ (-B) := hsm
      _ ≤ 2 * N ^ (-B) := mul_le_mul_of_nonneg_right h2T hNB
      _ ≤ 2 * N ^ (-B) + fastErrBand h r d S A T N := by linarith


theorem band_eval_error_local {h : ℝ} (hh : 0 < h) (r d : ℕ) (hr : 1 ≤ r)
    (S A B T N X0 : ℝ) (hT : 1 ≤ T) (m M a : ℕ) (ha : 1 ≤ a)
    (hm1 : 1 ≤ m) (hm : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ))
    (hN1 : 1 ≤ N) (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hTl : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ T)
    (hS0 : 0 ≤ S) (hSd : (d : ℝ) ≤ S)
    (hX0 : 0 < X0) (hXr : N ^ B ≤ X0 ^ r)
    (hdX : 72 * (r : ℝ) * X0 + B * Real.log N + 1 ≤ (d : ℝ)) :
    |smBand h r T N m M a - evalBandLocal h r d B A X0 T N a|
      ≤ 2 * N ^ (-B) + fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0) := by
  classical
  have hT0 : 0 < T := by linarith
  have hN0 : 0 < N := by linarith
  have hpi := Real.pi_pos
  have ha1 : (1 : ℝ) ≤ a := by exact_mod_cast ha
  have ha0 : (0 : ℝ) < a := by linarith
  have hlog := Real.log_nonneg hN1
  have hNB : 0 ≤ N ^ (-B) := Real.rpow_nonneg hN0.le _
  have hr0 : (0 : ℝ) < r := by exact_mod_cast hr
  have hL : 0 ≤ (r : ℝ) * h := mul_nonneg hr0.le hh.le
  have h2T : 2 / T ≤ 2 := by
    rw [div_le_iff₀ hT0]; linarith
  by_cases hcond : 16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ)
      ≤ 8 * (r : ℝ) * X0
  · have hev : evalBandLocal h r d B A X0 T N a = tayFast h r d T N A a := by
      unfold evalBandLocal
      rw [if_pos hcond]
    rw [hev]
    set c1 : ℝ := 16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ) with hc1
    have hc10 : 0 ≤ c1 := by rw [hc1]; positivity
    have hBL : 0 ≤ B * Real.log N := mul_nonneg hB hlog
    have hcondTaylor : 9 * c1 + B * Real.log N + 1 ≤ (d : ℝ) := by
      rw [hc1]
      nlinarith [hcond, hdX]
    obtain ⟨hrad, hpick⟩ := taylor_pick c1 (B * Real.log N) hc10 hBL d hcondTaylor
    have hrp : N ^ (-B) = Real.exp (-(B * Real.log N)) := by
      rw [Real.rpow_def_of_pos hN0]; congr 1; ring
    have hTay := band_smooth_taylor hh r d T N hT m M a ha0 hm hMT hrad
    have hTay' : |smBand h r T N m M a - tayBand h r d T N m M a| ≤ 2 * N ^ (-B) := by
      refine hTay.trans ?_
      have h1 : (16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ)) ^ d / (d.factorial : ℝ) * 2
          ≤ N ^ (-B) := by
        rw [hrp]; exact hpick
      calc 2 / T * ((16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ)) ^ d / (d.factorial : ℝ) * 2)
          ≤ 2 / T * N ^ (-B) := mul_le_mul_of_nonneg_left h1 (by positivity)
        _ ≤ 2 * N ^ (-B) := mul_le_mul_of_nonneg_right h2T hNB
    have hdiff : tayBand h r d T N m M a - tayFast h r d T N A a
        = ∑ k ∈ Finset.range d,
          (((Complex.I ^ k).re / (k.factorial : ℝ)) * (2 * Real.pi / (a : ℝ)) ^ k
              * ∫ t, t ^ k ∂(boxSpline h r))
            * (colSumP ((k : ℝ) - 2) T N m M a
                - colFastP ((k : ℝ) - 2) T N A (fastOrder N A) a) := by
      unfold tayBand tayFast
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro k _
      ring
    have hTinv : T⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hT
    have hfast : |tayBand h r d T N m M a - tayFast h r d T N A a|
        ≤ fastErrBandAt h r d S A T N (a : ℝ) := by
      rw [hdiff]
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      unfold fastErrBandAt
      apply Finset.sum_le_sum
      intro k hk
      have hk' : k < d := Finset.mem_range.1 hk
      have hkc : (k : ℝ) + 1 ≤ d := by exact_mod_cast hk'
      rw [abs_mul]
      have hcoef := coefK_abs_le_div hh r (a : ℝ) ha1 k
      let Sk : ℝ := max 0 ((k : ℝ) - 1)
      have hSk0 : 0 ≤ Sk := by dsimp [Sk]; positivity
      have hSkp : (k : ℝ) - 1 ≤ Sk := by dsimp [Sk]; exact le_max_right _ _
      have hSkp' : (k : ℝ) - 2 + 1 ≤ Sk := by nlinarith [hSkp]
      have hcol := column_fast_errorP_pick Sk ((k : ℝ) - 2) T hSk0
        (by linarith [Nat.cast_nonneg (α := ℝ) k]) hSkp'
        hT m M hm1 hm hMT N A hN1 hA hTl a
      have hfc := fastConstP_nonneg Sk ((k : ℝ) - 2) T hT0.le
      have hNA := Real.rpow_nonneg hN0.le (-A)
      have hc0 : 0 ≤ (2 * Real.pi * ((r : ℝ) * h) / (a : ℝ)) ^ k /
          (k.factorial : ℝ) := by positivity
      refine mul_le_mul hcoef ?_ (abs_nonneg _) hc0
      refine hcol.trans ?_
      calc T⁻¹ * (fastConstP Sk ((k : ℝ) - 2) T * N ^ (-A))
          ≤ 1 * (fastConstP Sk ((k : ℝ) - 2) T * N ^ (-A)) :=
            mul_le_mul_of_nonneg_right hTinv (mul_nonneg hfc hNA)
        _ = _ := one_mul _
    have hfastExp :=
      fastErrBandAt_exp_le h hh r d S A T N (a : ℝ) hT hN0 ha0
    have hscale : 16 * Real.pi * ((r : ℝ) * h) * T / (a : ℝ)
        ≤ 8 * (r : ℝ) * X0 := by
      have he : 16 * Real.pi * ((r : ℝ) * h) * T / (a : ℝ) = c1 := by
        rw [hc1]; ring
      rw [he]; exact hcond
    have hcoef0 : 0 ≤ fastGrowthConstant * N ^ (-A) :=
      mul_nonneg fastGrowthConstant_nonneg (Real.rpow_nonneg hN0.le _)
    have hfastBound :
        |tayBand h r d T N m M a - tayFast h r d T N A a|
          ≤ fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0) := by
      calc
        |tayBand h r d T N m M a - tayFast h r d T N A a|
            ≤ fastErrBandAt h r d S A T N (a : ℝ) := hfast
        _ ≤ fastGrowthConstant * N ^ (-A) *
              Real.exp (16 * Real.pi * ((r : ℝ) * h) * T / (a : ℝ)) := hfastExp
        _ ≤ fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0) :=
          mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hscale) hcoef0
    have := abs_sub_le (smBand h r T N m M a) (tayBand h r d T N m M a)
      (tayFast h r d T N A a)
    linarith
  · have hev : evalBandLocal h r d B A X0 T N a = 0 := by
      unfold evalBandLocal
      rw [if_neg hcond]
    rw [hev, sub_zero]
    push Not at hcond
    -- the smoothing factor is tiny on the whole band
    have hc1big : 8 * (r : ℝ) * X0 < 16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ) :=
      hcond
    have hx : X0 < 2 * Real.pi * T * h / (a : ℝ) := by
      have e : 16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ)
          = 8 * (r : ℝ) * (2 * Real.pi * T * h / (a : ℝ)) := by
        field_simp; ring
      rw [e] at hc1big
      have := lt_of_mul_lt_mul_left (by linarith : 8 * (r : ℝ) * X0
          < 8 * (r : ℝ) * (2 * Real.pi * T * h / (a : ℝ))) (by positivity)
      exact this
    have hpt : ∀ n ∈ Ioc m M,
        |partWeight T (n : ℝ) *
          (cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ r
            * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))))|
          ≤ partWeight T (n : ℝ) * N ^ (-B) := by
      intro n hn
      have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
      have hw0 := partWeight_nonneg' T (n : ℝ) hT0 hn0
      by_cases hnT : (n : ℝ) ≤ T
      · rw [partWeight_zero_of_le T hT0 _ hnT]
        simp
      · push Not at hnT
        have hch : X0 ≤ 2 * Real.pi * ((n : ℝ) / (a : ℝ)) * h := by
          have : 2 * Real.pi * T * h / (a : ℝ) ≤ 2 * Real.pi * ((n : ℝ) / (a : ℝ)) * h := by
            rw [show 2 * Real.pi * ((n : ℝ) / (a : ℝ)) * h = 2 * Real.pi * (n : ℝ) * h / (a : ℝ)
              by ring]
            apply div_le_div_of_nonneg_right _ ha0.le
            have h2pi : 0 < 2 * Real.pi := mul_pos (by norm_num) hpi
            have htn : 2 * Real.pi * T < 2 * Real.pi * (n : ℝ) :=
                mul_lt_mul_of_pos_left hnT h2pi
            have htnh : 2 * Real.pi * T * h < 2 * Real.pi * (n : ℝ) * h :=
                mul_lt_mul_of_pos_right htn hh
            linarith
          linarith
        have hs := sigma_pow_small (c := 2 * Real.pi * ((n : ℝ) / (a : ℝ))) r hh hX0 hch hN0 hXr
        rw [abs_mul, abs_of_nonneg hw0, abs_mul]
        have hcosle := Real.abs_cos_le_one (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))
        calc partWeight T (n : ℝ) * (|cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ r|
              * |Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))|)
            ≤ partWeight T (n : ℝ) * (N ^ (-B) * 1) :=
              mul_le_mul_of_nonneg_left (mul_le_mul hs hcosle (abs_nonneg _) hNB) hw0
          _ = partWeight T (n : ℝ) * N ^ (-B) := by rw [mul_one]
    have hsm : |smBand h r T N m M a| ≤ 2 / T * N ^ (-B) := by
      unfold smBand
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      refine (Finset.sum_le_sum hpt).trans ?_
      rw [← Finset.sum_mul]
      exact mul_le_mul_of_nonneg_right (partWeight_sum_le T hT m M hm hMT) hNB
    calc |smBand h r T N m M a| ≤ 2 / T * N ^ (-B) := hsm
      _ ≤ 2 * N ^ (-B) := mul_le_mul_of_nonneg_right h2T hNB
      _ ≤ 2 * N ^ (-B) +
            fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0) := by
          have hlocal0 : 0 ≤ fastGrowthConstant * N ^ (-A) *
              Real.exp (8 * (r : ℝ) * X0) :=
            mul_nonneg (mul_nonneg fastGrowthConstant_nonneg (Real.rpow_nonneg hN0.le _))
              (Real.exp_pos _).le
          linarith


set_option maxHeartbeats 0
/-- Power-sized form of the local-cutoff error.  The sole extra hypothesis
turns the bounded local exponential into a fixed power of N. -/
theorem band_eval_error_local_power {h : ℝ} (hh : 0 < h) (r d : ℕ) (hr : 1 ≤ r)
    (S A B T N X0 κ : ℝ) (hT : 1 ≤ T) (m M a : ℕ) (ha : 1 ≤ a)
    (hm1 : 1 ≤ m) (hm : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ))
    (hN1 : 1 ≤ N) (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hTl : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ T)
    (hS0 : 0 ≤ S) (hSd : (d : ℝ) ≤ S)
    (hX0 : 0 < X0) (hXr : N ^ B ≤ X0 ^ r)
    (hdX : 72 * (r : ℝ) * X0 + B * Real.log N + 1 ≤ (d : ℝ))
    (hscale : 8 * (r : ℝ) * X0 ≤ κ * Real.log N) :
    |smBand h r T N m M a - evalBandLocal h r d B A X0 T N a|
      ≤ 2 * N ^ (-B) + fastGrowthConstant * N ^ (κ - A) := by
  have hN0 : 0 < N := by linarith
  have hlocal := band_eval_error_local hh r d hr S A B T N X0 hT m M a ha
    hm1 hm hMT hN1 hA hB hTl hS0 hSd hX0 hXr hdX
  have hExp : Real.exp (8 * (r : ℝ) * X0) ≤ N ^ κ := by
    calc
      Real.exp (8 * (r : ℝ) * X0) ≤ Real.exp (κ * Real.log N) :=
        Real.exp_le_exp.mpr hscale
      _ = N ^ κ := by
        rw [Real.rpow_def_of_pos hN0]
        congr 1
        ring
  have hpow :
      N ^ (-A) * Real.exp (8 * (r : ℝ) * X0) ≤ N ^ (κ - A) := by
    calc
      N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)
          ≤ N ^ (-A) * N ^ κ :=
        mul_le_mul_of_nonneg_left hExp (Real.rpow_nonneg hN0.le _)
      _ = N ^ (-A + κ) := by
        rw [← Real.rpow_add hN0]
      _ = N ^ (κ - A) := by
        congr 1
        ring
  have hfast :
      fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)
        ≤ fastGrowthConstant * N ^ (κ - A) :=
    calc
      fastGrowthConstant * N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)
          = fastGrowthConstant *
              (N ^ (-A) * Real.exp (8 * (r : ℝ) * X0)) := by ring
      _ ≤ fastGrowthConstant * N ^ (κ - A) :=
        mul_le_mul_of_nonneg_left hpow fastGrowthConstant_nonneg
  exact hlocal.trans (add_le_add_left hfast (2 * N ^ (-B)))

set_option maxHeartbeats 200000

/-- A concrete logarithmic cutoff for the local smoothing split.
For N with log N ≥ 12, take
r = ceil(2 log N), X0 = 3, B = 2, kappa = 50, A = 52, and
d = ceil(434 log N + 217).  These choices simultaneously ensure
N^B ≤ X0^r, 8 r X0 ≤ kappa log N, and the Taylor-degree condition. -/
noncomputable def smoothBandLocalOrder (N : ℝ) : ℕ :=
  ⌈2 * Real.log N⌉₊

/-- A degree large enough for both the Taylor-drop and fast-column bounds
at the concrete logarithmic parameter choice. -/
noncomputable def smoothBandLocalDegree (N : ℝ) : ℕ :=
  ⌈434 * Real.log N + 217⌉₊

theorem smoothBandLocalParameters (N : ℝ) (hN : 1 ≤ N)
    (hlog : 12 ≤ Real.log N) :
    N ^ 2 ≤ (3 : ℝ) ^ smoothBandLocalOrder N ∧
      8 * (smoothBandLocalOrder N : ℝ) * 3 ≤ 50 * Real.log N ∧
      72 * (smoothBandLocalOrder N : ℝ) * 3 +
          2 * Real.log N + 1 ≤ (smoothBandLocalDegree N : ℝ) := by
  have hN0 : 0 < N := by linarith
  have hlog0 : 0 ≤ Real.log N := by linarith
  have hrLower :
      2 * Real.log N ≤ (smoothBandLocalOrder N : ℝ) := by
    unfold smoothBandLocalOrder
    exact Nat.le_ceil _
  have hrUpper :
      (smoothBandLocalOrder N : ℝ) ≤ 2 * Real.log N + 1 := by
    have hc := Nat.ceil_lt_add_one (show 0 ≤ 2 * Real.log N by positivity)
    simpa [smoothBandLocalOrder] using hc.le
  have hdLower :
      434 * Real.log N + 217 ≤ (smoothBandLocalDegree N : ℝ) := by
    unfold smoothBandLocalDegree
    exact Nat.le_ceil _
  have hlog3 : 1 ≤ Real.log 3 := by
    exact (Real.le_log_iff_exp_le (by norm_num : 0 < (3 : ℝ))).2
      Real.exp_one_lt_three.le
  have hNpow : N ^ 2 = Real.exp (2 * Real.log N) := by
    rw [← Real.rpow_natCast, Real.rpow_def_of_pos hN0]
    congr 1
    ring
  have h3pow :
      (3 : ℝ) ^ smoothBandLocalOrder N =
        Real.exp ((smoothBandLocalOrder N : ℝ) * Real.log 3) := by
    rw [← Real.rpow_natCast, Real.rpow_def_of_pos (by norm_num : 0 < (3 : ℝ))]
    congr 1
    ring
  have hlogexp :
      2 * Real.log N ≤ (smoothBandLocalOrder N : ℝ) * Real.log 3 := by
    have h1 : 2 * Real.log N ≤
        (2 * Real.log N) * Real.log 3 := by
      nlinarith [mul_nonneg hlog0 (sub_nonneg.mpr hlog3)]
    have h2 :
        (2 * Real.log N) * Real.log 3 ≤
          (smoothBandLocalOrder N : ℝ) * Real.log 3 :=
      mul_le_mul_of_nonneg_right hrLower (by positivity)
    linarith
  refine ⟨?_, ?_, ?_⟩
  · calc
      N ^ 2 = Real.exp (2 * Real.log N) := hNpow
      _ ≤ Real.exp ((smoothBandLocalOrder N : ℝ) * Real.log 3) :=
        Real.exp_le_exp.mpr hlogexp
      _ = (3 : ℝ) ^ smoothBandLocalOrder N := h3pow.symm
  · nlinarith [hrUpper, hlog]
  · nlinarith [hrUpper, hdLower]


end ThreeTen
end DirichletDivisor
