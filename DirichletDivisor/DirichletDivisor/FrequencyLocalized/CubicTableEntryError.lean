module

public import DirichletDivisor.FrequencyLocalized.CubicTableQueryError
public import DirichletDivisor.FrequencyLocalized.CubicTableRowFx

@[expose] public section

set_option linter.style.whitespace false

/-!
# Fixed-point table entries feed the interpolated query (WP C8)

`cubicTableRowFx_error` bounds one fixed-point FFT row against the exact moment row, but it
carries a hypothesis `2^n ‖input‖ ≤ W`.  Here:

* `phaseInputFx_norm_le`: `‖input‖ ≤ N^l (1 + E)`, `E = thetaRationalPhaseError q P`, so
  `W = 2^n · 2 N^l` always works once `E ≤ 1` (`cubicTableRowFx_error_simple`);
* `rowErrBound_le`: with `n` the number of FFT factors and `N ≥ 1`,
  `rowErrBound ≤ N^l (n 3^n / 2^(q+2) + (2n+1) 6^n E)`;
* `cubicTable_query_fx_error`: the full query built from fixed-point rows (moment indices
  `l, …, l + 3D - 1`) is within `2 N^(l+3D) K + 2 N^(l+1) 2^{-D}` of the exact off-grid sum.

So the entire table error is governed by `E` and `2^{-q}`, i.e. by the precision `q, P`.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

theorem phaseRowInput_norm_le (R N l : ℕ) (g : ℕ → ℝ) (j : ZMod R) :
    ‖phaseRowInput R N l g j‖ ≤ (N : ℝ) ^ l := by
  unfold phaseRowInput
  by_cases hj : j.val < N
  · rw [if_pos hj, norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs,
      abs_of_nonneg (Nat.cast_nonneg _), unitPhase_norm, mul_one]
    have h : (j.val : ℝ) ≤ N := by exact_mod_cast hj.le
    exact pow_le_pow_left₀ (Nat.cast_nonneg _) h l
  · rw [if_neg hj, norm_zero]
    positivity

theorem phaseInputFx_norm_le (q P l N T : ℕ) (a : ℕ → ℤ) (d : ℕ) (b : ℤ) (hb : 0 < b)
    (hq : 5 ≤ q) (hP : 10 ≤ P) :
    ‖gfxEv (q + 2) (phaseInputFx q P l N (2 ^ T) a d b)‖ ≤
      (N : ℝ) ^ l * (1 + thetaRationalPhaseError q P) := by
  have hE := thetaRationalPhaseError_nonneg q P
  rw [pi_norm_le_iff_of_nonneg (by positivity)]
  intro j
  show ‖GFx.val (q + 2) (phaseInputFx q P l N (2 ^ T) a d b j)‖ ≤ _
  have h1 := phaseInputFx_error q P l N (2 ^ T) a d b hb hq hP j
  have h2 := phaseRowInput_norm_le (2 ^ T) N l (polyPhaseReal a d b) j
  have h3 := norm_add_le (GFx.val (q + 2) (phaseInputFx q P l N (2 ^ T) a d b j) -
      phaseRowInput (2 ^ T) N l (polyPhaseReal a d b) j)
    (phaseRowInput (2 ^ T) N l (polyPhaseReal a d b) j)
  rw [sub_add_cancel] at h3
  nlinarith [h1, h2, h3]

/-- The explicit row error with `W = 2^n · 2 N^l` and the geometric sum bounded by `n 3^n`. -/
noncomputable def rowErrBound (q P l N n : ℕ) : ℝ :=
  (1 / 2 ^ (q + 2) + thetaRationalPhaseError q P * (2 ^ n * (2 * (N : ℝ) ^ l))) *
      ((n : ℝ) * 3 ^ n) +
    2 ^ n * ((N : ℝ) ^ l * thetaRationalPhaseError q P)

theorem cubicTableRowFx_error_simple (q P l N T : ℕ) (a : ℕ → ℤ) (d : ℕ) (b : ℤ) (hb : 0 < b)
    (hq : 5 ≤ q) (hP : 10 ≤ P) (hNR : N ≤ 2 ^ T) (m₁ : ℤ)
    (hE : thetaRationalPhaseError q P ≤ 1) :
    ‖gfxEv (q + 2) (fxEvalMX (fftMachinePairs T (q + 2) (twiddleWord q P T))
          (phaseInputFx q P l N (2 ^ T) a d b)) (-(m₁ : ZMod (2 ^ T))) -
        polyExpSum N l
          (Polynomial.C ((m₁ : ℝ) / ((2 ^ T : ℕ) : ℝ)) * Polynomial.X +
            polyPhasePoly a d b)‖ ≤
      rowErrBound q P l N (fftFactors T).length := by
  have hE0 := thetaRationalPhaseError_nonneg q P
  have hW : 2 ^ (fftFactors T).length *
      ‖gfxEv (q + 2) (phaseInputFx q P l N (2 ^ T) a d b)‖ ≤
        2 ^ (fftFactors T).length * (2 * (N : ℝ) ^ l) := by
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    have h := phaseInputFx_norm_le q P l N T a d b hb hq hP
    have hNl : 0 ≤ (N : ℝ) ^ l := by positivity
    nlinarith [h, hNl, hE]
  have h := cubicTableRowFx_error q P l N T a d b hb hq hP hNR m₁
    (2 ^ (fftFactors T).length * (2 * (N : ℝ) ^ l)) hW
  refine h.trans ?_
  have hsum : ∑ i ∈ Finset.range (fftFactors T).length,
      (2 + thetaRationalPhaseError q P) ^ i ≤ ((fftFactors T).length : ℝ) * 3 ^ (fftFactors T).length := by
    calc ∑ i ∈ Finset.range (fftFactors T).length, (2 + thetaRationalPhaseError q P) ^ i
        ≤ ∑ i ∈ Finset.range (fftFactors T).length, (3 : ℝ) ^ (fftFactors T).length :=
          Finset.sum_le_sum fun i hi =>
            (pow_le_pow_left₀ (by positivity) (by linarith) i).trans
              (pow_le_pow_right₀ (by norm_num) (Finset.mem_range.1 hi).le)
      _ = ((fftFactors T).length : ℝ) * 3 ^ (fftFactors T).length := by simp
  unfold rowErrBound
  refine add_le_add (mul_le_mul_of_nonneg_left hsum (by positivity)) le_rfl

theorem rowErrBound_le (q P l N n : ℕ) (hN : 1 ≤ N) (hE : thetaRationalPhaseError q P ≤ 1) :
    rowErrBound q P l N n ≤
      (N : ℝ) ^ l * ((n : ℝ) * 3 ^ n / 2 ^ (q + 2) +
        (2 * (n : ℝ) + 1) * 6 ^ n * thetaRationalPhaseError q P) := by
  have hE0 := thetaRationalPhaseError_nonneg q P
  set E := thetaRationalPhaseError q P with hEdef
  have hN' : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  have hA : (1 : ℝ) ≤ (N : ℝ) ^ l := by
    first
      | exact one_le_pow₀ hN'
      | exact one_le_pow_of_one_le' hN' l
      | exact one_le_pow_of_one_le hN' l
  set A := (N : ℝ) ^ l with hAdef
  have h6 : (6 : ℝ) ^ n = 2 ^ n * 3 ^ n := by
    rw [← mul_pow]
    norm_num
  have ht : (1 : ℝ) ≤ 3 ^ n := one_le_pow₀ (by norm_num)
  have hc : (0 : ℝ) ≤ 2 ^ n := by positivity
  have hu : (0 : ℝ) ≤ 1 / 2 ^ (q + 2) := by positivity
  have hn0 : (0 : ℝ) ≤ (n : ℝ) := Nat.cast_nonneg n
  have hdiv : (n : ℝ) * 3 ^ n / 2 ^ (q + 2) = (n : ℝ) * 3 ^ n * (1 / 2 ^ (q + 2)) := by ring
  have ha : 0 ≤ (1 / 2 ^ (q + 2)) * ((n : ℝ) * 3 ^ n) * (A - 1) := by
    have : 0 ≤ A - 1 := by linarith
    positivity
  have hb : 0 ≤ A * 2 ^ n * E * (3 ^ n - 1) := by
    have : 0 ≤ (3 : ℝ) ^ n - 1 := by linarith
    positivity
  unfold rowErrBound
  rw [hdiv, h6]
  nlinarith [ha, hb]

theorem cubicTable_query_fx_error (q P l N T D : ℕ) (hN : 1 ≤ N) (hNR : N ≤ 2 ^ T)
    (a : ℕ → ℤ) (d : ℕ) (b : ℤ) (hb : 0 < b) (hq : 5 ≤ q) (hP : 10 ≤ P)
    (hE : thetaRationalPhaseError q P ≤ 1) (m₁ : ℤ)
    (s δ₁ δ₂ δ₃ : ℝ) (hs : 3 * Real.pi * s ≤ 1 / 2)
    (h1 : |δ₁| * (N : ℝ) ≤ s / 2) (h2 : |δ₂| * (N : ℝ) ^ 2 ≤ s / 2)
    (h3 : |δ₃| * (N : ℝ) ^ 3 ≤ s / 2) :
    ‖cubicQueryApprox D δ₁ δ₂ δ₃
          (fun r => gfxEv (q + 2) (fxEvalMX (fftMachinePairs T (q + 2) (twiddleWord q P T))
            (phaseInputFx q P (l + r) N (2 ^ T) a d b)) (-(m₁ : ZMod (2 ^ T)))) -
        polyExpSum N l
          ((Polynomial.C ((m₁ : ℝ) / ((2 ^ T : ℕ) : ℝ)) * Polynomial.X +
            polyPhasePoly a d b) + cubicOffsetPoly δ₁ δ₂ δ₃)‖ ≤
      2 * ((N : ℝ) ^ (l + 3 * D) *
          (((fftFactors T).length : ℝ) * 3 ^ (fftFactors T).length / 2 ^ (q + 2) +
            (2 * ((fftFactors T).length : ℝ) + 1) * 6 ^ (fftFactors T).length *
              thetaRationalPhaseError q P)) +
        2 * (N : ℝ) ^ (l + 1) * (1 / 2) ^ D := by
  have hE0 := thetaRationalPhaseError_nonneg q P
  have hN' : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  set n := (fftFactors T).length with hn
  set K : ℝ := (n : ℝ) * 3 ^ n / 2 ^ (q + 2) +
    (2 * (n : ℝ) + 1) * 6 ^ n * thetaRationalPhaseError q P with hK
  have hK0 : 0 ≤ K := by rw [hK]; positivity
  refine cubicQuery_total_error N l D hN _ s δ₁ δ₂ δ₃ hs h1 h2 h3 _
    ((N : ℝ) ^ (l + 3 * D) * K) (by positivity) ?_
  intro r hr
  have hrow := cubicTableRowFx_error_simple q P (l + r) N T a d b hb hq hP hNR m₁ hE
  have hb2 := rowErrBound_le q P (l + r) N n hN hE
  have hmono : (N : ℝ) ^ (l + r) ≤ (N : ℝ) ^ (l + 3 * D) :=
    pow_le_pow_right₀ hN' (by omega)
  refine hrow.trans (hb2.trans ?_)
  exact mul_le_mul_of_nonneg_right hmono hK0

end ThreeTen
end DirichletDivisor
