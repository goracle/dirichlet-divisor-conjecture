module

public import DirichletDivisor.FrequencyLocalized.CubicTableFFTMachine
public import DirichletDivisor.FrequencyLocalized.CubicTableInputFx

@[expose] public section

set_option linter.style.whitespace false

/-!
# A fixed-point table row against the exact row (WP R5, row layer)

This file closes the accuracy side of the table fill.  For a polynomial phase with integer
coefficients over a common denominator `b`:

* `twiddleWord` is the fixed-point word for the twiddle diagonal entry
  `cexp(-2πi r / 2^n)` (or `1`), built from the certified `ratUnitPhaseFx`;
  `twiddleWord_error` bounds it by `ε = thetaRationalPhaseError q P` at scale `q + 2`;
* `cubicTableRowFx_error` bounds the fixed-point FFT of the fixed-point input vector
  `phaseInputFx` against the exact table row `polyExpSum N l (C(m₁/2^T) X + Q)`:

  `(2^{-(q+2)} + ε W) ∑_{i<n} (2+ε)^i  +  2^n · N^l ε`,

  with `n = 2T+1` factors and `W ≥ 2^n ‖input‖`.  The first term is the FFT's own error
  (`fft_fixed_point_error`); the second is the input error `N^l ε` of `phaseInputFx_error`
  amplified by the sup-norm growth `2^n` of the exact FFT.

Bit costs are not counted here.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-! ### Twiddle words -/

/-- The fixed-point word for the diagonal entry of `twiddleMatrix T n` at index `i`. -/
noncomputable def twiddleWord (q P T n : ℕ) (i : ZMod (2 ^ T)) : GFx :=
  if 2 ^ (n - 1) ≤ i.val % 2 ^ n then
    ratUnitPhaseFx q P (-((i.val % 2 ^ n - 2 ^ (n - 1) : ℕ) : ℤ)) ((2 ^ n : ℕ) : ℤ)
  else ⟨2 ^ (q + 2), 0⟩

theorem val_one_word (q : ℕ) : GFx.val (q + 2) (⟨2 ^ (q + 2), 0⟩ : GFx) = 1 := by
  apply Complex.ext <;> simp [GFx.val]

theorem twiddleWord_error (q P T n : ℕ) (i : ZMod (2 ^ T)) (hq : 5 ≤ q) (hP : 10 ≤ P) :
    ‖GFx.val (q + 2) (twiddleWord q P T n i) - TauCeti.twiddleMatrix T n i i‖ ≤
      thetaRationalPhaseError q P := by
  unfold twiddleWord
  rw [TauCeti.twiddleMatrix_eq_diagonal, Matrix.diagonal_apply_eq]
  by_cases h : 2 ^ (n - 1) ≤ i.val % 2 ^ n
  · simp only [if_pos h]
    have hb : (0 : ℤ) < ((2 ^ n : ℕ) : ℤ) := by positivity
    have h1 := ratUnitPhaseFx_error q P
      (-((i.val % 2 ^ n - 2 ^ (n - 1) : ℕ) : ℤ)) ((2 ^ n : ℕ) : ℤ) hb hq hP
    have e : Complex.exp (-(2 * (Real.pi : ℂ) * Complex.I *
          ((i.val % 2 ^ n - 2 ^ (n - 1) : ℕ) : ℂ) / ((2 ^ n : ℕ) : ℂ))) =
        unitPhase ((((-((i.val % 2 ^ n - 2 ^ (n - 1) : ℕ) : ℤ) : ℤ) : ℝ)) /
          ((((2 ^ n : ℕ) : ℤ) : ℝ))) := by
      unfold unitPhase
      congr 1
      push_cast
      ring
    rw [e]
    unfold thetaRationalPhaseError
    exact h1
  · simp only [if_neg h]
    rw [val_one_word, sub_self, norm_zero]
    exact thetaRationalPhaseError_nonneg q P

/-! ### Linearity and growth of the exact factor product -/

theorem applyFactors_sub {ι : Type*} [Fintype ι] (L : List (Matrix ι ι ℂ)) (u w : ι → ℂ) :
    applyFactors L u - applyFactors L w = applyFactors L (u - w) := by
  induction L with
  | nil => simp [applyFactors]
  | cons A L ih =>
    simp only [applyFactors]
    rw [← Matrix.mulVec_sub, ih]

theorem norm_applyFactors_le {ι : Type*} [Fintype ι] (L : List (Matrix ι ι ℂ))
    (hL : ∀ A ∈ L, ∀ v : ι → ℂ, ‖A.mulVec v‖ ≤ 2 * ‖v‖) (v : ι → ℂ) :
    ‖applyFactors L v‖ ≤ 2 ^ L.length * ‖v‖ := by
  induction L with
  | nil => simp [applyFactors]
  | cons A L ih =>
    have ih' := ih (fun B hB => hL B (List.mem_cons.mpr (Or.inr hB)))
    simp only [applyFactors, List.length_cons]
    calc ‖A.mulVec (applyFactors L v)‖ ≤ 2 * ‖applyFactors L v‖ :=
          hL A (List.mem_cons.mpr (Or.inl rfl)) _
      _ ≤ 2 * (2 ^ L.length * ‖v‖) := mul_le_mul_of_nonneg_left ih' (by norm_num)
      _ = 2 ^ (L.length + 1) * ‖v‖ := by ring

/-! ### The phase polynomial -/

/-- The real polynomial `∑ (aᵢ / b) Xⁱ` whose value at a natural `k` is `polyPhaseReal`. -/
noncomputable def polyPhasePoly (a : ℕ → ℤ) (d : ℕ) (b : ℤ) : Polynomial ℝ :=
  ∑ i ∈ Finset.range (d + 1), Polynomial.C ((a i : ℝ) / (b : ℝ)) * Polynomial.X ^ i

theorem polyPhasePoly_eval (a : ℕ → ℤ) (d : ℕ) (b : ℤ) (k : ℕ) :
    (polyPhasePoly a d b).eval (k : ℝ) = polyPhaseReal a d b k := by
  unfold polyPhasePoly polyPhaseReal polyPhaseNumer
  first
    | rw [Polynomial.eval_finsetSum]
    | rw [Polynomial.eval_finset_sum]
    | simp only [← Polynomial.coe_evalRingHom, map_sum]
  simp only [Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_pow, Polynomial.eval_X]
  push_cast
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

/-! ### The row theorem -/

/-- **A fixed-point table row against the exact row.**  The computed word vector
`fxEvalMX … (phaseInputFx …)` of the fixed-point FFT, read at the frequency index `-m₁`, is
within the stated bound of `polyExpSum N l (C (m₁/2^T) X + Q)`, `Q = polyPhasePoly a d b`. -/
theorem cubicTableRowFx_error (q P l N T : ℕ) (a : ℕ → ℤ) (d : ℕ) (b : ℤ) (hb : 0 < b)
    (hq : 5 ≤ q) (hP : 10 ≤ P) (hNR : N ≤ 2 ^ T) (m₁ : ℤ) (W : ℝ)
    (hW : 2 ^ (fftFactors T).length *
      ‖gfxEv (q + 2) (phaseInputFx q P l N (2 ^ T) a d b)‖ ≤ W) :
    ‖gfxEv (q + 2) (fxEvalMX (fftMachinePairs T (q + 2) (twiddleWord q P T))
          (phaseInputFx q P l N (2 ^ T) a d b)) (-(m₁ : ZMod (2 ^ T))) -
        polyExpSum N l
          (Polynomial.C ((m₁ : ℝ) / ((2 ^ T : ℕ) : ℝ)) * Polynomial.X +
            polyPhasePoly a d b)‖ ≤
      (1 / 2 ^ (q + 2) + thetaRationalPhaseError q P * W) *
          ∑ i ∈ Finset.range (fftFactors T).length, (2 + thetaRationalPhaseError q P) ^ i +
        2 ^ (fftFactors T).length * ((N : ℝ) ^ l * thetaRationalPhaseError q P) := by
  set ε := thetaRationalPhaseError q P with hε
  have hε0 : 0 ≤ ε := thetaRationalPhaseError_nonneg q P
  set x0 := phaseInputFx q P l N (2 ^ T) a d b with hx0
  set R := phaseRowInput (2 ^ T) N l (polyPhaseReal a d b) with hR
  have hF := fft_fixed_point_error T (q + 2) (twiddleWord q P T) ε W hε0
    (fun n _ _ i => twiddleWord_error q P T n i hq hP) x0 hW
  have hrow := polyExpSum_row_eq_applyFactors_gen T N l hNR m₁ (polyPhasePoly a d b)
  have hg : (fun k : ℕ => (polyPhasePoly a d b).eval (k : ℝ)) = polyPhaseReal a d b :=
    funext fun k => polyPhasePoly_eval a d b k
  rw [hg] at hrow
  rw [hrow]
  have hlenL : (TauCeti.cooleyTukeyFactors T).length = (fftFactors T).length := by
    rw [← fftFactors_map, List.length_map]
  -- input error in sup norm
  have hin : ‖gfxEv (q + 2) x0 - R‖ ≤ (N : ℝ) ^ l * ε := by
    rw [pi_norm_le_iff_of_nonneg (by positivity)]
    intro j
    rw [Pi.sub_apply]
    exact phaseInputFx_error q P l N (2 ^ T) a d b hb hq hP j
  -- growth of the exact FFT
  have hgrow : ‖applyFactors (TauCeti.cooleyTukeyFactors T) (gfxEv (q + 2) x0) -
      applyFactors (TauCeti.cooleyTukeyFactors T) R‖ ≤
        2 ^ (fftFactors T).length * ((N : ℝ) ^ l * ε) := by
    rw [applyFactors_sub]
    refine le_trans (norm_applyFactors_le _ (norm_mulVec_factor_le T) _) ?_
    rw [hlenL]
    exact mul_le_mul_of_nonneg_left hin (by positivity)
  have hcomp : ‖gfxEv (q + 2) (fxEvalMX (fftMachinePairs T (q + 2) (twiddleWord q P T)) x0)
        (-(m₁ : ZMod (2 ^ T))) -
      applyFactors (TauCeti.cooleyTukeyFactors T) R (-(m₁ : ZMod (2 ^ T)))‖ ≤
      ‖gfxEv (q + 2) (fxEvalMX (fftMachinePairs T (q + 2) (twiddleWord q P T)) x0) -
        applyFactors (TauCeti.cooleyTukeyFactors T) R‖ := by
    have := norm_le_pi_norm
      (gfxEv (q + 2) (fxEvalMX (fftMachinePairs T (q + 2) (twiddleWord q P T)) x0) -
        applyFactors (TauCeti.cooleyTukeyFactors T) R) (-(m₁ : ZMod (2 ^ T)))
    simpa only [Pi.sub_apply] using this
  calc _ ≤ ‖gfxEv (q + 2) (fxEvalMX (fftMachinePairs T (q + 2) (twiddleWord q P T)) x0) -
          applyFactors (TauCeti.cooleyTukeyFactors T) R‖ := hcomp
    _ ≤ ‖gfxEv (q + 2) (fxEvalMX (fftMachinePairs T (q + 2) (twiddleWord q P T)) x0) -
            applyFactors (TauCeti.cooleyTukeyFactors T) (gfxEv (q + 2) x0)‖ +
        ‖applyFactors (TauCeti.cooleyTukeyFactors T) (gfxEv (q + 2) x0) -
            applyFactors (TauCeti.cooleyTukeyFactors T) R‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ _ := add_le_add hF hgrow

end ThreeTen
end DirichletDivisor
