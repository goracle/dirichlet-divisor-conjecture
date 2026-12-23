module

public import DirichletDivisor.FrequencyLocalized.CubicTableFFTError
public import DirichletDivisor.FrequencyLocalized.FixedPointArith

@[expose] public section

set_option linter.style.whitespace false

/-!
# The fixed-point FFT machine and its error (WP R5, FFT layer, part 2)

`CubicTableFFTError` bounds error accumulation for an abstract machine whose steps meet
`‖f u - A u‖ ≤ δ + ε ‖u‖`.  Here the machine is concrete, on vectors of fixed-point words
`ZMod (2^T) → GFx` at scale `2^{-p}`:

* **butterflies and bit reversal** are exact integer-coefficient combinations of words
  (`intMulStep`; at most two terms per output for a butterfly, one for the permutation), so they
  add no rounding error;
* **twiddles** multiply each word by a fixed-point approximation `w n i` of the diagonal entry of
  `twiddleMatrix T n`, with the rounded product `GFx.mulR`; the error is `2^{-p}` (rounding,
  `GFx.mulR_error`) plus `ε ‖u‖` (root approximation), where
  `‖val p (w n i) - twiddleMatrix T n i i‖ ≤ ε`.

`fft_fixed_point_error` gives the end-to-end bound
`(2^{-p} + ε W) ∑_{i<n} (2+ε)^i`, `n = 2T+1`, `W ≥ 2^n ‖input‖`.  The twiddle words `w n i`
can be taken from `ratUnitPhaseFx` (with `ε = thetaRationalPhaseError`).  Bit costs are not
counted here.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-! ### Error accumulation with a representation map -/

section Abstract

variable {X E : Type*} [NormedAddCommGroup E]

/-- Machine evaluation on states `X` (rightmost step first). -/
def fxEvalMX : List ((X → X) × (E → E)) → X → X
  | [], x => x
  | p :: ps, x => p.1 (fxEvalMX ps x)

/-- Exact evaluation (rightmost step first). -/
def fxEvalEX : List ((X → X) × (E → E)) → E → E
  | [], v => v
  | p :: ps, v => p.2 (fxEvalEX ps v)

theorem fxEvalEX_norm_le (L : ℝ) (hL0 : 0 ≤ L) (ps : List ((X → X) × (E → E)))
    (hL : ∀ p ∈ ps, ∀ u, ‖p.2 u‖ ≤ L * ‖u‖) (v : E) :
    ‖fxEvalEX ps v‖ ≤ L ^ ps.length * ‖v‖ := by
  induction ps with
  | nil => simp [fxEvalEX]
  | cons p ps ih =>
    have ih' := ih (fun q hq => hL q (List.mem_cons.mpr (Or.inr hq)))
    simp only [fxEvalEX, List.length_cons]
    calc ‖p.2 (fxEvalEX ps v)‖ ≤ L * ‖fxEvalEX ps v‖ :=
          hL p (List.mem_cons.mpr (Or.inl rfl)) _
      _ ≤ L * (L ^ ps.length * ‖v‖) := mul_le_mul_of_nonneg_left ih' hL0
      _ = L ^ (ps.length + 1) * ‖v‖ := by ring

/-- **Error accumulation, machine states mapped into `E` by `ev`.** -/
theorem fxEvalMX_error (ev : X → E) (δ ε L W : ℝ) (hδ : 0 ≤ δ) (hε : 0 ≤ ε) (hL1 : 1 ≤ L)
    (x0 : X) (ps : List ((X → X) × (E → E)))
    (hstep : ∀ p ∈ ps, ∀ x, ‖ev (p.1 x) - p.2 (ev x)‖ ≤ δ + ε * ‖ev x‖)
    (hbound : ∀ p ∈ ps, ∀ u, ‖p.2 u‖ ≤ L * ‖u‖)
    (hlip : ∀ p ∈ ps, ∀ u w, ‖p.2 u - p.2 w‖ ≤ L * ‖u - w‖)
    (hW : L ^ ps.length * ‖ev x0‖ ≤ W) :
    ‖ev (fxEvalMX ps x0) - fxEvalEX ps (ev x0)‖ ≤
      (δ + ε * W) * ∑ i ∈ Finset.range ps.length, (L + ε) ^ i := by
  have hL0 : 0 ≤ L := le_trans zero_le_one hL1
  induction ps with
  | nil => simp [fxEvalMX, fxEvalEX]
  | cons p ps ih =>
    have hmem : ∀ q ∈ ps, q ∈ p :: ps := fun q hq => List.mem_cons.mpr (Or.inr hq)
    have hp : p ∈ p :: ps := List.mem_cons.mpr (Or.inl rfl)
    have hW' : L ^ ps.length * ‖ev x0‖ ≤ W := by
      refine le_trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _)) hW
      simpa using pow_le_pow_right₀ hL1 (Nat.le_succ ps.length)
    have ih' := ih (fun q hq => hstep q (hmem q hq)) (fun q hq => hbound q (hmem q hq))
      (fun q hq => hlip q (hmem q hq)) hW'
    have hwW : ‖fxEvalEX ps (ev x0)‖ ≤ W :=
      le_trans (fxEvalEX_norm_le L hL0 ps (fun q hq => hbound q (hmem q hq)) _) hW'
    obtain ⟨x, hx⟩ : ∃ x, x = fxEvalMX ps x0 := ⟨_, rfl⟩
    obtain ⟨w, hw⟩ : ∃ w, w = fxEvalEX ps (ev x0) := ⟨_, rfl⟩
    rw [← hx, ← hw] at ih'
    rw [← hw] at hwW
    simp only [fxEvalMX, fxEvalEX, List.length_cons]
    rw [← hx, ← hw, geom_succ]
    have hLε : 0 ≤ L + ε := by linarith
    have hnorm : ‖ev x‖ ≤ W + ‖ev x - w‖ := by
      calc ‖ev x‖ = ‖(ev x - w) + w‖ := by rw [sub_add_cancel]
        _ ≤ ‖ev x - w‖ + ‖w‖ := norm_add_le _ _
        _ ≤ W + ‖ev x - w‖ := by linarith
    calc ‖ev (p.1 x) - p.2 w‖
        ≤ ‖ev (p.1 x) - p.2 (ev x)‖ + ‖p.2 (ev x) - p.2 w‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ (δ + ε * ‖ev x‖) + L * ‖ev x - w‖ :=
          add_le_add (hstep p hp x) (hlip p hp _ _)
      _ ≤ (δ + ε * (W + ‖ev x - w‖)) + L * ‖ev x - w‖ :=
          add_le_add (add_le_add le_rfl (mul_le_mul_of_nonneg_left hnorm hε)) le_rfl
      _ = (δ + ε * W) + (L + ε) * ‖ev x - w‖ := by ring
      _ ≤ (δ + ε * W) + (L + ε) *
            ((δ + ε * W) * ∑ i ∈ Finset.range ps.length, (L + ε) ^ i) :=
          add_le_add le_rfl (mul_le_mul_of_nonneg_left ih' hLε)
      _ = (δ + ε * W) * (1 + (L + ε) * ∑ i ∈ Finset.range ps.length, (L + ε) ^ i) := by ring

end Abstract

/-! ### Concrete steps on fixed-point words -/

/-- The value of a vector of words at scale `p`. -/
noncomputable def gfxEv (p : ℕ) {ι : Type*} (x : ι → GFx) : ι → ℂ := fun i => GFx.val p (x i)

/-- Exact integer-coefficient combination of words (no rounding). -/
def intMulStep {ι : Type*} [Fintype ι] (B : Matrix ι ι ℤ) (x : ι → GFx) : ι → GFx :=
  fun i => ⟨∑ j, B i j * (x j).re, ∑ j, B i j * (x j).im⟩

theorem gfxEv_intMulStep (p : ℕ) {ι : Type*} [Fintype ι] (B : Matrix ι ι ℤ) (x : ι → GFx) :
    gfxEv p (intMulStep B x) = (B.map (Int.cast : ℤ → ℂ)).mulVec (gfxEv p x) := by
  funext i
  apply Complex.ext
  · simp only [gfxEv, intMulStep, GFx.val, Matrix.mulVec, dotProduct, Matrix.map_apply,
      Complex.re_sum, Complex.mul_re, Complex.intCast_re, Complex.intCast_im, zero_mul,
      sub_zero]
    push_cast
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  · simp only [gfxEv, intMulStep, GFx.val, Matrix.mulVec, dotProduct, Matrix.map_apply,
      Complex.im_sum, Complex.mul_im, Complex.intCast_re, Complex.intCast_im, zero_mul,
      add_zero]
    push_cast
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring

/-- The integer butterfly matrix (entries `0, ±1`). -/
def bflyZ (t n : ℕ) : Matrix (ZMod (2 ^ t)) (ZMod (2 ^ t)) ℤ :=
  Matrix.of fun i j =>
    if i.val / 2 ^ n = j.val / 2 ^ n ∧ i.val % 2 ^ (n - 1) = j.val % 2 ^ (n - 1) then
      (if i.val.testBit (n - 1) && j.val.testBit (n - 1) then -1 else 1)
    else 0

theorem bflyZ_map (t n : ℕ) :
    (bflyZ t n).map (Int.cast : ℤ → ℂ) = TauCeti.butterflyMatrix t n := by
  ext i j
  rw [TauCeti.butterflyMatrix_apply]
  simp only [bflyZ, Matrix.map_apply, Matrix.of_apply]
  split_ifs <;> simp

theorem permZ_map (t : ℕ) :
    ((TauCeti.bitReversalPerm t).permMatrix ℤ).map (Int.cast : ℤ → ℂ) =
      (TauCeti.bitReversalPerm t).permMatrix ℂ := by
  ext i j
  simp only [Matrix.map_apply]
  rw [TauCeti.permMatrix_bitReversalPerm_apply, TauCeti.permMatrix_bitReversalPerm_apply]
  split_ifs <;> simp

/-- Twiddle step: rounded fixed-point product with the (approximate) twiddle words `w i`. -/
def twiddleStep (p : ℕ) {ι : Type*} (w : ι → GFx) (x : ι → GFx) : ι → GFx :=
  fun i => GFx.mulR p (w i) (x i)

theorem mulVec_twiddle_apply (T n : ℕ) (u : ZMod (2 ^ T) → ℂ) (i : ZMod (2 ^ T)) :
    (TauCeti.twiddleMatrix T n).mulVec u i = TauCeti.twiddleMatrix T n i i * u i := by
  have hm : TauCeti.twiddleMatrix T n =
      Matrix.diagonal fun k : ZMod (2 ^ T) => TauCeti.twiddleMatrix T n k k := by
    ext a b
    by_cases hab : a = b
    · subst hab
      rw [Matrix.diagonal_apply_eq]
    · rw [Matrix.diagonal_apply_ne _ hab, TauCeti.twiddleMatrix_eq_diagonal,
        Matrix.diagonal_apply_ne _ hab]
  conv_lhs => rw [hm]
  rw [Matrix.mulVec_diagonal]

/-- **Error of one twiddle step.** -/
theorem twiddleStep_error (T n p : ℕ) (w : ZMod (2 ^ T) → GFx) (ε : ℝ)
    (hw : ∀ i, ‖GFx.val p (w i) - TauCeti.twiddleMatrix T n i i‖ ≤ ε) (hε : 0 ≤ ε)
    (x : ZMod (2 ^ T) → GFx) :
    ‖gfxEv p (twiddleStep p w x) - (TauCeti.twiddleMatrix T n).mulVec (gfxEv p x)‖ ≤
      1 / 2 ^ p + ε * ‖gfxEv p x‖ := by
  rw [pi_norm_le_iff_of_nonneg
    (add_nonneg (by positivity) (mul_nonneg hε (norm_nonneg _)))]
  intro i
  rw [Pi.sub_apply, mulVec_twiddle_apply]
  have h1 := GFx.mulR_error p (w i) (x i)
  have hxi : ‖gfxEv p x i‖ ≤ ‖gfxEv p x‖ := norm_le_pi_norm (gfxEv p x) i
  calc ‖gfxEv p (twiddleStep p w x) i - TauCeti.twiddleMatrix T n i i * gfxEv p x i‖
      ≤ ‖gfxEv p (twiddleStep p w x) i - GFx.val p (w i) * GFx.val p (x i)‖ +
          ‖GFx.val p (w i) * GFx.val p (x i) -
            TauCeti.twiddleMatrix T n i i * gfxEv p x i‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ p + ε * ‖gfxEv p x‖ := by
        refine add_le_add h1 ?_
        have e : GFx.val p (w i) * GFx.val p (x i) -
            TauCeti.twiddleMatrix T n i i * gfxEv p x i =
            (GFx.val p (w i) - TauCeti.twiddleMatrix T n i i) * gfxEv p x i := by
          simp only [gfxEv]
          ring
        rw [e, norm_mul]
        exact mul_le_mul (hw i) hxi (norm_nonneg _) hε

/-! ### The Cooley–Tukey machine -/

/-- Tags for the factors of `cooleyTukeyFactors`. -/
inductive FFTFactor
  | bfly (n : ℕ)
  | tw (n : ℕ)
  | perm

/-- The tags of `cooleyTukeyFactors T`, in order. -/
def fftFactors (T : ℕ) : List FFTFactor :=
  ((List.range T).reverse.flatMap fun i => [FFTFactor.bfly (i + 1), FFTFactor.tw (i + 1)]) ++
    [FFTFactor.perm]

/-- The exact matrix of a tag. -/
noncomputable def fftMat (T : ℕ) : FFTFactor → Matrix (ZMod (2 ^ T)) (ZMod (2 ^ T)) ℂ
  | .bfly n => TauCeti.butterflyMatrix T n
  | .tw n => TauCeti.twiddleMatrix T n
  | .perm => (TauCeti.bitReversalPerm T).permMatrix ℂ

/-- The machine step of a tag; `w n` are the twiddle words of stage `n`. -/
noncomputable def fftStep (T p : ℕ) (w : ℕ → ZMod (2 ^ T) → GFx) :
    FFTFactor → (ZMod (2 ^ T) → GFx) → (ZMod (2 ^ T) → GFx)
  | .bfly n => intMulStep (bflyZ T n)
  | .tw n => twiddleStep p (w n)
  | .perm => intMulStep ((TauCeti.bitReversalPerm T).permMatrix ℤ)

theorem fftFactors_map (T : ℕ) :
    (fftFactors T).map (fftMat T) = TauCeti.cooleyTukeyFactors T := by
  rw [TauCeti.cooleyTukeyFactors_def]
  simp [fftFactors, List.map_flatMap, fftMat]

theorem mem_fftFactors_tw (T n : ℕ) (h : FFTFactor.tw n ∈ fftFactors T) :
    1 ≤ n ∧ n ≤ T := by
  unfold fftFactors at h
  rw [List.mem_append, List.mem_flatMap] at h
  rcases h with ⟨a, ha, h⟩ | h
  · rw [List.mem_reverse, List.mem_range] at ha
    rw [List.mem_cons, List.mem_singleton] at h
    rcases h with h | h
    · cases h
    · cases h
      omega
  · rw [List.mem_singleton] at h
    cases h

/-- The machine steps paired with the exact factors. -/
noncomputable def fftMachinePairs (T p : ℕ) (w : ℕ → ZMod (2 ^ T) → GFx) :
    List (((ZMod (2 ^ T) → GFx) → (ZMod (2 ^ T) → GFx)) ×
      ((ZMod (2 ^ T) → ℂ) → (ZMod (2 ^ T) → ℂ))) :=
  (fftFactors T).map fun f => (fftStep T p w f, (fftMat T f).mulVec)

theorem fxEvalEX_fftMachinePairs (T p : ℕ) (w : ℕ → ZMod (2 ^ T) → GFx)
    (l : List FFTFactor) (v : ZMod (2 ^ T) → ℂ) :
    fxEvalEX (l.map fun f => (fftStep T p w f, (fftMat T f).mulVec)) v =
      applyFactors (l.map (fftMat T)) v := by
  induction l with
  | nil => simp [fxEvalEX, applyFactors]
  | cons f l ih =>
    simp only [List.map_cons, fxEvalEX, applyFactors]
    rw [ih]

/-- **End-to-end error of the fixed-point FFT.**  If the twiddle words satisfy
`‖val p (w n i) - twiddleMatrix T n i i‖ ≤ ε` for the stages `1 ≤ n ≤ T`, the computed
transform of the word vector `x0` differs from the exact transform of its value vector by at
most `(2^{-p} + ε W) ∑_{i<2T+1} (2+ε)^i`, for any `W ≥ 2^{#factors} ‖val x0‖`. -/
theorem fft_fixed_point_error (T p : ℕ) (w : ℕ → ZMod (2 ^ T) → GFx) (ε W : ℝ)
    (hε : 0 ≤ ε)
    (hw : ∀ n, 1 ≤ n → n ≤ T → ∀ i, ‖GFx.val p (w n i) - TauCeti.twiddleMatrix T n i i‖ ≤ ε)
    (x0 : ZMod (2 ^ T) → GFx)
    (hW : 2 ^ (fftFactors T).length * ‖gfxEv p x0‖ ≤ W) :
    ‖gfxEv p (fxEvalMX (fftMachinePairs T p w) x0) -
        applyFactors (TauCeti.cooleyTukeyFactors T) (gfxEv p x0)‖ ≤
      (1 / 2 ^ p + ε * W) * ∑ i ∈ Finset.range (fftFactors T).length, (2 + ε) ^ i := by
  have hmemF : ∀ f ∈ fftFactors T, fftMat T f ∈ TauCeti.cooleyTukeyFactors T := by
    intro f hf
    rw [← fftFactors_map]
    exact List.mem_map_of_mem hf
  have hlen : (fftMachinePairs T p w).length = (fftFactors T).length := by
    simp [fftMachinePairs]
  have hpair : ∀ q ∈ fftMachinePairs T p w, ∃ f ∈ fftFactors T,
      q = (fftStep T p w f, (fftMat T f).mulVec) := by
    intro q hq
    unfold fftMachinePairs at hq
    rw [List.mem_map] at hq
    obtain ⟨f, hf, hfq⟩ := hq
    exact ⟨f, hf, hfq.symm⟩
  have hδ : (0 : ℝ) ≤ 1 / 2 ^ p := by positivity
  have key := fxEvalMX_error (gfxEv p) (1 / 2 ^ p) ε 2 W hδ hε (by norm_num) x0
    (fftMachinePairs T p w)
    (by
      intro q hq x
      obtain ⟨f, hf, rfl⟩ := hpair q hq
      cases f with
      | bfly n =>
        show ‖gfxEv p (intMulStep (bflyZ T n) x) - (TauCeti.butterflyMatrix T n).mulVec
          (gfxEv p x)‖ ≤ _
        rw [gfxEv_intMulStep, bflyZ_map, sub_self, norm_zero]
        positivity
      | tw n =>
        have hn := mem_fftFactors_tw T n hf
        exact twiddleStep_error T n p (w n) ε (hw n hn.1 hn.2) hε x
      | perm =>
        show ‖gfxEv p (intMulStep ((TauCeti.bitReversalPerm T).permMatrix ℤ) x) -
          ((TauCeti.bitReversalPerm T).permMatrix ℂ).mulVec (gfxEv p x)‖ ≤ _
        rw [gfxEv_intMulStep, permZ_map, sub_self, norm_zero]
        positivity)
    (by
      intro q hq u
      obtain ⟨f, hf, rfl⟩ := hpair q hq
      exact norm_mulVec_factor_le T _ (hmemF f hf) u)
    (by
      intro q hq u v
      obtain ⟨f, hf, rfl⟩ := hpair q hq
      show ‖(fftMat T f).mulVec u - (fftMat T f).mulVec v‖ ≤ 2 * ‖u - v‖
      rw [← Matrix.mulVec_sub]
      exact norm_mulVec_factor_le T _ (hmemF f hf) _)
    (by rw [hlen]; exact hW)
  have hE : fxEvalEX (fftMachinePairs T p w) (gfxEv p x0) =
      applyFactors (TauCeti.cooleyTukeyFactors T) (gfxEv p x0) := by
    rw [← fftFactors_map]
    exact fxEvalEX_fftMachinePairs T p w (fftFactors T) _
  rw [hE, hlen] at key
  exact key

end ThreeTen
end DirichletDivisor
