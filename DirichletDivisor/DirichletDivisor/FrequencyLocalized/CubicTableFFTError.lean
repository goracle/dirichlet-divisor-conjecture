module

public import DirichletDivisor.FrequencyLocalized.CubicTableFFTCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Error propagation through the Cooley–Tukey factor list (WP R5, FFT layer)

`CubicTableFFTCost` counts the operations of the FFT; this file bounds how rounding errors
accumulate when each factor is applied approximately.

* **Generic stage lemma** (`fxEvalM_error`).  A machine step `f` for an exact step `A` satisfies
  `‖f u - A u‖ ≤ δ + ε ‖u‖` (an absolute rounding error `δ`, e.g. `2^{-p}` for a rounded
  fixed-point product, and a relative error `ε` from approximating a twiddle factor), and `A`
  is `L`-Lipschitz with `L ≥ 1`.  After `n` stages the error is at most
  `(δ + ε W) ∑_{i<n} (L+ε)^i` where `W` bounds the norm of every exact intermediate vector.
* **Tau Ceti's factors have sup-norm at most 2.**  Butterfly entries are `0, ±1` with at most two
  per row; twiddles are diagonal of unit modulus; the bit-reversal matrix is 0/1 with one entry
  per row (`norm_mulVec_factor_le`).
* **FFT instance** (`fft_machine_error`).  For any list of machine steps matched to
  `cooleyTukeyFactors T` the final error is at most `(δ + ε W) ∑_{i<n} (2+ε)^i`, `n` the number
  of factors, with `W = 2^n ‖input‖`.  The `2^n` growth costs `O(T)` extra bits of precision,
  so with `T = O(log N)` the bit lengths remain polylogarithmic.

The machine steps themselves (fixed-point butterflies and twiddle products, via
`GFx.mulR_error`) and their bit cost are not constructed here; `hstep` is the contract they
must meet.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-! ### Generic accumulation -/

section Abstract

variable {E : Type*} [NormedAddCommGroup E]

/-- Evaluate machine steps (first components), rightmost first. -/
def fxEvalM : List ((E → E) × (E → E)) → E → E
  | [], v => v
  | p :: ps, v => p.1 (fxEvalM ps v)

/-- Evaluate exact steps (second components), rightmost first. -/
def fxEvalE : List ((E → E) × (E → E)) → E → E
  | [], v => v
  | p :: ps, v => p.2 (fxEvalE ps v)

theorem fxEvalE_norm_le (L : ℝ) (hL0 : 0 ≤ L) (ps : List ((E → E) × (E → E)))
    (hL : ∀ p ∈ ps, ∀ u, ‖p.2 u‖ ≤ L * ‖u‖) (v : E) :
    ‖fxEvalE ps v‖ ≤ L ^ ps.length * ‖v‖ := by
  induction ps with
  | nil => simp [fxEvalE]
  | cons p ps ih =>
    have ih' := ih (fun q hq => hL q (List.mem_cons.mpr (Or.inr hq)))
    simp only [fxEvalE, List.length_cons]
    calc ‖p.2 (fxEvalE ps v)‖ ≤ L * ‖fxEvalE ps v‖ :=
          hL p (List.mem_cons.mpr (Or.inl rfl)) _
      _ ≤ L * (L ^ ps.length * ‖v‖) := mul_le_mul_of_nonneg_left ih' hL0
      _ = L ^ (ps.length + 1) * ‖v‖ := by ring

theorem geom_succ (x : ℝ) (n : ℕ) :
    ∑ i ∈ Finset.range (n + 1), x ^ i = 1 + x * ∑ i ∈ Finset.range n, x ^ i := by
  rw [Finset.sum_range_succ', Finset.mul_sum]
  simp only [pow_succ', pow_zero]
  ring

/-- **Error accumulation over a list of stages.** -/
theorem fxEvalM_error (δ ε L W : ℝ) (hδ : 0 ≤ δ) (hε : 0 ≤ ε) (hL1 : 1 ≤ L) (v : E)
    (ps : List ((E → E) × (E → E)))
    (hstep : ∀ p ∈ ps, ∀ u, ‖p.1 u - p.2 u‖ ≤ δ + ε * ‖u‖)
    (hbound : ∀ p ∈ ps, ∀ u, ‖p.2 u‖ ≤ L * ‖u‖)
    (hlip : ∀ p ∈ ps, ∀ u w, ‖p.2 u - p.2 w‖ ≤ L * ‖u - w‖)
    (hW : L ^ ps.length * ‖v‖ ≤ W) :
    ‖fxEvalM ps v - fxEvalE ps v‖ ≤
      (δ + ε * W) * ∑ i ∈ Finset.range ps.length, (L + ε) ^ i := by
  have hL0 : 0 ≤ L := le_trans zero_le_one hL1
  induction ps with
  | nil => simp [fxEvalM, fxEvalE]
  | cons p ps ih =>
    have hmem : ∀ q ∈ ps, q ∈ p :: ps := fun q hq => List.mem_cons.mpr (Or.inr hq)
    have hp : p ∈ p :: ps := List.mem_cons.mpr (Or.inl rfl)
    have hW' : L ^ ps.length * ‖v‖ ≤ W := by
      refine le_trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg v)) hW
      simpa using pow_le_pow_right₀ hL1 (Nat.le_succ ps.length)
    have ih' := ih (fun q hq => hstep q (hmem q hq)) (fun q hq => hbound q (hmem q hq))
      (fun q hq => hlip q (hmem q hq)) hW'
    have hw : ‖fxEvalE ps v‖ ≤ W :=
      le_trans (fxEvalE_norm_le L hL0 ps (fun q hq => hbound q (hmem q hq)) v) hW'
    set u := fxEvalM ps v with hu
    set w := fxEvalE ps v with hwdef
    set e := ‖u - w‖ with he
    set S := ∑ i ∈ Finset.range ps.length, (L + ε) ^ i with hS
    have hnorm_u : ‖u‖ ≤ W + e := by
      calc ‖u‖ = ‖(u - w) + w‖ := by rw [sub_add_cancel]
        _ ≤ ‖u - w‖ + ‖w‖ := norm_add_le _ _
        _ ≤ W + e := by linarith [hw, he]
    have hLε : 0 ≤ L + ε := by linarith
    simp only [fxEvalM, fxEvalE, List.length_cons]
    rw [geom_succ]
    calc ‖p.1 u - p.2 w‖
        ≤ ‖p.1 u - p.2 u‖ + ‖p.2 u - p.2 w‖ := norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ (δ + ε * ‖u‖) + L * e := add_le_add (hstep p hp u) (hlip p hp u w)
      _ ≤ (δ + ε * (W + e)) + L * e :=
          add_le_add (add_le_add le_rfl (mul_le_mul_of_nonneg_left hnorm_u hε)) le_rfl
      _ = (δ + ε * W) + (L + ε) * e := by ring
      _ ≤ (δ + ε * W) + (L + ε) * ((δ + ε * W) * S) :=
          add_le_add le_rfl (mul_le_mul_of_nonneg_left ih' hLε)
      _ = (δ + ε * W) * (1 + (L + ε) * S) := by ring

end Abstract

/-! ### Sup-norm growth of the radix-two factors -/

theorem norm_mulVec_le_of_rowNnz {ι : Type*} [Fintype ι] (A : Matrix ι ι ℂ) (k : ℕ)
    (hA : ∀ i j, ‖A i j‖ ≤ 1) (hk : ∀ i, rowNnz A i ≤ k) (v : ι → ℂ) :
    ‖A.mulVec v‖ ≤ (k : ℝ) * ‖v‖ := by
  rw [pi_norm_le_iff_of_nonneg (by positivity)]
  intro i
  rw [mulVec_apply_eq_sum_rowSupport]
  calc ‖∑ j ∈ rowSupport A i, A i j * v j‖
      ≤ ∑ j ∈ rowSupport A i, ‖A i j * v j‖ := norm_sum_le _ _
    _ ≤ ∑ _j ∈ rowSupport A i, ‖v‖ := by
        refine Finset.sum_le_sum fun j _ => ?_
        rw [norm_mul]
        calc ‖A i j‖ * ‖v j‖ ≤ 1 * ‖v‖ :=
              mul_le_mul (hA i j) (norm_le_pi_norm v j) (norm_nonneg _) zero_le_one
          _ = ‖v‖ := one_mul _
    _ = ((rowSupport A i).card : ℝ) * ‖v‖ := by
        rw [Finset.sum_const, nsmul_eq_mul]
    _ ≤ (k : ℝ) * ‖v‖ := by
        refine mul_le_mul_of_nonneg_right ?_ (norm_nonneg _)
        exact_mod_cast hk i

theorem norm_cexp_neg_two_pi_I_div (a b : ℕ) :
    ‖Complex.exp (-(2 * (Real.pi : ℂ) * Complex.I * (a : ℂ) / (b : ℂ)))‖ = 1 := by
  have h : -(2 * (Real.pi : ℂ) * Complex.I * (a : ℂ) / (b : ℂ)) =
      ((-(2 * Real.pi * (a : ℝ) / (b : ℝ)) : ℝ) : ℂ) * Complex.I := by
    push_cast
    ring
  rw [h, Complex.norm_exp_ofReal_mul_I]

theorem norm_butterfly_entry_le (t n : ℕ) (i j : ZMod (2 ^ t)) :
    ‖TauCeti.butterflyMatrix t n i j‖ ≤ 1 := by
  rw [TauCeti.butterflyMatrix_apply]
  split_ifs <;> simp

theorem norm_bitReversal_entry_le (t : ℕ) (i j : ZMod (2 ^ t)) :
    ‖((TauCeti.bitReversalPerm t).permMatrix ℂ) i j‖ ≤ 1 := by
  rw [TauCeti.permMatrix_bitReversalPerm_apply]
  split_ifs <;> simp

theorem norm_twiddle_entry_le (t n : ℕ) (i j : ZMod (2 ^ t)) :
    ‖TauCeti.twiddleMatrix t n i j‖ ≤ 1 := by
  rw [TauCeti.twiddleMatrix_eq_diagonal]
  by_cases hij : i = j
  · subst hij
    rw [Matrix.diagonal_apply_eq]
    dsimp only
    split_ifs
    · exact (norm_cexp_neg_two_pi_I_div _ _).le
    · simp
  · rw [Matrix.diagonal_apply_ne _ hij]
    simp

/-- **Every factor of the Cooley–Tukey list has sup-norm at most 2.** -/
theorem norm_mulVec_factor_le (T : ℕ) :
    ∀ A ∈ TauCeti.cooleyTukeyFactors T, ∀ v : ZMod (2 ^ T) → ℂ,
      ‖A.mulVec v‖ ≤ 2 * ‖v‖ := by
  intro A hA v
  rw [TauCeti.cooleyTukeyFactors_def, List.mem_append, List.mem_flatMap] at hA
  rcases hA with ⟨a, _, hA⟩ | hA
  · rw [List.mem_cons, List.mem_singleton] at hA
    rcases hA with rfl | rfl
    · have h := norm_mulVec_le_of_rowNnz _ 2 (norm_butterfly_entry_le T (a + 1))
        (fun i => rowNnz_butterfly_le T a i) v
      simpa using h
    · have h := norm_mulVec_le_of_rowNnz _ 1 (norm_twiddle_entry_le T (a + 1))
        (fun i => rowNnz_twiddle_le T (a + 1) i) v
      have hv : 0 ≤ ‖v‖ := norm_nonneg v
      simp only [Nat.cast_one, one_mul] at h
      linarith
  · rw [List.mem_singleton] at hA
    subst hA
    have h := norm_mulVec_le_of_rowNnz _ 1 (norm_bitReversal_entry_le T)
      (fun i => rowNnz_bitReversal_le T i) v
    have hv : 0 ≤ ‖v‖ := norm_nonneg v
    simp only [Nat.cast_one, one_mul] at h
    linarith

/-! ### The FFT instance -/

/-- Pair machine steps with the exact factors they approximate. -/
noncomputable def fftPairs {ι : Type*} [Fintype ι] (fs : List ((ι → ℂ) → (ι → ℂ)))
    (L : List (Matrix ι ι ℂ)) : List (((ι → ℂ) → (ι → ℂ)) × ((ι → ℂ) → (ι → ℂ))) :=
  fs.zip (L.map fun A => A.mulVec)

theorem fxEvalE_fftPairs {ι : Type*} [Fintype ι] [DecidableEq ι]
    (L : List (Matrix ι ι ℂ)) (fs : List ((ι → ℂ) → (ι → ℂ)))
    (h : fs.length = L.length) (v : ι → ℂ) :
    fxEvalE (fftPairs fs L) v = applyFactors L v := by
  induction L generalizing fs with
  | nil =>
    have : fs = [] := List.eq_nil_of_length_eq_zero (by simpa using h)
    subst this
    simp [fftPairs, fxEvalE, applyFactors]
  | cons A L ih =>
    cases fs with
    | nil => simp at h
    | cons f fs =>
      have h' : fs.length = L.length := by simpa using h
      have e : fftPairs (f :: fs) (A :: L) = (f, A.mulVec) :: fftPairs fs L := rfl
      rw [e]
      simp only [fxEvalE, applyFactors]
      rw [ih fs h']

/-- **Error of an approximate FFT.**  If the machine step `fs[i]` satisfies
`‖f u - A_i u‖ ≤ δ + ε ‖u‖` for the `i`-th Cooley–Tukey factor `A_i`, the computed transform
differs from the exact one by at most `(δ + ε W) ∑_{i<n} (2+ε)^i`, `n` the number of factors
and `W ≥ 2^n ‖v‖`. -/
theorem fft_machine_error (T : ℕ) (fs : List ((ZMod (2 ^ T) → ℂ) → (ZMod (2 ^ T) → ℂ)))
    (hlen : fs.length = (TauCeti.cooleyTukeyFactors T).length)
    (δ ε W : ℝ) (hδ : 0 ≤ δ) (hε : 0 ≤ ε) (v : ZMod (2 ^ T) → ℂ)
    (hstep : ∀ p ∈ fftPairs fs (TauCeti.cooleyTukeyFactors T), ∀ u,
      ‖p.1 u - p.2 u‖ ≤ δ + ε * ‖u‖)
    (hW : 2 ^ (TauCeti.cooleyTukeyFactors T).length * ‖v‖ ≤ W) :
    ‖fxEvalM (fftPairs fs (TauCeti.cooleyTukeyFactors T)) v -
        applyFactors (TauCeti.cooleyTukeyFactors T) v‖ ≤
      (δ + ε * W) *
        ∑ i ∈ Finset.range (TauCeti.cooleyTukeyFactors T).length, (2 + ε) ^ i := by
  have hlenp : (fftPairs fs (TauCeti.cooleyTukeyFactors T)).length =
      (TauCeti.cooleyTukeyFactors T).length := by
    simp [fftPairs, hlen]
  have hmemA : ∀ p ∈ fftPairs fs (TauCeti.cooleyTukeyFactors T),
      ∃ A ∈ TauCeti.cooleyTukeyFactors T, p.2 = fun u => A.mulVec u := by
    intro p hp
    obtain ⟨f, g⟩ := p
    have h2 := (List.of_mem_zip hp).2
    rw [List.mem_map] at h2
    obtain ⟨A, hA, hAp⟩ := h2
    exact ⟨A, hA, hAp.symm⟩
  have hbound : ∀ p ∈ fftPairs fs (TauCeti.cooleyTukeyFactors T), ∀ u,
      ‖p.2 u‖ ≤ 2 * ‖u‖ := by
    intro p hp u
    obtain ⟨A, hA, hpA⟩ := hmemA p hp
    rw [hpA]
    exact norm_mulVec_factor_le T A hA u
  have hlip : ∀ p ∈ fftPairs fs (TauCeti.cooleyTukeyFactors T), ∀ u w,
      ‖p.2 u - p.2 w‖ ≤ 2 * ‖u - w‖ := by
    intro p hp u w
    obtain ⟨A, hA, hpA⟩ := hmemA p hp
    rw [hpA]
    show ‖A.mulVec u - A.mulVec w‖ ≤ 2 * ‖u - w‖
    rw [← Matrix.mulVec_sub]
    exact norm_mulVec_factor_le T A hA (u - w)
  have key := fxEvalM_error δ ε 2 W hδ hε (by norm_num) v
    (fftPairs fs (TauCeti.cooleyTukeyFactors T)) hstep hbound hlip
    (by rw [hlenp]; exact hW)
  rw [fxEvalE_fftPairs _ fs hlen v, hlenp] at key
  exact key

end ThreeTen
end DirichletDivisor
