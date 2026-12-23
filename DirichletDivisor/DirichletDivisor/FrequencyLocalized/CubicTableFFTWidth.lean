module

public import DirichletDivisor.FrequencyLocalized.CubicTableFFTMachine

@[expose] public section

set_option linter.style.whitespace false

/-!
# Word widths of the fixed-point FFT (WP R5, integer-width contract)

`fft_fixed_point_error` controls only the final state.  Here every *intermediate* state of the
machine (every suffix of the factor list) is bounded: the machine state after any number of
factors has sup-norm at most `W + (2^{-p} + εW) ∑ (2+ε)^i`, and an integer word `a` with
`‖val p a‖ ≤ B` has `|a.re|, |a.im| ≤ B 2^p`, i.e. at most `p + ⌈log₂ B⌉ + 1` bits.  With
`W = 2^{#factors} ‖x0‖`, `#factors = O(T)` and `2^T ≤ 64 M`, the width exceeds `p` by only
`O(log M + l log M)` bits.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem gfx_abs_le_of_norm_le (p : ℕ) (a : GFx) (B : ℝ) (h : ‖GFx.val p a‖ ≤ B) :
    |(a.re : ℝ)| ≤ B * 2 ^ p ∧ |(a.im : ℝ)| ≤ B * 2 ^ p := by
  have hp : (0 : ℝ) < 2 ^ p := by positivity
  have e1 : (GFx.val p a).re = (a.re : ℝ) / 2 ^ p := by simp [GFx.val]
  have e2 : (GFx.val p a).im = (a.im : ℝ) / 2 ^ p := by simp [GFx.val]
  have h1 := (Complex.abs_re_le_norm (GFx.val p a)).trans h
  have h2 := (Complex.abs_im_le_norm (GFx.val p a)).trans h
  rw [e1, abs_div, abs_of_pos hp, div_le_iff₀ hp] at h1
  rw [e2, abs_div, abs_of_pos hp, div_le_iff₀ hp] at h2
  exact ⟨h1, h2⟩

section Abstract

variable {X E : Type*} [NormedAddCommGroup E]

/-- Every suffix evaluation (state after any number of steps) is bounded. -/
theorem fxEvalMX_drop_norm_le (ev : X → E) (δ ε L W : ℝ) (hδ : 0 ≤ δ) (hε : 0 ≤ ε)
    (hL1 : 1 ≤ L) (x0 : X) (ps : List ((X → X) × (E → E)))
    (hstep : ∀ p ∈ ps, ∀ x, ‖ev (p.1 x) - p.2 (ev x)‖ ≤ δ + ε * ‖ev x‖)
    (hbound : ∀ p ∈ ps, ∀ u, ‖p.2 u‖ ≤ L * ‖u‖)
    (hlip : ∀ p ∈ ps, ∀ u w, ‖p.2 u - p.2 w‖ ≤ L * ‖u - w‖)
    (hW : L ^ ps.length * ‖ev x0‖ ≤ W) (k : ℕ) :
    ‖ev (fxEvalMX (ps.drop k) x0)‖ ≤
      W + (δ + ε * W) * ∑ i ∈ Finset.range ps.length, (L + ε) ^ i := by
  have hL0 : 0 ≤ L := le_trans zero_le_one hL1
  have hLε : 0 ≤ L + ε := by linarith
  have hmem : ∀ q ∈ ps.drop k, q ∈ ps := fun q hq => List.mem_of_mem_drop hq
  have hlen : (ps.drop k).length ≤ ps.length := by rw [List.length_drop]; omega
  have hW0 : 0 ≤ W := le_trans (by positivity) hW
  have hW' : L ^ (ps.drop k).length * ‖ev x0‖ ≤ W :=
    le_trans (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ hL1 hlen) (norm_nonneg _)) hW
  have herr := fxEvalMX_error ev δ ε L W hδ hε hL1 x0 (ps.drop k)
    (fun p hp => hstep p (hmem p hp)) (fun p hp => hbound p (hmem p hp))
    (fun p hp => hlip p (hmem p hp)) hW'
  have hex := fxEvalEX_norm_le L hL0 (ps.drop k) (fun p hp => hbound p (hmem p hp)) (ev x0)
  have hsum : ∑ i ∈ Finset.range (ps.drop k).length, (L + ε) ^ i ≤
      ∑ i ∈ Finset.range ps.length, (L + ε) ^ i :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.2 hlen)
      (fun i _ _ => pow_nonneg hLε i)
  have hc : 0 ≤ δ + ε * W := by positivity
  calc ‖ev (fxEvalMX (ps.drop k) x0)‖
      = ‖(ev (fxEvalMX (ps.drop k) x0) - fxEvalEX (ps.drop k) (ev x0)) +
          fxEvalEX (ps.drop k) (ev x0)‖ := by rw [sub_add_cancel]
    _ ≤ ‖ev (fxEvalMX (ps.drop k) x0) - fxEvalEX (ps.drop k) (ev x0)‖ +
          ‖fxEvalEX (ps.drop k) (ev x0)‖ := norm_add_le _ _
    _ ≤ (δ + ε * W) * ∑ i ∈ Finset.range ps.length, (L + ε) ^ i + W := by
        have h1 := herr.trans (mul_le_mul_of_nonneg_left hsum hc)
        linarith
    _ = W + (δ + ε * W) * ∑ i ∈ Finset.range ps.length, (L + ε) ^ i := by ring

end Abstract

/-- **Every word of every intermediate FFT state is bounded.**  After any number `k` of the
last factors have been applied, each coordinate word has value of norm at most
`W + (2^{-p} + εW) ∑ (2+ε)^i`. -/
theorem fft_state_word_bound (T p : ℕ) (w : ℕ → ZMod (2 ^ T) → GFx) (ε W : ℝ)
    (hε : 0 ≤ ε)
    (hw : ∀ n, 1 ≤ n → n ≤ T → ∀ i, ‖GFx.val p (w n i) - TauCeti.twiddleMatrix T n i i‖ ≤ ε)
    (x0 : ZMod (2 ^ T) → GFx)
    (hW : 2 ^ (fftFactors T).length * ‖gfxEv p x0‖ ≤ W) (k : ℕ) (i : ZMod (2 ^ T)) :
    ‖GFx.val p (fxEvalMX ((fftMachinePairs T p w).drop k) x0 i)‖ ≤
      W + (1 / 2 ^ p + ε * W) * ∑ j ∈ Finset.range (fftFactors T).length, (2 + ε) ^ j := by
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
  have key := fxEvalMX_drop_norm_le (gfxEv p) (1 / 2 ^ p) ε 2 W hδ hε (by norm_num) x0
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
    (by rw [hlen]; exact hW) k
  rw [hlen] at key
  exact (norm_le_pi_norm (gfxEv p (fxEvalMX ((fftMachinePairs T p w).drop k) x0)) i).trans key

/-- **Integer words of the FFT.**  Every coordinate word (real and imaginary integer parts) of
every intermediate state is at most `B · 2^p` in absolute value, with `B` the bound above. -/
theorem fft_state_int_bound (T p : ℕ) (w : ℕ → ZMod (2 ^ T) → GFx) (ε W : ℝ)
    (hε : 0 ≤ ε)
    (hw : ∀ n, 1 ≤ n → n ≤ T → ∀ i, ‖GFx.val p (w n i) - TauCeti.twiddleMatrix T n i i‖ ≤ ε)
    (x0 : ZMod (2 ^ T) → GFx)
    (hW : 2 ^ (fftFactors T).length * ‖gfxEv p x0‖ ≤ W) (k : ℕ) (i : ZMod (2 ^ T)) :
    |((fxEvalMX ((fftMachinePairs T p w).drop k) x0 i).re : ℝ)| ≤
        (W + (1 / 2 ^ p + ε * W) * ∑ j ∈ Finset.range (fftFactors T).length, (2 + ε) ^ j) *
          2 ^ p ∧
      |((fxEvalMX ((fftMachinePairs T p w).drop k) x0 i).im : ℝ)| ≤
        (W + (1 / 2 ^ p + ε * W) * ∑ j ∈ Finset.range (fftFactors T).length, (2 + ε) ^ j) *
          2 ^ p :=
  gfx_abs_le_of_norm_le p _ _ (fft_state_word_bound T p w ε W hε hw x0 hW k i)

theorem fftFactors_flatMap_length (l : List ℕ) :
    (l.flatMap fun i => [FFTFactor.bfly (i + 1), FFTFactor.tw (i + 1)]).length =
      2 * l.length := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.flatMap_cons, List.length_append, ih, List.length_cons]
    omega

theorem fftFactors_length (T : ℕ) : (fftFactors T).length = 2 * T + 1 := by
  unfold fftFactors
  rw [List.length_append, fftFactors_flatMap_length]
  simp

/-- **Explicit power-of-two width of the FFT.**  If the input words have value sup-norm at most
the natural number `X`, the twiddle accuracy satisfies `ε · 2^{2T+1} X ≤ 1` and `ε ≤ 1`, then every
word (real and imaginary part) of every intermediate FFT state has absolute value at most
`2^(p + 2(2T+1) + ⌈log₂ (X + 2(2T+1))⌉)`: that is `p + 4T + 2 + clog₂(X + 4T + 2)` bits. -/
theorem fft_int_bound_pow2 (T p : ℕ) (w : ℕ → ZMod (2 ^ T) → GFx) (ε : ℝ) (X : ℕ)
    (hε : 0 ≤ ε) (hε1 : ε ≤ 1) (hεW : ε * (2 ^ (2 * T + 1) * (X : ℝ)) ≤ 1)
    (hw : ∀ n, 1 ≤ n → n ≤ T → ∀ i, ‖GFx.val p (w n i) - TauCeti.twiddleMatrix T n i i‖ ≤ ε)
    (x0 : ZMod (2 ^ T) → GFx) (hX : ‖gfxEv p x0‖ ≤ (X : ℝ)) (k : ℕ) (i : ZMod (2 ^ T)) :
    |((fxEvalMX ((fftMachinePairs T p w).drop k) x0 i).re : ℝ)| ≤
        2 ^ (p + 2 * (2 * T + 1) + Nat.clog 2 (X + 2 * (2 * T + 1))) ∧
      |((fxEvalMX ((fftMachinePairs T p w).drop k) x0 i).im : ℝ)| ≤
        2 ^ (p + 2 * (2 * T + 1) + Nat.clog 2 (X + 2 * (2 * T + 1))) := by
  set n : ℕ := 2 * T + 1 with hn
  have hX0 : (0 : ℝ) ≤ X := Nat.cast_nonneg X
  have hW : 2 ^ (fftFactors T).length * ‖gfxEv p x0‖ ≤ 2 ^ n * (X : ℝ) := by
    rw [fftFactors_length]
    exact mul_le_mul_of_nonneg_left hX (by positivity)
  have h := fft_state_int_bound T p w ε (2 ^ n * (X : ℝ)) hε hw x0 hW k i
  rw [fftFactors_length] at h
  have hsum : ∑ j ∈ Finset.range n, (2 + ε) ^ j ≤ (n : ℝ) * 3 ^ n := by
    calc ∑ j ∈ Finset.range n, (2 + ε) ^ j ≤ ∑ j ∈ Finset.range n, (3 : ℝ) ^ n :=
          Finset.sum_le_sum fun j hj =>
            (pow_le_pow_left₀ (by positivity) (by linarith) j).trans
              (pow_le_pow_right₀ (by norm_num) (Finset.mem_range.1 hj).le)
      _ = (n : ℝ) * 3 ^ n := by simp
  have hp1 : (1 : ℝ) / 2 ^ p ≤ 1 :=
    (div_le_one (by positivity)).2 (one_le_pow₀ (by norm_num))
  have hcoef : 1 / 2 ^ p + ε * (2 ^ n * (X : ℝ)) ≤ 2 := by linarith
  have hS0 : 0 ≤ ∑ j ∈ Finset.range n, (2 + ε) ^ j :=
    Finset.sum_nonneg fun j _ => by positivity
  have hprod : (1 / 2 ^ p + ε * (2 ^ n * (X : ℝ))) * ∑ j ∈ Finset.range n, (2 + ε) ^ j ≤
      2 * ((n : ℝ) * 3 ^ n) :=
    mul_le_mul hcoef hsum hS0 (by norm_num)
  have h23 : (2 : ℝ) ^ n ≤ 3 ^ n := pow_le_pow_left₀ (by norm_num) (by norm_num) n
  have h34 : (3 : ℝ) ^ n ≤ 4 ^ n := pow_le_pow_left₀ (by norm_num) (by norm_num) n
  have hB : 2 ^ n * (X : ℝ) + (1 / 2 ^ p + ε * (2 ^ n * (X : ℝ))) *
        ∑ j ∈ Finset.range n, (2 + ε) ^ j ≤ 2 ^ (2 * n) * 2 ^ Nat.clog 2 (X + 2 * n) := by
    have hc : (X : ℝ) + 2 * n ≤ 2 ^ Nat.clog 2 (X + 2 * n) := by
      have := Nat.le_pow_clog (b := 2) (by norm_num) (X + 2 * n)
      exact_mod_cast this
    have h4 : (4 : ℝ) ^ n = 2 ^ (2 * n) := by
      rw [pow_mul]; norm_num
    have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    calc 2 ^ n * (X : ℝ) + (1 / 2 ^ p + ε * (2 ^ n * (X : ℝ))) *
          ∑ j ∈ Finset.range n, (2 + ε) ^ j
        ≤ 3 ^ n * (X : ℝ) + 2 * ((n : ℝ) * 3 ^ n) :=
          add_le_add (mul_le_mul_of_nonneg_right h23 hX0) hprod
      _ = 3 ^ n * ((X : ℝ) + 2 * n) := by ring
      _ ≤ 4 ^ n * ((X : ℝ) + 2 * n) :=
          mul_le_mul_of_nonneg_right h34 (by positivity)
      _ ≤ 4 ^ n * 2 ^ Nat.clog 2 (X + 2 * n) :=
          mul_le_mul_of_nonneg_left hc (by positivity)
      _ = 2 ^ (2 * n) * 2 ^ Nat.clog 2 (X + 2 * n) := by rw [h4]
  have hfin : (2 ^ n * (X : ℝ) + (1 / 2 ^ p + ε * (2 ^ n * (X : ℝ))) *
        ∑ j ∈ Finset.range n, (2 + ε) ^ j) * 2 ^ p ≤
      2 ^ (p + 2 * n + Nat.clog 2 (X + 2 * n)) := by
    calc _ ≤ (2 ^ (2 * n) * 2 ^ Nat.clog 2 (X + 2 * n)) * 2 ^ p :=
          mul_le_mul_of_nonneg_right hB (by positivity)
      _ = 2 ^ (p + 2 * n + Nat.clog 2 (X + 2 * n)) := by
          rw [← pow_add, ← pow_add]; congr 1; ring
  exact ⟨h.1.trans hfin, h.2.trans hfin⟩

end ThreeTen
end DirichletDivisor
