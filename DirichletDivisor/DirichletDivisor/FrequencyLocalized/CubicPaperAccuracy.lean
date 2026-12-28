module

public import DirichletDivisor.FrequencyLocalized.CubicPow2Eval
public import DirichletDivisor.FrequencyLocalized.CubicBlockDecomp
public import DirichletDivisor.FrequencyLocalized.CubicHalfRecombine
public import DirichletDivisor.FrequencyLocalized.MidEvaluatorOfPaper

@[expose] public section

set_option linter.style.whitespace false

/-!
# Paper-form cubic accuracy from the power-of-two evaluator (WP8 accuracy half)

`paper_eval_exists_L`: for every `L > 0`, `j`, `ε ∈ (0, 1]` there is `g` with
`‖g a b c − paperCubicSum L j a b c‖ ≤ ε` for all `a b` and `0 ≤ c ≤ L⁻²`.  Parameters (no fixed
point): `X = ⌊log₂ L⌋ + j + log(1/ε) + 10`, `s = ⌈10⁴ X⌉`, `Λ = s²`, cap `2^Rm ≤ L/s`,
`η = ε / ((2s + Rm + 1) 2^j)`.  Blocks have `c · 4^Rm ≤ 1/Λ`; there are at most `2s + Rm + 1`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem pow2Lambda_mono (R R' i j : ℕ) (η η' : ℝ) (hR : R ≤ R') (hij : i ≤ j) (hη' : 0 < η')
    (hηη : η' ≤ η) (hη : 0 < η) : pow2Lambda R i η ≤ pow2Lambda R' j η' := by
  unfold pow2Lambda
  apply max_le_max le_rfl
  have h2 : (2 : ℝ) ^ R ≤ 2 ^ R' := pow_le_pow_right₀ (by norm_num) hR
  have hRR : (R : ℝ) ≤ R' := by exact_mod_cast hR
  have hij' : (i : ℝ) ≤ j := by exact_mod_cast hij
  have hlog : Real.log (1 / (η / (4 * ((R : ℝ) + 1) * (2 : ℝ) ^ R))) ≤
      Real.log (1 / (η' / (4 * ((R' : ℝ) + 1) * (2 : ℝ) ^ R'))) := by
    apply Real.log_le_log (by positivity)
    rw [one_div_div, one_div_div]
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    have : 4 * ((R : ℝ) + 1) * 2 ^ R ≤ 4 * ((R' : ℝ) + 1) * 2 ^ R' := by gcongr
    have hh := mul_le_mul this hηη hη'.le (by positivity)
    linarith
  linarith

theorem lam_le_sq (Rm j : ℕ) (ε : ℝ) (hε : 0 < ε) (hε1 : ε ≤ 1) (s : ℕ) (X : ℝ)
    (hX : (Rm : ℝ) + j + Real.log (1 / ε) + 10 ≤ X) (hs : 10 ^ 4 * X ≤ (s : ℝ)) :
    pow2Lambda Rm j (ε / ((2 * (s : ℝ) + Rm + 1) * 2 ^ j)) ≤ (s : ℝ) ^ 2 := by
  have hL0 : 0 ≤ Real.log (1 / ε) := Real.log_nonneg (by rw [le_div_iff₀ hε]; linarith)
  have hRm0 : (0 : ℝ) ≤ Rm := Nat.cast_nonneg _
  have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
  have hX10 : 10 ≤ X := by linarith
  have hs5 : (10 : ℝ) ^ 5 ≤ s := by nlinarith
  have hs0 : (0 : ℝ) < s := by linarith
  have hD : 0 < (2 * (s : ℝ) + Rm + 1) * 2 ^ j := by positivity
  unfold pow2Lambda
  apply max_le
  · nlinarith
  · have hY : 1 / (ε / ((2 * (s : ℝ) + Rm + 1) * 2 ^ j) / (4 * ((Rm : ℝ) + 1) * (2 : ℝ) ^ Rm)) =
        4 * ((Rm : ℝ) + 1) * 2 ^ Rm * (((2 * (s : ℝ) + Rm + 1) * 2 ^ j)) * (1 / ε) := by
      field_simp
    rw [hY]
    have hl4 : Real.log 4 ≤ 3 := by
      have := Real.log_le_sub_one_of_pos (show (0 : ℝ) < 4 by norm_num); linarith
    have hl1 : Real.log ((Rm : ℝ) + 1) ≤ Rm := by
      have := Real.log_le_sub_one_of_pos (show (0 : ℝ) < (Rm : ℝ) + 1 by positivity); linarith
    have hl2 : Real.log ((2 : ℝ) ^ Rm) ≤ Rm := by
      rw [Real.log_pow]
      have : Real.log 2 ≤ 1 := by
        have := Real.log_le_sub_one_of_pos (show (0 : ℝ) < 2 by norm_num); linarith
      nlinarith
    have hl3 : Real.log (2 * (s : ℝ) + Rm + 1) ≤ 2 * s + Rm := by
      have := Real.log_le_sub_one_of_pos (show (0 : ℝ) < 2 * (s : ℝ) + Rm + 1 by positivity)
      linarith
    have hl5 : Real.log ((2 : ℝ) ^ j) ≤ j := by
      rw [Real.log_pow]
      have : Real.log 2 ≤ 1 := by
        have := Real.log_le_sub_one_of_pos (show (0 : ℝ) < 2 by norm_num); linarith
      nlinarith
    have hlog : Real.log (4 * ((Rm : ℝ) + 1) * 2 ^ Rm * (((2 * (s : ℝ) + Rm + 1) * 2 ^ j)) * (1 / ε)) ≤
        3 + Rm + Rm + (2 * s + Rm) + j + Real.log (1 / ε) := by
      have hp1 : (0 : ℝ) < (Rm : ℝ) + 1 := by positivity
      have hp2 : (0 : ℝ) < 2 ^ Rm := by positivity
      have hp3 : (0 : ℝ) < 2 * (s : ℝ) + Rm + 1 := by positivity
      have hp4 : (0 : ℝ) < 2 ^ j := by positivity
      have hp5 : (0 : ℝ) < 1 / ε := by positivity
      rw [Real.log_mul (by positivity) hp5.ne', Real.log_mul (by positivity) (by positivity),
        Real.log_mul (by positivity) hp2.ne', Real.log_mul (by norm_num) hp1.ne',
        Real.log_mul hp3.ne' hp4.ne']
      linarith
    have hjX : (j : ℝ) ≤ X := by linarith
    nlinarith

theorem cubicSumW_one (i : ℕ) (a b c : ℝ) :
    cubicSumW (2 ^ 0) i a b c = if i = 0 then 1 else 0 := by
  unfold cubicSumW
  simp [unitPhase]
  split_ifs with h <;> simp [h]

theorem paper_eval_exists_L (L j : ℕ) (hL : 0 < L) (ε : ℝ) (hε : 0 < ε) (hε1 : ε ≤ 1) :
    ∃ g : ℝ → ℝ → ℝ → ℂ, ∀ a b c : ℝ, 0 ≤ c → c ≤ 1 / (L : ℝ) ^ 2 →
      ‖g a b c - paperCubicSum L j a b c‖ ≤ ε := by
  classical
  set X : ℝ := (Nat.log 2 L : ℝ) + j + Real.log (1 / ε) + 10 with hX
  have hL0 : 0 ≤ Real.log (1 / ε) := Real.log_nonneg (by rw [le_div_iff₀ hε]; linarith)
  have hX10 : 10 ≤ X := by
    have : (0 : ℝ) ≤ Nat.log 2 L := Nat.cast_nonneg _
    have : (0 : ℝ) ≤ j := Nat.cast_nonneg _
    linarith
  set s : ℕ := ⌈10 ^ 4 * X⌉₊ with hs
  have hsX : 10 ^ 4 * X ≤ (s : ℝ) := Nat.le_ceil _
  have hs5 : (10 : ℝ) ^ 5 ≤ s := by nlinarith
  have hspos : 0 < s := by
    have : (0 : ℝ) < s := by linarith
    exact_mod_cast this
  set q : ℕ := L / s with hq
  set Rm : ℕ := Nat.log 2 q with hRm
  have hRmL : Rm ≤ Nat.log 2 L := Nat.log_mono_right (Nat.div_le_self L s)
  set Λ : ℝ := (s : ℝ) ^ 2 with hΛ
  set η : ℝ := ε / ((2 * (s : ℝ) + Rm + 1) * 2 ^ j) with hη
  have hD : 1 ≤ (2 * (s : ℝ) + Rm + 1) * 2 ^ j := by
    have h1 : (1 : ℝ) ≤ 2 * (s : ℝ) + Rm + 1 := by
      have : (0 : ℝ) ≤ s := Nat.cast_nonneg _
      have : (0 : ℝ) ≤ Rm := Nat.cast_nonneg _
      linarith
    have h2 : (1 : ℝ) ≤ 2 ^ j := one_le_pow₀ (by norm_num)
    nlinarith
  have hη0 : 0 < η := div_pos hε (by linarith)
  have hη1 : η ≤ 1 := by
    rw [hη, div_le_one (by linarith)]; linarith
  have hRmX : (Rm : ℝ) + j + Real.log (1 / ε) + 10 ≤ X := by
    have : (Rm : ℝ) ≤ Nat.log 2 L := by exact_mod_cast hRmL
    linarith
  have hlam : ∀ R i : ℕ, R ≤ Rm → i ≤ j → pow2Lambda R i η ≤ Λ := by
    intro R i hR hi
    exact (pow2Lambda_mono R Rm i j η η hR hi hη0 le_rfl hη0).trans
      (lam_le_sq Rm j ε hε hε1 s X hRmX hsX)
  -- the block evaluator
  let E : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ := fun R i a b c =>
    if hR0 : R = 0 then (if i = 0 then 1 else 0)
    else if h : R ≤ Rm ∧ i ≤ j ∧ 0 ≤ c ∧ c * ((2 : ℝ) ^ R) ^ 2 ≤ 1 / Λ then
      Classical.choose (pow2_eval_exists R i (Nat.one_le_iff_ne_zero.2 hR0) a b c h.2.2.1 η hη0 hη1 Λ
        (hlam R i h.1 h.2.1) h.2.2.2)
    else 0
  set κ : ℝ := (((2 ^ Rm : ℕ) : ℝ)) ^ 2 / (L : ℝ) ^ 2 with hκ
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  have hE : ∀ R ≤ Rm, ∀ i ≤ j, ∀ a b c : ℝ, 0 ≤ c → c * (((2 ^ Rm : ℕ) : ℝ)) ^ 2 ≤ κ →
      ‖E R i a b c - cubicSumW (2 ^ R) i a b c‖ ≤ η * ((2 ^ R : ℕ) : ℝ) ^ i := by
    intro R hR i hi a b c hc hck
    by_cases hR0 : R = 0
    · subst hR0
      simp only [E, dif_pos rfl]
      rw [cubicSumW_one]
      simp [hη0.le]
    · have hR1 : 1 ≤ R := Nat.one_le_iff_ne_zero.2 hR0
      have hq2 : 2 ≤ q := by
        have : 1 ≤ Rm := by omega
        have h1 : 2 ^ 1 ≤ 2 ^ Rm := Nat.pow_le_pow_right (by norm_num) this
        have h2 : 2 ^ Rm ≤ q := by
          rw [hRm]; exact Nat.pow_log_le_self 2 (by
            intro hq0
            rw [hq0] at hRm; simp at hRm; omega)
        omega
      have hpowq : (2 ^ Rm : ℕ) ≤ q := by
        rw [hRm]; exact Nat.pow_log_le_self 2 (by omega)
      have hqs : q * s ≤ L := Nat.div_mul_le_self L s
      have hpL : ((2 ^ Rm : ℕ) : ℝ) * s ≤ L := by
        have : (2 ^ Rm) * s ≤ L := (Nat.mul_le_mul_right s hpowq).trans hqs
        exact_mod_cast this
      have hc2 : c * ((2 : ℝ) ^ R) ^ 2 ≤ 1 / Λ := by
        have h2R : ((2 : ℝ) ^ R) ^ 2 ≤ (((2 ^ Rm : ℕ) : ℝ)) ^ 2 := by
          have : (2 : ℝ) ^ R ≤ ((2 ^ Rm : ℕ) : ℝ) := by
            push_cast; exact pow_le_pow_right₀ (by norm_num) hR
          exact pow_le_pow_left₀ (by positivity) this 2
        have h3 : κ ≤ 1 / Λ := by
          rw [hκ, hΛ, div_le_div_iff₀ (by positivity) (by positivity)]
          have h4 : (((2 ^ Rm : ℕ) : ℝ) * s) ^ 2 ≤ (L : ℝ) ^ 2 :=
            pow_le_pow_left₀ (by positivity) hpL 2
          nlinarith
        nlinarith [mul_le_mul_of_nonneg_left h2R hc]
      have hmem : R ≤ Rm ∧ i ≤ j ∧ 0 ≤ c ∧ c * ((2 : ℝ) ^ R) ^ 2 ≤ 1 / Λ := ⟨hR, hi, hc, hc2⟩
      simp only [E, dif_neg hR0, dif_pos hmem]
      have := Classical.choose_spec (pow2_eval_exists R i hR1 a b c hc η hη0 hη1 Λ
        (hlam R i hR hi) hc2)
      push_cast
      exact this
  have hcount : blockCountC Rm (L + 1) ≤ 2 * s + Rm + 1 := by
    refine (blockCountC_le Rm (L + 1)).trans ?_
    have h1 : L + 1 ≤ s * (q + 1) := by
      have := Nat.lt_mul_div_succ L hspos
      rw [← hq] at this
      nlinarith
    have h2 : q + 1 ≤ 2 ^ (Rm + 1) := by
      by_cases hq0 : q = 0
      · have := Nat.one_le_two_pow (n := Rm + 1)
        omega
      · have := Nat.lt_pow_succ_log_self (by norm_num : 1 < 2) q
        rw [← hRm] at this
        omega
    have h3 : (L + 1) / 2 ^ Rm ≤ 2 * s := by
      apply Nat.div_le_of_le_mul
      calc L + 1 ≤ s * (q + 1) := h1
        _ ≤ s * 2 ^ (Rm + 1) := Nat.mul_le_mul_left s h2
        _ = 2 ^ Rm * (2 * s) := by ring
    omega
  refine ⟨fun a b c => blockEvalC Rm E (L + 1) j a b c / (L : ℂ) ^ j, ?_⟩
  intro a b c hc hcL
  have hck : c * (((2 ^ Rm : ℕ) : ℝ)) ^ 2 ≤ κ := by
    rw [hκ]
    have : c * (((2 ^ Rm : ℕ) : ℝ)) ^ 2 ≤ 1 / (L : ℝ) ^ 2 * (((2 ^ Rm : ℕ) : ℝ)) ^ 2 :=
      mul_le_mul_of_nonneg_right hcL (by positivity)
    calc _ ≤ _ := this
      _ = _ := by field_simp
  have herr := blockEvalC_error Rm E η κ j hη0.le hE (L + 1) j le_rfl a b c hc hck
  rw [paperCubicSum_eq_cubicSumW L j hL a b c, ← sub_div, norm_div, norm_pow, Complex.norm_natCast]
  have hLj : (0 : ℝ) < (L : ℝ) ^ j := by positivity
  rw [div_le_iff₀ hLj]
  have hn : ((L + 1 : ℕ) : ℝ) ≤ 2 * L := by
    push_cast
    have : (1 : ℝ) ≤ L := by exact_mod_cast hL
    linarith
  have hnj : ((L + 1 : ℕ) : ℝ) ^ j ≤ 2 ^ j * (L : ℝ) ^ j := by
    rw [← mul_pow]; exact pow_le_pow_left₀ (by positivity) hn j
  have hcnt : (blockCountC Rm (L + 1) : ℝ) ≤ 2 * s + Rm + 1 := by exact_mod_cast hcount
  calc _ ≤ (blockCountC Rm (L + 1) : ℝ) * η * ((L + 1 : ℕ) : ℝ) ^ j := herr
    _ ≤ (2 * (s : ℝ) + Rm + 1) * η * (2 ^ j * (L : ℝ) ^ j) := by
        apply mul_le_mul (mul_le_mul_of_nonneg_right hcnt hη0.le) hnj (by positivity) (by positivity)
    _ = ε * (L : ℝ) ^ j := by
        rw [hη]; field_simp

/-- The paper-form evaluator of accuracy `ε`, chosen per `(L, j)`. -/
noncomputable def paperG (ε : ℝ) : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ := fun L j a b c =>
  if h : 0 < L ∧ 0 < ε then
    Classical.choose (paper_eval_exists_L L j h.1 (min ε 1) (lt_min h.2 one_pos) (min_le_right _ _)) a b c
  else 0

theorem paperG_accuracy (ε : ℝ) (hε : 0 < ε) : PaperCubicAccuracy (paperG ε) ε := by
  intro L j a b c hL _ _ _ _ hc hcL
  have h : 0 < L ∧ 0 < ε := ⟨hL, hε⟩
  simp only [paperG, dif_pos h]
  exact (Classical.choose_spec (paper_eval_exists_L L j h.1 (min ε 1) (lt_min h.2 one_pos)
    (min_le_right _ _)) a b c hc hcL).trans (min_le_left _ _)

/-- **WP8, accuracy half.**  For every `N ≥ 2^36` there is a paper-form evaluator of accuracy
`midEvalEps N N / 2`, with a `PaperCubicAccuracy` certificate.  (The cost half is the op-count ledger
of the explicit `G`; `midEvaluatorFamily_of_paper` takes `cost` as a free parameter.) -/
theorem paperG_midEval_accuracy : ∀ N : ℕ, 2 ^ 36 ≤ N →
    PaperCubicAccuracy (paperG (midEvalEps N N / 2)) (midEvalEps N N / 2) := by
  intro N hN
  have hN0 : 0 < N := lt_of_lt_of_le (by norm_num) hN
  have hpos : 0 < midEvalEps N N := by
    unfold midEvalEps
    have := cubicScale_pos N hN0
    have hNr : (0 : ℝ) < N := by exact_mod_cast hN0
    positivity
  exact paperG_accuracy _ (by linarith)

end ThreeTen
end DirichletDivisor
