module

public import DirichletDivisor.FrequencyLocalized.FixedPointWatson
public import DirichletDivisor.FrequencyLocalized.MordellMoments

@[expose] public section

set_option linter.style.whitespace false

/-!
# The entire-series regime as two multiplicative chains

`entireApprox σ v m = ∑_{n<2M} lin^n/n! · gaussMoment σ n` with `M = ⌈2w⌉ + m`, `w = πv²/σ`.
Using `lin² = rate² = i(2πv)²` and `M_{n+2} = (n+1)/(2πσ) M_n`,
`term_{n+2} = term_n · (2 i w/(n+2))`.  So the even and odd subsequences are chains with ratios
`i w/(k+1)` and `2 i w/(2k+3)`.  Ratios may exceed `1` here, so we prove a general chain-error
lemma: with `‖c‖ ≤ C`, `‖T‖ ≤ B`, step error `≤ γ`, the error after `m` steps is at most
`(C+γ+1)^m (α + m (Bγ + 2^{-p}))`.  This is exponential in `m`, which costs `O(m log C)`
extra bits of working precision, polylogarithmic here.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

namespace GFx

theorem chain_error_gen (p : ℕ) (T : ℕ → ℂ) (Th : ℕ → GFx) (c : ℕ → ℂ) (ch : ℕ → GFx) (N : ℕ)
    (B C γ α : ℝ)
    (hT : ∀ m < N, T (m + 1) = T m * c m)
    (hTh : ∀ m < N, Th (m + 1) = mulR p (Th m) (ch m))
    (hB : ∀ m ≤ N, ‖T m‖ ≤ B)
    (hc : ∀ m < N, ‖c m‖ ≤ C)
    (hch : ∀ m < N, ‖val p (ch m) - c m‖ ≤ γ)
    (hγ0 : 0 ≤ γ) (hC0 : 0 ≤ C) (hB0 : 0 ≤ B)
    (h0 : ‖val p (Th 0) - T 0‖ ≤ α) (hα0 : 0 ≤ α) :
    ∀ m, m ≤ N →
      ‖val p (Th m) - T m‖ ≤
        (C + γ + 1) ^ m * (α + (m : ℝ) * (B * γ + 1 / 2 ^ p)) := by
  have hδ : (0 : ℝ) ≤ 1 / 2 ^ p := by positivity
  have hβ0 : 0 ≤ B * γ + 1 / 2 ^ p := by positivity
  have hλ1 : (1 : ℝ) ≤ C + γ + 1 := by linarith
  intro m
  induction m with
  | zero =>
    intro _
    simpa using h0
  | succ m ih =>
    intro hm
    have hmN : m < N := hm
    have hEm := ih (le_of_lt hmN)
    set β : ℝ := B * γ + 1 / 2 ^ p with hβ
    set lam : ℝ := C + γ + 1 with hlam
    set Em : ℝ := lam ^ m * (α + (m : ℝ) * β) with hEmdef
    have hEm0 : 0 ≤ Em := by rw [hEmdef]; positivity
    have he0 : 0 ≤ ‖val p (Th m) - T m‖ := norm_nonneg _
    have hval : ‖val p (Th m)‖ ≤ B + Em := by
      calc ‖val p (Th m)‖ = ‖T m + (val p (Th m) - T m)‖ := by congr 1; ring
        _ ≤ ‖T m‖ + ‖val p (Th m) - T m‖ := norm_add_le _ _
        _ ≤ B + Em := add_le_add (hB m (le_of_lt hmN)) hEm
    have hr := mulR_error p (Th m) (ch m)
    have hsplit : val p (Th m) * val p (ch m) - T m * c m =
        val p (Th m) * (val p (ch m) - c m) + (val p (Th m) - T m) * c m := by ring
    have hsec : ‖val p (Th m) * val p (ch m) - T m * c m‖ ≤
        (B + Em) * γ + Em * C := by
      rw [hsplit]
      refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
      · rw [norm_mul]
        exact mul_le_mul hval (hch m hmN) (norm_nonneg _) (by positivity)
      · rw [norm_mul]
        exact mul_le_mul hEm (hc m hmN) (norm_nonneg _) hEm0
    rw [hTh m hmN, hT m hmN]
    have hstep : ‖val p (mulR p (Th m) (ch m)) - T m * c m‖ ≤
        1 / 2 ^ p + ((B + Em) * γ + Em * C) := by
      calc ‖val p (mulR p (Th m) (ch m)) - T m * c m‖
          ≤ ‖val p (mulR p (Th m) (ch m)) - val p (Th m) * val p (ch m)‖ +
            ‖val p (Th m) * val p (ch m) - T m * c m‖ :=
            norm_sub_le_norm_sub_add_norm_sub _ _ _
        _ ≤ _ := add_le_add hr hsec
    refine hstep.trans ?_
    have h1 : 1 / 2 ^ p + ((B + Em) * γ + Em * C) = (C + γ) * Em + β := by
      rw [hβ]; ring
    rw [h1]
    have h2 : (C + γ) * Em ≤ lam * Em :=
      mul_le_mul_of_nonneg_right (by rw [hlam]; linarith) hEm0
    have h3 : β ≤ lam ^ (m + 1) * β :=
      le_mul_of_one_le_left hβ0 (one_le_pow₀ hλ1)
    have h4 : lam * Em + lam ^ (m + 1) * β = lam ^ (m + 1) * (α + ((m + 1 : ℕ) : ℝ) * β) := by
      rw [hEmdef]; push_cast; ring
    linarith

end GFx

/-- The `n`-th summand of `entireApprox`. -/
noncomputable def entireTerm (σ v : ℝ) (n : ℕ) : ℂ :=
  (mordellLin v) ^ n / ((n.factorial : ℕ) : ℂ) * (gaussMoment σ n : ℂ)

theorem entireApprox_eq_sum (σ v : ℝ) (m : ℕ) :
    entireApprox σ v m =
      ∑ n ∈ range (2 * (⌈2 * mordellW σ v⌉₊ + m)), entireTerm σ v n := rfl

theorem entireTerm_succ_succ (σ v : ℝ) (hσ : 0 < σ) (n : ℕ) :
    entireTerm σ v (n + 2) =
      entireTerm σ v n * (2 * Complex.I * (mordellW σ v : ℂ) / ((n : ℂ) + 2)) := by
  have hpi : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
  have hσc : (σ : ℂ) ≠ 0 := by exact_mod_cast hσ.ne'
  have hn1 : ((n : ℂ) + 1) ≠ 0 := by exact_mod_cast Nat.succ_ne_zero n
  have hn2 : ((n : ℂ) + 2) ≠ 0 := by exact_mod_cast (by omega : n + 2 ≠ 0)
  have hf : ((n.factorial : ℕ) : ℂ) ≠ 0 := by exact_mod_cast Nat.factorial_ne_zero n
  have hfac : (((n + 2).factorial : ℕ) : ℂ) =
      ((n : ℂ) + 2) * (((n : ℂ) + 1) * ((n.factorial : ℕ) : ℂ)) := by
    rw [Nat.factorial_succ, Nat.factorial_succ]
    push_cast
    ring
  have hlin2 : (mordellLin v) ^ 2 = ((2 * Real.pi * v : ℝ) : ℂ) ^ 2 * Complex.I := by
    rw [mordellLin_eq_neg_S, neg_sq, mordellRate_sq]
  have hM := gaussMoment_succ_succ σ hσ n
  unfold entireTerm mordellW
  rw [hM, hfac, pow_add, hlin2]
  push_cast
  field_simp
  ring

theorem entireTerm_zero (σ v : ℝ) : entireTerm σ v 0 = (gaussMoment σ 0 : ℂ) := by
  simp [entireTerm]

theorem entireTerm_one (σ v : ℝ) : entireTerm σ v 1 = mordellLin v * (gaussMoment σ 1 : ℂ) := by
  simp [entireTerm]

/-- Even subsequence as a chain with ratio `i w/(k+1)`. -/
theorem entireTerm_even_succ (σ v : ℝ) (hσ : 0 < σ) (k : ℕ) :
    entireTerm σ v (2 * (k + 1)) =
      entireTerm σ v (2 * k) * (Complex.I * (mordellW σ v : ℂ) / ((k : ℂ) + 1)) := by
  have h := entireTerm_succ_succ σ v hσ (2 * k)
  rw [show 2 * (k + 1) = 2 * k + 2 by ring, h]
  congr 1
  have hk : ((k : ℂ) + 1) ≠ 0 := by exact_mod_cast Nat.succ_ne_zero k
  push_cast
  field_simp
  ring

/-- Odd subsequence as a chain with ratio `2 i w/(2k+3)`. -/
theorem entireTerm_odd_succ (σ v : ℝ) (hσ : 0 < σ) (k : ℕ) :
    entireTerm σ v (2 * (k + 1) + 1) =
      entireTerm σ v (2 * k + 1) *
        (2 * Complex.I * (mordellW σ v : ℂ) / (2 * (k : ℂ) + 3)) := by
  have h := entireTerm_succ_succ σ v hσ (2 * k + 1)
  rw [show 2 * (k + 1) + 1 = (2 * k + 1) + 2 by ring, h]
  congr 1
  push_cast
  ring_nf

theorem sum_range_two_mul (f : ℕ → ℂ) (M : ℕ) :
    ∑ n ∈ range (2 * M), f n = ∑ k ∈ range M, (f (2 * k) + f (2 * k + 1)) := by
  induction M with
  | zero => simp
  | succ M ih =>
    rw [show 2 * (M + 1) = 2 * M + 1 + 1 by ring, Finset.sum_range_succ,
      Finset.sum_range_succ, ih, Finset.sum_range_succ]
    ring

theorem entireApprox_even_odd (σ v : ℝ) (m : ℕ) :
    entireApprox σ v m =
      ∑ k ∈ range (⌈2 * mordellW σ v⌉₊ + m),
        (entireTerm σ v (2 * k) + entireTerm σ v (2 * k + 1)) := by
  rw [entireApprox_eq_sum, sum_range_two_mul]

end ThreeTen
end DirichletDivisor
