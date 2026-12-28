module

public import DirichletDivisor.FrequencyLocalized.CubicParitySplit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Arbitrary-length reduction for Phase I: binary block decomposition (WP5 part (a))

An evaluator `E R j a b c` for the power-of-two length sums `cubicSumW (2^R) j a b c` extends to an
evaluator `blockEval E n j a b c` for every length `n` by splitting off the top power of two
(`n = 2^R + t`, `R = ⌊log₂ n⌋`, `t < 2^R`) with `cubicSumW_add` and recursing on the tail.  If `E`
is `η (2^R)^i`-accurate on blocks, then `blockEval` is `(⌊log₂ n⌋+1) · η · n^j`-accurate, provided
`c n² ≤ 4` (inherited by every block and tail).
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Evaluator for arbitrary length from an evaluator for power-of-two lengths. -/
noncomputable def blockEval (E : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ
  | n, j, a, b, c =>
    if hn : n = 0 then 0 else
      let R := Nat.log 2 n
      let t := n - 2 ^ R
      have _ : t < n := by
        have : 0 < 2 ^ R := by positivity
        omega
      E R j a b c +
        unitPhase (a * ((2 ^ R : ℕ) : ℝ) + b * ((2 ^ R : ℕ) : ℝ) ^ 2 + c * ((2 ^ R : ℕ) : ℝ) ^ 3) *
          ∑ i ∈ Finset.range (j + 1), (j.choose i : ℂ) * (((2 ^ R : ℕ) : ℂ) ^ (j - i)) *
            blockEval E t i (a + 2 * b * ((2 ^ R : ℕ) : ℝ) + 3 * c * ((2 ^ R : ℕ) : ℝ) ^ 2)
              (b + 3 * c * ((2 ^ R : ℕ) : ℝ)) c
termination_by n => n

/-- Number of blocks of the binary decomposition (an upper bound). -/
def blockCount (n : ℕ) : ℕ := if n = 0 then 0 else Nat.log 2 n + 1

theorem cubicSumW_zero (j : ℕ) (a b c : ℝ) : cubicSumW 0 j a b c = 0 := by
  simp [cubicSumW]

theorem blockEval_zero (E : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (j : ℕ) (a b c : ℝ) : blockEval E 0 j a b c = 0 := by
  rw [blockEval]; simp

/-- **Accuracy of the block evaluator.** -/
theorem blockEval_error (E : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (η : ℝ) (hη : 0 ≤ η)
    (hE : ∀ R i a b c, 0 ≤ c → c * (((2 ^ R : ℕ) : ℝ)) ^ 2 ≤ 4 →
      ‖E R i a b c - cubicSumW (2 ^ R) i a b c‖ ≤ η * ((2 ^ R : ℕ) : ℝ) ^ i) :
    ∀ (n j : ℕ) (a b c : ℝ), 0 ≤ c → c * (n : ℝ) ^ 2 ≤ 4 →
      ‖blockEval E n j a b c - cubicSumW n j a b c‖ ≤ (blockCount n : ℝ) * η * (n : ℝ) ^ j := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro j a b c hc hcn
    by_cases hn : n = 0
    · subst hn
      simp [blockEval_zero, cubicSumW_zero, blockCount]
    · set R := Nat.log 2 n with hR
      set N2 : ℕ := 2 ^ R with hN2
      have hN2pos : 0 < N2 := by positivity
      have hN2n : N2 ≤ n := Nat.pow_log_le_self 2 hn
      set t : ℕ := n - N2 with ht
      have hnt : n = N2 + t := by omega
      have htn : t < n := by omega
      have hN2r : (N2 : ℝ) ≤ n := by exact_mod_cast hN2n
      have htr : (t : ℝ) ≤ n := by exact_mod_cast htn.le
      have hc2 : c * (N2 : ℝ) ^ 2 ≤ 4 := by
        have : (N2 : ℝ) ^ 2 ≤ (n : ℝ) ^ 2 := pow_le_pow_left₀ (by positivity) hN2r 2
        nlinarith
      have hct : c * (t : ℝ) ^ 2 ≤ 4 := by
        have : (t : ℝ) ^ 2 ≤ (n : ℝ) ^ 2 := pow_le_pow_left₀ (by positivity) htr 2
        nlinarith
      have htlt : t < 2 ^ R := by
        have h2 : n < N2 * 2 := by
          have := Nat.lt_pow_succ_log_self (by norm_num : 1 < 2) n
          rw [pow_succ] at this
          exact this
        have : t < N2 := by omega
        exact this
      have hbt : blockCount t ≤ R := by
        unfold blockCount
        split_ifs with h0
        · omega
        · have : Nat.log 2 t < R := Nat.log_lt_of_lt_pow h0 htlt
          omega
      have hsplit := cubicSumW_add N2 t j a b c
      rw [← hnt] at hsplit
      have hbe : blockEval E n j a b c =
          E R j a b c + unitPhase (a * (N2 : ℝ) + b * (N2 : ℝ) ^ 2 + c * (N2 : ℝ) ^ 3) *
            ∑ i ∈ Finset.range (j + 1), (j.choose i : ℂ) * ((N2 : ℂ) ^ (j - i)) *
              blockEval E t i (a + 2 * b * N2 + 3 * c * (N2 : ℝ) ^ 2) (b + 3 * c * N2) c := by
        rw [blockEval, dif_neg hn]
      rw [hbe, hsplit]
      set ph := unitPhase (a * (N2 : ℝ) + b * (N2 : ℝ) ^ 2 + c * (N2 : ℝ) ^ 3) with hph
      set a' : ℝ := a + 2 * b * N2 + 3 * c * (N2 : ℝ) ^ 2
      set b' : ℝ := b + 3 * c * N2
      have e : E R j a b c + ph * ∑ i ∈ Finset.range (j + 1), (j.choose i : ℂ) * ((N2 : ℂ) ^ (j - i)) *
              blockEval E t i a' b' c -
          (cubicSumW N2 j a b c + ph * ∑ i ∈ Finset.range (j + 1), (j.choose i : ℂ) * ((N2 : ℂ) ^ (j - i)) *
              cubicSumW t i a' b' c) =
          (E R j a b c - cubicSumW N2 j a b c) + ph * ∑ i ∈ Finset.range (j + 1),
            (j.choose i : ℂ) * ((N2 : ℂ) ^ (j - i)) * (blockEval E t i a' b' c - cubicSumW t i a' b' c) := by
        simp only [mul_sub, Finset.sum_sub_distrib]
        ring
      rw [e]
      have h1 := hE R j a b c hc hc2
      have hphn : ‖ph‖ = 1 := unitPhase_norm _
      have h2 : ‖∑ i ∈ Finset.range (j + 1), (j.choose i : ℂ) * ((N2 : ℂ) ^ (j - i)) *
          (blockEval E t i a' b' c - cubicSumW t i a' b' c)‖ ≤
          ∑ i ∈ Finset.range (j + 1), (j.choose i : ℝ) * (N2 : ℝ) ^ (j - i) *
            ((R : ℝ) * η * (t : ℝ) ^ i) := by
        refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun i _ => ?_))
        rw [norm_mul, norm_mul, norm_pow, Complex.norm_natCast, Complex.norm_natCast]
        have hih := ih t htn i a' b' c hc hct
        have hbR : (blockCount t : ℝ) ≤ R := by exact_mod_cast hbt
        have : (blockCount t : ℝ) * η * (t : ℝ) ^ i ≤ (R : ℝ) * η * (t : ℝ) ^ i := by
          gcongr
        exact mul_le_mul_of_nonneg_left (hih.trans this) (by positivity)
      have h3 : ∑ i ∈ Finset.range (j + 1), (j.choose i : ℝ) * (N2 : ℝ) ^ (j - i) *
            ((R : ℝ) * η * (t : ℝ) ^ i) = (R : ℝ) * η * ((N2 : ℝ) + t) ^ j := by
        rw [add_comm (N2 : ℝ) t, add_pow, Finset.mul_sum]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        ring
      have hnR : ((N2 : ℝ) + t) = n := by exact_mod_cast hnt.symm
      have hbc : (blockCount n : ℝ) = R + 1 := by
        unfold blockCount; rw [if_neg hn]; push_cast; rfl
      have hpow : (N2 : ℝ) ^ j ≤ (n : ℝ) ^ j := pow_le_pow_left₀ (by positivity) hN2r j
      calc _ ≤ ‖E R j a b c - cubicSumW N2 j a b c‖ + ‖ph * ∑ i ∈ Finset.range (j + 1),
            (j.choose i : ℂ) * ((N2 : ℂ) ^ (j - i)) * (blockEval E t i a' b' c - cubicSumW t i a' b' c)‖ :=
            norm_add_le _ _
        _ ≤ η * (N2 : ℝ) ^ j + (R : ℝ) * η * ((N2 : ℝ) + t) ^ j := by
            rw [norm_mul, hphn, one_mul]
            exact add_le_add h1 (h2.trans h3.le)
        _ ≤ (blockCount n : ℝ) * η * (n : ℝ) ^ j := by
            rw [hnR, hbc]
            nlinarith [mul_le_mul_of_nonneg_left hpow hη]

/-- Paper-form evaluator from a power-of-two block evaluator: `G L j a b c = L^{-j} · blockEval (L+1)`. -/
noncomputable def paperEval (E : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (L j : ℕ) (a b c : ℝ) : ℂ :=
  blockEval E (L + 1) j a b c / (L : ℂ) ^ j

theorem paperCubicSum_eq_cubicSumW (L j : ℕ) (hL : 0 < L) (a b c : ℝ) :
    paperCubicSum L j a b c = cubicSumW (L + 1) j a b c / (L : ℂ) ^ j := by
  unfold paperCubicSum cubicSumW
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl (fun k _ => ?_)
  have : (L : ℂ) ≠ 0 := by exact_mod_cast hL.ne'
  rw [div_pow]; ring

/-- **Accuracy of the paper-form evaluator**: on `0 ≤ c ≤ L⁻²`, error `≤ blockCount(L+1) · η · 2^j`. -/
theorem paperEval_error (E : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (η : ℝ) (hη : 0 ≤ η)
    (hE : ∀ R i a b c, 0 ≤ c → c * (((2 ^ R : ℕ) : ℝ)) ^ 2 ≤ 4 →
      ‖E R i a b c - cubicSumW (2 ^ R) i a b c‖ ≤ η * ((2 ^ R : ℕ) : ℝ) ^ i)
    (L j : ℕ) (hL : 0 < L) (a b c : ℝ) (hc : 0 ≤ c) (hcL : c ≤ 1 / (L : ℝ) ^ 2) :
    ‖paperEval E L j a b c - paperCubicSum L j a b c‖ ≤ (blockCount (L + 1) : ℝ) * η * 2 ^ j := by
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  have hcn : c * ((L + 1 : ℕ) : ℝ) ^ 2 ≤ 4 := by
    have h1 : c * (L : ℝ) ^ 2 ≤ 1 := by
      rw [le_div_iff₀ (by positivity)] at hcL; exact hcL
    push_cast
    have : ((L : ℝ) + 1) ^ 2 ≤ 4 * (L : ℝ) ^ 2 := by
      have : (1 : ℝ) ≤ L := by exact_mod_cast hL
      nlinarith
    nlinarith
  have h := blockEval_error E η hη hE (L + 1) j a b c hc hcn
  rw [paperCubicSum_eq_cubicSumW L j hL, paperEval, ← sub_div, norm_div, norm_pow, Complex.norm_natCast]
  have hLj : (0 : ℝ) < (L : ℝ) ^ j := by positivity
  rw [div_le_iff₀ hLj]
  refine h.trans ?_
  have hr : ((L + 1 : ℕ) : ℝ) ^ j ≤ 2 ^ j * (L : ℝ) ^ j := by
    rw [← mul_pow]
    apply pow_le_pow_left₀ (by positivity)
    have : (1 : ℝ) ≤ L := by exact_mod_cast hL
    push_cast; linarith
  have hb : 0 ≤ (blockCount (L + 1) : ℝ) * η := by positivity
  nlinarith [mul_le_mul_of_nonneg_left hr hb]

/-! ### Capped block decomposition (blocks of length `≤ 2^Rm`)

Phase 1's EM step needs `c · N² ≤ 1/48`-type smallness at the stop level, but the paper's range is
`c ≤ L⁻²`.  Capping the block size at `2^Rm` with `c · 4^Rm ≤ κ` keeps every block in the small-`c`
regime (the splitting identity leaves `c` unchanged); the price is about `n / 2^Rm` extra blocks. -/

/-- Capped evaluator: peel `2^min(⌊log₂ n⌋, Rm)` and recurse on the tail. -/
noncomputable def blockEvalC (Rm : ℕ) (E : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ
  | n, j, a, b, c =>
    if hn : n = 0 then 0 else
      let R := min (Nat.log 2 n) Rm
      let t := n - 2 ^ R
      have _ : t < n := by
        have : 0 < 2 ^ R := by positivity
        omega
      E R j a b c +
        unitPhase (a * ((2 ^ R : ℕ) : ℝ) + b * ((2 ^ R : ℕ) : ℝ) ^ 2 + c * ((2 ^ R : ℕ) : ℝ) ^ 3) *
          ∑ i ∈ Finset.range (j + 1), (j.choose i : ℂ) * (((2 ^ R : ℕ) : ℂ) ^ (j - i)) *
            blockEvalC Rm E t i (a + 2 * b * ((2 ^ R : ℕ) : ℝ) + 3 * c * ((2 ^ R : ℕ) : ℝ) ^ 2)
              (b + 3 * c * ((2 ^ R : ℕ) : ℝ)) c
termination_by n => n

/-- Number of blocks of the capped decomposition. -/
def blockCountC (Rm : ℕ) : ℕ → ℕ
  | n => if hn : n = 0 then 0 else
      have _ : n - 2 ^ (min (Nat.log 2 n) Rm) < n := by
        have : 0 < 2 ^ (min (Nat.log 2 n) Rm) := by positivity
        omega
      1 + blockCountC Rm (n - 2 ^ (min (Nat.log 2 n) Rm))
termination_by n => n

theorem blockEvalC_zero (Rm : ℕ) (E : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (j : ℕ) (a b c : ℝ) :
    blockEvalC Rm E 0 j a b c = 0 := by
  rw [blockEvalC]; simp

theorem blockCountC_zero (Rm : ℕ) : blockCountC Rm 0 = 0 := by
  rw [blockCountC]; simp

theorem blockEvalC_error (Rm : ℕ) (E : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (η κ : ℝ) (J : ℕ) (hη : 0 ≤ η)
    (hE : ∀ R ≤ Rm, ∀ i ≤ J, ∀ a b c, 0 ≤ c → c * (((2 ^ Rm : ℕ) : ℝ)) ^ 2 ≤ κ →
      ‖E R i a b c - cubicSumW (2 ^ R) i a b c‖ ≤ η * ((2 ^ R : ℕ) : ℝ) ^ i) :
    ∀ (n j : ℕ), j ≤ J → ∀ (a b c : ℝ), 0 ≤ c → c * (((2 ^ Rm : ℕ) : ℝ)) ^ 2 ≤ κ →
      ‖blockEvalC Rm E n j a b c - cubicSumW n j a b c‖ ≤
        (blockCountC Rm n : ℝ) * η * (n : ℝ) ^ j := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro j hj a b c hc hcn
    by_cases hn : n = 0
    · subst hn
      simp [blockEvalC_zero, cubicSumW_zero, blockCountC_zero]
    · set R := min (Nat.log 2 n) Rm with hR
      set N2 : ℕ := 2 ^ R with hN2
      have hN2pos : 0 < N2 := by positivity
      have hN2n : N2 ≤ n := le_trans (Nat.pow_le_pow_right (by norm_num) (min_le_left _ _))
        (Nat.pow_log_le_self 2 hn)
      set t : ℕ := n - N2 with ht
      have hnt : n = N2 + t := by omega
      have htn : t < n := by omega
      have hN2r : (N2 : ℝ) ≤ n := by exact_mod_cast hN2n
      have hc2 : c * (N2 : ℝ) ^ 2 ≤ κ := by
        have h1 : N2 ≤ 2 ^ Rm := Nat.pow_le_pow_right (by norm_num) (min_le_right _ _)
        have h2 : (N2 : ℝ) ^ 2 ≤ (((2 ^ Rm : ℕ) : ℝ)) ^ 2 :=
          pow_le_pow_left₀ (by positivity) (by exact_mod_cast h1) 2
        nlinarith
      have hsplit := cubicSumW_add N2 t j a b c
      rw [← hnt] at hsplit
      have hbe : blockEvalC Rm E n j a b c =
          E R j a b c + unitPhase (a * (N2 : ℝ) + b * (N2 : ℝ) ^ 2 + c * (N2 : ℝ) ^ 3) *
            ∑ i ∈ Finset.range (j + 1), (j.choose i : ℂ) * ((N2 : ℂ) ^ (j - i)) *
              blockEvalC Rm E t i (a + 2 * b * N2 + 3 * c * (N2 : ℝ) ^ 2) (b + 3 * c * N2) c := by
        rw [blockEvalC, dif_neg hn]
      have hcnt : blockCountC Rm n = 1 + blockCountC Rm t := by
        rw [blockCountC, dif_neg hn]
      rw [hbe, hsplit]
      set ph := unitPhase (a * (N2 : ℝ) + b * (N2 : ℝ) ^ 2 + c * (N2 : ℝ) ^ 3) with hph
      set a' : ℝ := a + 2 * b * N2 + 3 * c * (N2 : ℝ) ^ 2
      set b' : ℝ := b + 3 * c * N2
      have e : E R j a b c + ph * ∑ i ∈ Finset.range (j + 1), (j.choose i : ℂ) * ((N2 : ℂ) ^ (j - i)) *
              blockEvalC Rm E t i a' b' c -
          (cubicSumW N2 j a b c + ph * ∑ i ∈ Finset.range (j + 1), (j.choose i : ℂ) * ((N2 : ℂ) ^ (j - i)) *
              cubicSumW t i a' b' c) =
          (E R j a b c - cubicSumW N2 j a b c) + ph * ∑ i ∈ Finset.range (j + 1),
            (j.choose i : ℂ) * ((N2 : ℂ) ^ (j - i)) *
              (blockEvalC Rm E t i a' b' c - cubicSumW t i a' b' c) := by
        simp only [mul_sub, Finset.sum_sub_distrib]
        ring
      rw [e]
      have h1 := hE R (min_le_right _ _) j hj a b c hc hcn
      have h1' : ‖E R j a b c - cubicSumW N2 j a b c‖ ≤ η * (N2 : ℝ) ^ j := h1
      have hphn : ‖ph‖ = 1 := unitPhase_norm _
      have h2 : ‖∑ i ∈ Finset.range (j + 1), (j.choose i : ℂ) * ((N2 : ℂ) ^ (j - i)) *
          (blockEvalC Rm E t i a' b' c - cubicSumW t i a' b' c)‖ ≤
          ∑ i ∈ Finset.range (j + 1), (j.choose i : ℝ) * (N2 : ℝ) ^ (j - i) *
            ((blockCountC Rm t : ℝ) * η * (t : ℝ) ^ i) := by
        refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun i hi => ?_))
        rw [norm_mul, norm_mul, norm_pow, Complex.norm_natCast, Complex.norm_natCast]
        exact mul_le_mul_of_nonneg_left (ih t htn i ((Nat.lt_succ_iff.1 (Finset.mem_range.1 hi)).trans hj) a' b' c hc hcn) (by positivity)
      have h3 : ∑ i ∈ Finset.range (j + 1), (j.choose i : ℝ) * (N2 : ℝ) ^ (j - i) *
            ((blockCountC Rm t : ℝ) * η * (t : ℝ) ^ i) =
          (blockCountC Rm t : ℝ) * η * ((N2 : ℝ) + t) ^ j := by
        rw [add_comm (N2 : ℝ) t, add_pow, Finset.mul_sum]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        ring
      have hnR : ((N2 : ℝ) + t) = n := by exact_mod_cast hnt.symm
      have hbc : (blockCountC Rm n : ℝ) = 1 + blockCountC Rm t := by
        rw [hcnt]; push_cast; ring
      have hpow : (N2 : ℝ) ^ j ≤ (n : ℝ) ^ j := pow_le_pow_left₀ (by positivity) hN2r j
      calc _ ≤ ‖E R j a b c - cubicSumW N2 j a b c‖ + ‖ph * ∑ i ∈ Finset.range (j + 1),
            (j.choose i : ℂ) * ((N2 : ℂ) ^ (j - i)) *
              (blockEvalC Rm E t i a' b' c - cubicSumW t i a' b' c)‖ := norm_add_le _ _
        _ ≤ η * (N2 : ℝ) ^ j + (blockCountC Rm t : ℝ) * η * ((N2 : ℝ) + t) ^ j := by
            rw [norm_mul, hphn, one_mul]
            exact add_le_add h1' (h2.trans h3.le)
        _ ≤ (blockCountC Rm n : ℝ) * η * (n : ℝ) ^ j := by
            rw [hnR, hbc]
            nlinarith [mul_le_mul_of_nonneg_left hpow hη]

theorem blockCountC_step (Rm n : ℕ) (hn : n ≠ 0) :
    blockCountC Rm n = 1 + blockCountC Rm (n - 2 ^ (min (Nat.log 2 n) Rm)) := by
  rw [blockCountC, dif_neg hn]

/-- Below `2^k` the capped count is at most `k`. -/
theorem blockCountC_lt_pow (Rm : ℕ) : ∀ n k : ℕ, k ≤ Rm → n < 2 ^ k → blockCountC Rm n ≤ k := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro k hkR hk
    by_cases hn : n = 0
    · subst hn; simp [blockCountC_zero]
    · rw [blockCountC_step Rm n hn]
      have hlog : Nat.log 2 n < k := Nat.log_lt_of_lt_pow hn hk
      set R := min (Nat.log 2 n) Rm with hR
      have hRle : R ≤ Nat.log 2 n := min_le_left _ _
      have hpos : 0 < 2 ^ R := by positivity
      have htn : n - 2 ^ R < n := by omega
      by_cases hcap : Nat.log 2 n ≤ Rm
      · have hRe : R = Nat.log 2 n := min_eq_left hcap
        have hlt : n < 2 ^ (Nat.log 2 n + 1) := Nat.lt_pow_succ_log_self (by norm_num) n
        have hge : 2 ^ (Nat.log 2 n) ≤ n := Nat.pow_log_le_self 2 hn
        have : n - 2 ^ R < 2 ^ (k - 1) := by
          rw [hRe]
          have : n - 2 ^ Nat.log 2 n < 2 ^ Nat.log 2 n := by rw [pow_succ] at hlt; omega
          exact lt_of_lt_of_le this (Nat.pow_le_pow_right (by norm_num) (by omega))
        have := ih _ htn (k - 1) (by omega) this
        omega
      · omega

/-- **Count of capped blocks**: at most `n / 2^Rm + Rm + 1`. -/
theorem blockCountC_le (Rm : ℕ) : ∀ n : ℕ, blockCountC Rm n ≤ n / 2 ^ Rm + Rm + 1 := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    by_cases hn : n = 0
    · subst hn; simp [blockCountC_zero]
    · by_cases hcap : Rm ≤ Nat.log 2 n
      · rw [blockCountC_step Rm n hn, min_eq_right hcap]
        have h2 : 2 ^ Rm ≤ n := le_trans (Nat.pow_le_pow_right (by norm_num) hcap)
          (Nat.pow_log_le_self 2 hn)
        have hpos : 0 < 2 ^ Rm := by positivity
        have := ih (n - 2 ^ Rm) (by omega)
        have hd : (n - 2 ^ Rm) / 2 ^ Rm + 1 = n / 2 ^ Rm := by
          have := Nat.add_div_right (n - 2 ^ Rm) hpos
          rw [Nat.sub_add_cancel h2] at this
          omega
        omega
      · have hlt : n < 2 ^ Rm := by
          have := Nat.log_lt_iff_lt_pow (b := 2) (by norm_num) hn |>.1 (by omega : Nat.log 2 n < Rm)
          exact this
        have := blockCountC_lt_pow Rm n Rm le_rfl hlt
        have := Nat.zero_le (n / 2 ^ Rm)
        omega

end ThreeTen
end DirichletDivisor
