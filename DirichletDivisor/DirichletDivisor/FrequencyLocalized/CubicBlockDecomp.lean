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

end ThreeTen
end DirichletDivisor
