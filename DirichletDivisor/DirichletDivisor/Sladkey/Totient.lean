module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

open Finset

/-!
# Average of `φ(b)/b`, and `∑_{b ≤ B} φ(b)/b² ≥ ½ ∑_{N < B} 1/N`

Elementary route (no Möbius): from `∑_{d ∣ n} φ(d) = n` we get
`∑_{d ≤ N} φ(d) ⌊N/d⌋ = N(N+1)/2`, hence `∑_{d ≤ N} φ(d)/d ≥ (N+1)/2`;
Abel summation then gives the harmonic-type lower bound.
-/

namespace DirichletDivisor
namespace Sladkey

theorem sum_Ioc_id_mul_two (N : ℕ) : (∑ n ∈ Ioc 0 N, n) * 2 = N * (N + 1) := by
  induction N with
  | zero => simp
  | succ k ih =>
    rw [Finset.sum_Ioc_succ_top (Nat.zero_le k), add_mul, ih]
    ring

theorem sum_totient_mul_div (N : ℕ) :
    ∑ d ∈ Ioc 0 N, Nat.totient d * (N / d) = ∑ n ∈ Ioc 0 N, n := by
  calc ∑ d ∈ Ioc 0 N, Nat.totient d * (N / d)
      = ∑ d ∈ Ioc 0 N, ∑ n ∈ (Ioc 0 N).filter (fun x => d ∣ x), Nat.totient d := by
        apply Finset.sum_congr rfl
        intro d _
        rw [Finset.sum_const, smul_eq_mul, Nat.Ioc_filter_dvd_card_eq_div, mul_comm]
    _ = ∑ n ∈ Ioc 0 N, ∑ d ∈ n.divisors, Nat.totient d := by
        refine Finset.sum_comm' ?_
        intro d n
        simp only [Finset.mem_filter, Finset.mem_Ioc, Nat.mem_divisors]
        constructor
        · rintro ⟨⟨h1, h2⟩, ⟨h3, h4⟩, h5⟩
          exact ⟨⟨h5, by omega⟩, h3, h4⟩
        · rintro ⟨⟨h1, h2⟩, h3, h4⟩
          exact ⟨⟨Nat.pos_of_dvd_of_pos h1 h3, (Nat.le_of_dvd h3 h1).trans h4⟩, ⟨h3, h4⟩, h1⟩
    _ = ∑ n ∈ Ioc 0 N, n := Finset.sum_congr rfl (fun n _ => Nat.sum_totient n)

/-- `A N = ∑_{d ≤ N} φ(d)/d`. -/
noncomputable def totA (N : ℕ) : ℝ := ∑ d ∈ Ioc 0 N, (Nat.totient d : ℝ) / d

theorem totA_nonneg (N : ℕ) : 0 ≤ totA N := by
  unfold totA
  exact Finset.sum_nonneg (fun d _ => by positivity)

theorem totA_succ (k : ℕ) :
    totA (k + 1) = totA k + (Nat.totient (k + 1) : ℝ) / ((k : ℝ) + 1) := by
  unfold totA
  rw [Finset.sum_Ioc_succ_top (Nat.zero_le k)]
  push_cast
  rfl

theorem totient_avg (N : ℕ) (hN : 1 ≤ N) : ((N : ℝ) + 1) / 2 ≤ totA N := by
  have h := sum_totient_mul_div N
  have h2 := sum_Ioc_id_mul_two N
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have key : (∑ n ∈ Ioc 0 N, (n : ℝ)) =
      ∑ d ∈ Ioc 0 N, (Nat.totient d : ℝ) * ((N / d : ℕ) : ℝ) := by
    have := congrArg (Nat.cast (R := ℝ)) h.symm
    push_cast at this
    exact this
  have e1 : (∑ n ∈ Ioc 0 N, (n : ℝ)) * 2 = N * (N + 1) := by
    have := congrArg (Nat.cast (R := ℝ)) h2
    push_cast at this
    exact this
  have hle : ∑ d ∈ Ioc 0 N, (Nat.totient d : ℝ) * ((N / d : ℕ) : ℝ) ≤
      ∑ d ∈ Ioc 0 N, (N : ℝ) * ((Nat.totient d : ℝ) / d) := by
    apply Finset.sum_le_sum
    intro d _
    calc (Nat.totient d : ℝ) * ((N / d : ℕ) : ℝ)
        ≤ (Nat.totient d : ℝ) * ((N : ℝ) / d) :=
          mul_le_mul_of_nonneg_left Nat.cast_div_le (Nat.cast_nonneg _)
      _ = (N : ℝ) * ((Nat.totient d : ℝ) / d) := by ring
  rw [← Finset.mul_sum] at hle
  have h3 : (N : ℝ) * (((N : ℝ) + 1) / 2) ≤ N * totA N := by
    unfold totA
    linarith
  exact le_of_mul_le_mul_left h3 hN'

/-- Abel summation: `∑_{b ≤ B+1} (φ(b)/b)/b = A(B+1)/(B+1) + ∑_{N ≤ B} A(N)/(N(N+1))`. -/
theorem abel_totient (B : ℕ) :
    ∑ b ∈ Ioc 0 (B + 1), (Nat.totient b : ℝ) / b / b =
      totA (B + 1) / ((B : ℝ) + 1) + ∑ N ∈ Ioc 0 B, totA N / ((N : ℝ) * (N + 1)) := by
  induction B with
  | zero =>
    rw [Finset.sum_Ioc_succ_top (Nat.zero_le 0)]
    simp [totA]
  | succ k ih =>
    rw [Finset.sum_Ioc_succ_top (Nat.zero_le (k + 1)), ih,
      Finset.sum_Ioc_succ_top (Nat.zero_le k), totA_succ (k + 1)]
    push_cast
    have hk : (0 : ℝ) < (k : ℝ) + 1 := by positivity
    have hk2 : (0 : ℝ) < (k : ℝ) + 1 + 1 := by positivity
    field_simp
    ring

theorem totient_sum_lower (B : ℕ) :
    (1 / 2 : ℝ) * ∑ N ∈ Ioc 0 B, (1 : ℝ) / N ≤
      ∑ b ∈ Ioc 0 (B + 1), (Nat.totient b : ℝ) / b / b := by
  rw [abel_totient]
  have h0 : 0 ≤ totA (B + 1) / ((B : ℝ) + 1) := by
    have := totA_nonneg (B + 1)
    positivity
  have hsum : (1 / 2 : ℝ) * ∑ N ∈ Ioc 0 B, (1 : ℝ) / N ≤
      ∑ N ∈ Ioc 0 B, totA N / ((N : ℝ) * (N + 1)) := by
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro N hN
    have hN1 : 1 ≤ N := (Finset.mem_Ioc.1 hN).1
    have hN0 : (0 : ℝ) < N := by exact_mod_cast hN1
    have h := totient_avg N hN1
    have : 1 / 2 * (1 / (N : ℝ)) = 1 / (2 * N) := by ring
    rw [this, div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_nonneg (sub_nonneg.2 h) hN0.le]
  linarith

theorem log_le_harmonic' (M : ℕ) : Real.log ((M : ℝ) + 1) ≤ ∑ N ∈ Ioc 0 M, (1 : ℝ) / N := by
  induction M with
  | zero => simp
  | succ k ih =>
    rw [Finset.sum_Ioc_succ_top (Nat.zero_le k)]
    push_cast
    have hk : (0 : ℝ) < (k : ℝ) + 1 := by positivity
    have hlog : Real.log ((k : ℝ) + 1 + 1) - Real.log ((k : ℝ) + 1) ≤ 1 / ((k : ℝ) + 1) := by
      rw [← Real.log_div (by positivity) (by positivity)]
      calc Real.log (((k : ℝ) + 1 + 1) / ((k : ℝ) + 1))
          ≤ ((k : ℝ) + 1 + 1) / ((k : ℝ) + 1) - 1 := Real.log_le_sub_one_of_pos (by positivity)
        _ = 1 / ((k : ℝ) + 1) := by field_simp; ring
    linarith

/-- `∑_{b ≤ B+1} φ(b)/b² ≥ ½ log (B+1)`. -/
theorem totient_log_lower (B : ℕ) :
    (1 / 2 : ℝ) * Real.log ((B : ℝ) + 1) ≤
      ∑ b ∈ Ioc 0 (B + 1), (Nat.totient b : ℝ) / b / b :=
  le_trans (mul_le_mul_of_nonneg_left (log_le_harmonic' B) (by norm_num))
    (totient_sum_lower B)

end Sladkey
end DirichletDivisor
