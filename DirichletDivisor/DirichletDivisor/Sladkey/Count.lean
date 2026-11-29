module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: the counting estimates behind the `n^(1/3) log n` bound

Pure analysis, no Farey data.  Theorem 1 of `spine_accounting.pdf` ends with

* `#{(a,b) : b ≤ a, ab ≤ N} ≤ N (1 + ½ ln N)`,
* `∑_{b ≤ a, ab ≤ N} (ab)^(-1/2) ≤ 2 √N (1 + ½ ln N)`,

and combines them into `∑ (√(N/(ab)) + 3) ≤ 5 N (1 + ½ ln N)`.
The index set is a sigma type `(b, a)` with `b ≤ √N` and `b ≤ a ≤ N / b`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- `∑_{a=1}^{M} a^(-1/2) ≤ 2 √M`. -/
theorem sum_inv_sqrt_le (M : ℕ) :
    ∑ a ∈ Icc 1 M, 1 / Real.sqrt (a : ℝ) ≤ 2 * Real.sqrt (M : ℝ) := by
  induction M with
  | zero => simp
  | succ k ih =>
    rw [Finset.sum_Icc_succ_top (by omega)]
    have hx : 0 < Real.sqrt ((k + 1 : ℕ) : ℝ) := Real.sqrt_pos.2 (by positivity)
    have hx2 : Real.sqrt ((k + 1 : ℕ) : ℝ) ^ 2 = (k : ℝ) + 1 := by
      rw [Real.sq_sqrt (by positivity)]; push_cast; ring
    have hy2 : Real.sqrt (k : ℝ) ^ 2 = k := Real.sq_sqrt (by positivity)
    have key : 1 ≤ 2 * Real.sqrt ((k + 1 : ℕ) : ℝ) *
        (Real.sqrt ((k + 1 : ℕ) : ℝ) - Real.sqrt (k : ℝ)) := by
      nlinarith [sq_nonneg (Real.sqrt ((k + 1 : ℕ) : ℝ) - Real.sqrt (k : ℝ))]
    have step : 1 / Real.sqrt ((k + 1 : ℕ) : ℝ)
        ≤ 2 * Real.sqrt ((k + 1 : ℕ) : ℝ) - 2 * Real.sqrt (k : ℝ) := by
      rw [div_le_iff₀ hx]; nlinarith [key]
    linarith

/-- `∑_{b=1}^{s} 1/b = H_s` (as a real number). -/
theorem sum_Icc_inv_eq_harmonic (s : ℕ) :
    ∑ b ∈ Icc 1 s, (1 : ℝ) / b = (harmonic s : ℝ) := by
  induction s with
  | zero => simp
  | succ k ih =>
    rw [Finset.sum_Icc_succ_top (by omega), ih, harmonic_succ]
    push_cast
    ring

theorem sum_inv_Icc_le (s : ℕ) : ∑ b ∈ Icc 1 s, (1 : ℝ) / b ≤ 1 + Real.log s := by
  rw [sum_Icc_inv_eq_harmonic]
  exact harmonic_le_one_add_log s

theorem log_sqrt_nat_le (N : ℕ) (hN : 1 ≤ N) :
    Real.log ((Nat.sqrt N : ℕ) : ℝ) ≤ Real.log (N : ℝ) / 2 := by
  have hs : (0 : ℝ) < ((Nat.sqrt N : ℕ) : ℝ) := by exact_mod_cast Nat.sqrt_pos.2 hN
  calc Real.log ((Nat.sqrt N : ℕ) : ℝ) ≤ Real.log (Real.sqrt (N : ℝ)) :=
        Real.log_le_log hs Real.nat_sqrt_le_real_sqrt
    _ = Real.log (N : ℝ) / 2 := Real.log_sqrt (Nat.cast_nonneg N)

/-- Index set of the primitive vectors `(a,b)` with `b ≤ a`, `ab ≤ N`, stored as `⟨b, a⟩`. -/
def pairs (N : ℕ) : Finset (Σ _ : ℕ, ℕ) :=
  (Icc 1 (Nat.sqrt N)).sigma (fun b => Icc b (N / b))

theorem mem_pairs {N a b : ℕ} :
    (⟨b, a⟩ : Σ _ : ℕ, ℕ) ∈ pairs N ↔ 1 ≤ b ∧ b ≤ a ∧ a * b ≤ N := by
  simp only [pairs, Finset.mem_sigma, Finset.mem_Icc]
  constructor
  · rintro ⟨⟨h1, _⟩, h3, h4⟩
    exact ⟨h1, h3, (Nat.le_div_iff_mul_le (by omega : 0 < b)).1 h4⟩
  · rintro ⟨h1, h2, h3⟩
    refine ⟨⟨h1, Nat.le_sqrt.2 ((Nat.mul_le_mul_right b h2).trans h3)⟩, h2, ?_⟩
    exact (Nat.le_div_iff_mul_le (by omega : 0 < b)).2 h3

/-- `#{b ≤ a, ab ≤ N} ≤ N (1 + ½ ln N)`. -/
theorem card_pairs_le (N : ℕ) (hN : 1 ≤ N) :
    ((pairs N).card : ℝ) ≤ N * (1 + Real.log N / 2) := by
  rw [pairs, Finset.card_sigma, Nat.cast_sum]
  calc (∑ b ∈ Icc 1 (Nat.sqrt N), (((Icc b (N / b)).card : ℕ) : ℝ))
      ≤ ∑ b ∈ Icc 1 (Nat.sqrt N), (N : ℝ) * (1 / b) := by
        apply Finset.sum_le_sum
        intro b hb
        have hb1 : 1 ≤ b := (Finset.mem_Icc.1 hb).1
        rw [Nat.card_Icc]
        calc ((N / b + 1 - b : ℕ) : ℝ) ≤ ((N / b : ℕ) : ℝ) := by
              exact_mod_cast (by generalize N / b = t; omega : N / b + 1 - b ≤ N / b)
          _ ≤ (N : ℝ) / b := Nat.cast_div_le
          _ = (N : ℝ) * (1 / b) := by ring
    _ = N * ∑ b ∈ Icc 1 (Nat.sqrt N), (1 : ℝ) / b := by rw [← Finset.mul_sum]
    _ ≤ N * (1 + Real.log N / 2) := by
        apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg N)
        linarith [sum_inv_Icc_le (Nat.sqrt N), log_sqrt_nat_le N hN]

/-- `∑_{b ≤ a, ab ≤ N} (ab)^(-1/2) ≤ 2 √N (1 + ½ ln N)`. -/
theorem sum_pairs_inv_sqrt_le (N : ℕ) (hN : 1 ≤ N) :
    ∑ x ∈ pairs N, 1 / Real.sqrt ((x.2 : ℝ) * (x.1 : ℝ))
      ≤ 2 * Real.sqrt (N : ℝ) * (1 + Real.log N / 2) := by
  rw [pairs, Finset.sum_sigma]
  calc ∑ b ∈ Icc 1 (Nat.sqrt N), ∑ a ∈ Icc b (N / b), 1 / Real.sqrt ((a : ℝ) * b)
      ≤ ∑ b ∈ Icc 1 (Nat.sqrt N), 2 * Real.sqrt (N : ℝ) * (1 / b) := by
        apply Finset.sum_le_sum
        intro b hb
        have hb1 : 1 ≤ b := (Finset.mem_Icc.1 hb).1
        have hbpos : (0 : ℝ) < b := by exact_mod_cast hb1
        have hsb : 0 < Real.sqrt (b : ℝ) := Real.sqrt_pos.2 hbpos
        have h1 : ∑ a ∈ Icc b (N / b), 1 / Real.sqrt ((a : ℝ) * b)
            = (1 / Real.sqrt (b : ℝ)) * ∑ a ∈ Icc b (N / b), 1 / Real.sqrt (a : ℝ) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Real.sqrt_mul (Nat.cast_nonneg a)]
          ring
        have h2 : ∑ a ∈ Icc b (N / b), 1 / Real.sqrt (a : ℝ)
            ≤ 2 * Real.sqrt ((N / b : ℕ) : ℝ) :=
          (Finset.sum_le_sum_of_subset_of_nonneg (Finset.Icc_subset_Icc_left hb1)
            (fun a _ _ => by positivity)).trans (sum_inv_sqrt_le _)
        have h3 : Real.sqrt ((N / b : ℕ) : ℝ) ≤ Real.sqrt (N : ℝ) / Real.sqrt (b : ℝ) := by
          rw [← Real.sqrt_div (Nat.cast_nonneg N)]
          exact Real.sqrt_le_sqrt Nat.cast_div_le
        rw [h1]
        calc (1 / Real.sqrt (b : ℝ)) * ∑ a ∈ Icc b (N / b), 1 / Real.sqrt (a : ℝ)
            ≤ (1 / Real.sqrt (b : ℝ)) * (2 * Real.sqrt ((N / b : ℕ) : ℝ)) :=
              mul_le_mul_of_nonneg_left h2 (by positivity)
          _ ≤ (1 / Real.sqrt (b : ℝ)) * (2 * (Real.sqrt (N : ℝ) / Real.sqrt (b : ℝ))) :=
              mul_le_mul_of_nonneg_left (by linarith [h3]) (by positivity)
          _ = 2 * Real.sqrt (N : ℝ) / (Real.sqrt (b : ℝ) * Real.sqrt (b : ℝ)) := by ring
          _ = 2 * Real.sqrt (N : ℝ) * (1 / b) := by
              rw [Real.mul_self_sqrt hbpos.le]; ring
    _ = 2 * Real.sqrt (N : ℝ) * ∑ b ∈ Icc 1 (Nat.sqrt N), (1 : ℝ) / b := by
        rw [← Finset.mul_sum]
    _ ≤ 2 * Real.sqrt (N : ℝ) * (1 + Real.log N / 2) := by
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        linarith [sum_inv_Icc_le (Nat.sqrt N), log_sqrt_nat_le N hN]

/-- **Theorem 1, summation step.**  `∑_{b ≤ a, ab ≤ N} (√(N/(ab)) + 3) ≤ 5 N (1 + ½ ln N)`. -/
theorem spine_sum_bound (N : ℕ) (hN : 1 ≤ N) :
    ∑ x ∈ pairs N, (Real.sqrt ((N : ℝ) / ((x.2 : ℝ) * (x.1 : ℝ))) + 3)
      ≤ 5 * N * (1 + Real.log N / 2) := by
  have hc := card_pairs_le N hN
  have hs := sum_pairs_inv_sqrt_le N hN
  rw [Finset.sum_add_distrib]
  have e1 : ∑ x ∈ pairs N, Real.sqrt ((N : ℝ) / ((x.2 : ℝ) * (x.1 : ℝ)))
      = Real.sqrt (N : ℝ) * ∑ x ∈ pairs N, 1 / Real.sqrt ((x.2 : ℝ) * (x.1 : ℝ)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [Real.sqrt_div (Nat.cast_nonneg N)]
    ring
  have e2 : ∑ x ∈ pairs N, (3 : ℝ) = 3 * ((pairs N).card : ℝ) := by
    rw [Finset.sum_const, nsmul_eq_mul]; ring
  rw [e1, e2]
  have hNN : Real.sqrt (N : ℝ) * Real.sqrt (N : ℝ) = N := Real.mul_self_sqrt (Nat.cast_nonneg N)
  have h4 := mul_le_mul_of_nonneg_left hs (Real.sqrt_nonneg (N : ℝ))
  have h5 : Real.sqrt (N : ℝ) * (2 * Real.sqrt (N : ℝ) * (1 + Real.log N / 2))
      = 2 * N * (1 + Real.log N / 2) := by
    calc Real.sqrt (N : ℝ) * (2 * Real.sqrt (N : ℝ) * (1 + Real.log N / 2))
        = 2 * (Real.sqrt (N : ℝ) * Real.sqrt (N : ℝ)) * (1 + Real.log N / 2) := by ring
      _ = 2 * N * (1 + Real.log N / 2) := by rw [hNN]
  linarith

end Sladkey
end DirichletDivisor
