module

public import DirichletDivisor.FrequencyLocalized.MordellEntire

@[expose] public section

set_option linter.style.whitespace false

/-!
# Truncation of the entire series for `E(σ,v)`

With `w = π v² / σ` and `t_n = (2π|v|)^n / n! · M_n(σ)` (the norms of the series terms), the
moment recursion gives `t_{n+2} = 2w/(n+2) · t_n`.  Hence for `J ≥ 2w` the terms beyond `2J` decay
by a factor `≤ 1/2` every two steps, and

  `‖E(σ,v) − Σ_{n<2J} term_n‖ ≤ (16/3) · max(t_{2J}, t_{2J+1})`   (`mordellE_trunc`).
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Set

theorem gaussMoment_nonneg (σ : ℝ) (n : ℕ) : 0 ≤ gaussMoment σ n := by
  unfold gaussMoment
  refine setIntegral_nonneg measurableSet_Ioi (fun y hy => ?_)
  have hy0 : 0 ≤ y := le_of_lt hy
  positivity

/-- Norm of the `n`-th term. -/
noncomputable def mordellTN (σ v : ℝ) (n : ℕ) : ℝ :=
  (2 * Real.pi * |v|) ^ n / (n.factorial : ℝ) * gaussMoment σ n

/-- The scale parameter `w = π v² / σ`. -/
noncomputable def mordellW (σ v : ℝ) : ℝ := Real.pi * v ^ 2 / σ

theorem mordellTN_nonneg (σ v : ℝ) (n : ℕ) : 0 ≤ mordellTN σ v n := by
  unfold mordellTN
  have := gaussMoment_nonneg σ n
  positivity

theorem norm_mordellSeriesTerm (σ v : ℝ) (n : ℕ) :
    ‖(mordellLin v) ^ n / ((n.factorial : ℕ) : ℂ) * (gaussMoment σ n : ℂ)‖ =
      mordellTN σ v n := by
  rw [norm_mul, norm_div, norm_pow, Complex.norm_natCast, Complex.norm_real,
    Real.norm_of_nonneg (gaussMoment_nonneg σ n), mordellLin_norm]
  rfl

theorem mordellTN_succ_succ (σ v : ℝ) (hσ : 0 < σ) (n : ℕ) :
    mordellTN σ v (n + 2) = 2 * mordellW σ v / ((n : ℝ) + 2) * mordellTN σ v n := by
  unfold mordellTN mordellW
  rw [gaussMoment_succ_succ σ hσ n]
  have hf : (n + 2).factorial = (n + 2) * ((n + 1) * n.factorial) := by
    rw [Nat.factorial_succ, Nat.factorial_succ]
    ring
  have hv : v ^ 2 = |v| ^ 2 := (sq_abs v).symm
  rw [hf, hv]
  have hp : Real.pi ≠ 0 := Real.pi_ne_zero
  have hσ' : σ ≠ 0 := hσ.ne'
  have hf0 : (n.factorial : ℝ) ≠ 0 := by positivity
  push_cast
  field_simp
  ring

theorem mordellTN_tail_step (σ v : ℝ) (hσ : 0 < σ) (J : ℕ)
    (hJ : 2 * mordellW σ v ≤ J) (m : ℕ) :
    mordellTN σ v (m + 2 + 2 * J) ≤ mordellTN σ v (m + 2 * J) / 2 := by
  have h := mordellTN_succ_succ σ v hσ (m + 2 * J)
  have hrw : m + 2 + 2 * J = (m + 2 * J) + 2 := by ring
  rw [hrw, h]
  have hW : 0 ≤ mordellW σ v := by
    unfold mordellW
    positivity
  have hpos : (0 : ℝ) < ((m + 2 * J : ℕ) : ℝ) + 2 := by positivity
  have hratio : 2 * mordellW σ v / (((m + 2 * J : ℕ) : ℝ) + 2) ≤ 1 / 2 := by
    rw [div_le_div_iff₀ hpos (by norm_num)]
    push_cast
    have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg m
    nlinarith
  have hnn := mordellTN_nonneg σ v (m + 2 * J)
  calc 2 * mordellW σ v / (((m + 2 * J : ℕ) : ℝ) + 2) * mordellTN σ v (m + 2 * J)
      ≤ 1 / 2 * mordellTN σ v (m + 2 * J) := mul_le_mul_of_nonneg_right hratio hnn
    _ = mordellTN σ v (m + 2 * J) / 2 := by ring

/-- Geometric domination of the tail. -/
theorem mordellTN_tail_bound (σ v : ℝ) (hσ : 0 < σ) (J : ℕ)
    (hJ : 2 * mordellW σ v ≤ J) (m : ℕ) :
    mordellTN σ v (m + 2 * J) ≤
      4 / 3 * max (mordellTN σ v (2 * J)) (mordellTN σ v (1 + 2 * J)) * (3 / 4 : ℝ) ^ m := by
  set M := max (mordellTN σ v (2 * J)) (mordellTN σ v (1 + 2 * J)) with hM
  have hM0 : mordellTN σ v (2 * J) ≤ M := le_max_left _ _
  have hM1 : mordellTN σ v (1 + 2 * J) ≤ M := le_max_right _ _
  have hMnn : 0 ≤ M := le_trans (mordellTN_nonneg σ v _) hM0
  have key : ∀ m : ℕ, mordellTN σ v (m + 2 * J) ≤ 4 / 3 * M * (3 / 4 : ℝ) ^ m ∧
      mordellTN σ v (m + 1 + 2 * J) ≤ 4 / 3 * M * (3 / 4 : ℝ) ^ (m + 1) := by
    intro m
    induction m with
    | zero =>
      refine ⟨?_, ?_⟩
      · simp only [zero_add, pow_zero, mul_one]
        linarith
      · simp only [zero_add, pow_one]
        linarith
    | succ m ih =>
      refine ⟨?_, ?_⟩
      · rw [show m + 1 + 2 * J = m + 1 + 2 * J from rfl]
        exact ih.2
      · have hstep := mordellTN_tail_step σ v hσ J hJ m
        have hrw : m + 1 + 1 + 2 * J = m + 2 + 2 * J := by ring
        rw [hrw]
        have hp : (0 : ℝ) ≤ (3 / 4 : ℝ) ^ m := by positivity
        calc mordellTN σ v (m + 2 + 2 * J) ≤ mordellTN σ v (m + 2 * J) / 2 := hstep
          _ ≤ 4 / 3 * M * (3 / 4 : ℝ) ^ m / 2 := by
              have := ih.1
              linarith
          _ ≤ 4 / 3 * M * (3 / 4 : ℝ) ^ (m + 1 + 1) := by
              have : (3 / 4 : ℝ) ^ (m + 1 + 1) = (3 / 4) ^ m * (9 / 16) := by ring
              rw [this]
              have h43 : 0 ≤ 4 / 3 * M := by positivity
              nlinarith [mul_nonneg h43 hp]
  exact (key m).1

/-- **Truncation bound for the entire series.** -/
theorem mordellE_trunc (σ v : ℝ) (hσ : 0 < σ) (J : ℕ) (hJ : 2 * mordellW σ v ≤ J) :
    ‖mordellE σ v -
        ∑ n ∈ Finset.range (2 * J),
          (mordellLin v) ^ n / ((n.factorial : ℕ) : ℂ) * (gaussMoment σ n : ℂ)‖ ≤
      16 / 3 * max (mordellTN σ v (2 * J)) (mordellTN σ v (1 + 2 * J)) := by
  have hs := hasSum_mordellE σ v hσ
  set f : ℕ → ℂ := fun n =>
    (mordellLin v) ^ n / ((n.factorial : ℕ) : ℂ) * (gaussMoment σ n : ℂ) with hf
  have hsplit := sum_add_tsum_nat_add (2 * J) hs.summable
  have hE : mordellE σ v = ∑ n ∈ Finset.range (2 * J), f n + ∑' m, f (m + 2 * J) := by
    rw [hsplit]
    exact hs.tsum_eq.symm
  rw [hE, add_sub_cancel_left]
  set M := max (mordellTN σ v (2 * J)) (mordellTN σ v (1 + 2 * J)) with hM
  have hgeo : HasSum (fun m : ℕ => 4 / 3 * M * (3 / 4 : ℝ) ^ m) (4 / 3 * M * 4) := by
    have h := hasSum_geometric_of_lt_one (r := (3 / 4 : ℝ)) (by norm_num) (by norm_num)
    have h' := h.mul_left (4 / 3 * M)
    convert h' using 1
    norm_num
  have hb : ∀ m, ‖f (m + 2 * J)‖ ≤ 4 / 3 * M * (3 / 4 : ℝ) ^ m := by
    intro m
    rw [hf]
    simp only
    rw [norm_mordellSeriesTerm]
    exact mordellTN_tail_bound σ v hσ J hJ m
  have := tsum_of_norm_bounded hgeo hb
  calc ‖∑' m, f (m + 2 * J)‖ ≤ 4 / 3 * M * 4 := this
    _ = 16 / 3 * M := by ring

end ThreeTen
end DirichletDivisor
