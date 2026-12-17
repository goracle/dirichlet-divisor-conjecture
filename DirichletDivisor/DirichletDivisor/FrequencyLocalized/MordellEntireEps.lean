module

public import DirichletDivisor.FrequencyLocalized.MordellEntireTrunc

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit accuracy of the truncated entire series

`t_{2j} = t_0 w^j/j!` and `t_{2j+1} ≤ t_1 w^j/j!` (with `w = πv²/σ`), and for `J = ⌈2w⌉ + m`
one has `w^J/J! ≤ e^w 2^{-m}`.  Therefore

  `‖E(σ,v) − Σ_{n<2J} term_n‖ ≤ (16/3) · A · e^w · 2^{-m}`,  `A = max(1/(2√σ), |v|/σ)`

(`mordellE_trunc_eps`).  Taking `m ≈ log₂(1/ε) + w/ln 2 + O(1)` gives accuracy `ε`; all that is
needed numerically is `O(w + log(1/ε))` terms and `O(w + log(1/ε))` bits of working precision.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Set

theorem mordellW_nonneg (σ v : ℝ) (hσ : 0 < σ) : 0 ≤ mordellW σ v := by
  unfold mordellW
  positivity

theorem mordellTN_zero (σ v : ℝ) (hσ : 0 < σ) :
    mordellTN σ v 0 = 1 / (2 * Real.sqrt σ) := by
  simp [mordellTN, gaussMoment_zero σ hσ]

theorem mordellTN_one (σ v : ℝ) (hσ : 0 < σ) : mordellTN σ v 1 = |v| / σ := by
  unfold mordellTN
  rw [gaussMoment_one σ hσ, pow_one, Nat.factorial_one]
  have hp : Real.pi ≠ 0 := Real.pi_ne_zero
  have hσ' : σ ≠ 0 := hσ.ne'
  push_cast
  field_simp

theorem mordellTN_even (σ v : ℝ) (hσ : 0 < σ) (j : ℕ) :
    mordellTN σ v (2 * j) = mordellTN σ v 0 * (mordellW σ v ^ j / (j.factorial : ℝ)) := by
  induction j with
  | zero => simp
  | succ j ih =>
    have h2 : 2 * (j + 1) = 2 * j + 2 := by ring
    rw [h2, mordellTN_succ_succ σ v hσ, ih, Nat.factorial_succ]
    push_cast
    have hf : (j.factorial : ℝ) ≠ 0 := by positivity
    field_simp
    ring

theorem mordellTN_odd (σ v : ℝ) (hσ : 0 < σ) (j : ℕ) :
    mordellTN σ v (2 * j + 1) ≤
      mordellTN σ v 1 * (mordellW σ v ^ j / (j.factorial : ℝ)) := by
  have hw := mordellW_nonneg σ v hσ
  induction j with
  | zero => simp
  | succ j ih =>
    have h2 : 2 * (j + 1) + 1 = (2 * j + 1) + 2 := by ring
    rw [h2, mordellTN_succ_succ σ v hσ]
    have hc : 2 * mordellW σ v / (((2 * j + 1 : ℕ) : ℝ) + 2) ≤ mordellW σ v / ((j : ℝ) + 1) := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      push_cast
      nlinarith [hw]
    have hnn := mordellTN_nonneg σ v (2 * j + 1)
    have hpos : 0 ≤ mordellTN σ v 1 * (mordellW σ v ^ j / (j.factorial : ℝ)) := by
      have := mordellTN_nonneg σ v 1
      positivity
    calc 2 * mordellW σ v / (((2 * j + 1 : ℕ) : ℝ) + 2) * mordellTN σ v (2 * j + 1)
        ≤ mordellW σ v / ((j : ℝ) + 1) * mordellTN σ v (2 * j + 1) :=
          mul_le_mul_of_nonneg_right hc hnn
      _ ≤ mordellW σ v / ((j : ℝ) + 1) *
            (mordellTN σ v 1 * (mordellW σ v ^ j / (j.factorial : ℝ))) :=
          mul_le_mul_of_nonneg_left ih (by positivity)
      _ = mordellTN σ v 1 * (mordellW σ v ^ (j + 1) / ((j + 1).factorial : ℝ)) := by
          rw [Nat.factorial_succ]
          push_cast
          have hf : (j.factorial : ℝ) ≠ 0 := by positivity
          field_simp
          ring

/-- The common amplitude. -/
noncomputable def mordellAmp (σ v : ℝ) : ℝ := max (1 / (2 * Real.sqrt σ)) (|v| / σ)

theorem mordellTN_even_le (σ v : ℝ) (hσ : 0 < σ) (j : ℕ) :
    mordellTN σ v (2 * j) ≤ mordellAmp σ v * (mordellW σ v ^ j / (j.factorial : ℝ)) := by
  rw [mordellTN_even σ v hσ, mordellTN_zero σ v hσ]
  have hw := mordellW_nonneg σ v hσ
  have : 0 ≤ mordellW σ v ^ j / (j.factorial : ℝ) := by positivity
  exact mul_le_mul_of_nonneg_right (le_max_left _ _) this

theorem mordellTN_odd_le (σ v : ℝ) (hσ : 0 < σ) (j : ℕ) :
    mordellTN σ v (2 * j + 1) ≤ mordellAmp σ v * (mordellW σ v ^ j / (j.factorial : ℝ)) := by
  refine (mordellTN_odd σ v hσ j).trans ?_
  rw [mordellTN_one σ v hσ]
  have hw := mordellW_nonneg σ v hσ
  have : 0 ≤ mordellW σ v ^ j / (j.factorial : ℝ) := by positivity
  exact mul_le_mul_of_nonneg_right (le_max_right _ _) this

/-- Halving of `w^J/J!` beyond `2w`. -/
theorem pow_div_factorial_halving (w : ℝ) (hw : 0 ≤ w) (J0 : ℕ) (hJ0 : 2 * w ≤ J0) (m : ℕ) :
    w ^ (J0 + m) / ((J0 + m).factorial : ℝ) ≤ (1 / 2 : ℝ) ^ m * (w ^ J0 / (J0.factorial : ℝ)) := by
  induction m with
  | zero => simp
  | succ m ih =>
    have hpos : (0 : ℝ) < ((J0 + m : ℕ) : ℝ) + 1 := by positivity
    have hstep : w ^ (J0 + (m + 1)) / ((J0 + (m + 1)).factorial : ℝ) =
        w / (((J0 + m : ℕ) : ℝ) + 1) * (w ^ (J0 + m) / ((J0 + m).factorial : ℝ)) := by
      have e : J0 + (m + 1) = (J0 + m) + 1 := by ring
      rw [e, Nat.factorial_succ]
      push_cast
      have hf : (((J0 + m : ℕ)).factorial : ℝ) ≠ 0 := by positivity
      field_simp
      ring
    have hr : w / (((J0 + m : ℕ) : ℝ) + 1) ≤ 1 / 2 := by
      rw [div_le_div_iff₀ hpos (by norm_num)]
      push_cast
      have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg m
      nlinarith
    have hnn : 0 ≤ w ^ (J0 + m) / ((J0 + m).factorial : ℝ) := by positivity
    rw [hstep]
    calc w / (((J0 + m : ℕ) : ℝ) + 1) * (w ^ (J0 + m) / ((J0 + m).factorial : ℝ))
        ≤ 1 / 2 * (w ^ (J0 + m) / ((J0 + m).factorial : ℝ)) :=
          mul_le_mul_of_nonneg_right hr hnn
      _ ≤ 1 / 2 * ((1 / 2 : ℝ) ^ m * (w ^ J0 / (J0.factorial : ℝ))) :=
          mul_le_mul_of_nonneg_left ih (by norm_num)
      _ = (1 / 2 : ℝ) ^ (m + 1) * (w ^ J0 / (J0.factorial : ℝ)) := by ring

/-- **Accuracy of the truncated entire series.** With `J = ⌈2w⌉ + m`. -/
theorem mordellE_trunc_eps (σ v : ℝ) (hσ : 0 < σ) (m : ℕ) :
    ‖mordellE σ v -
        ∑ n ∈ Finset.range (2 * (⌈2 * mordellW σ v⌉₊ + m)),
          (mordellLin v) ^ n / ((n.factorial : ℕ) : ℂ) * (gaussMoment σ n : ℂ)‖ ≤
      16 / 3 * mordellAmp σ v * Real.exp (mordellW σ v) * (1 / 2 : ℝ) ^ m := by
  have hw := mordellW_nonneg σ v hσ
  set J0 := ⌈2 * mordellW σ v⌉₊ with hJ0
  have hJ0le : 2 * mordellW σ v ≤ J0 := Nat.le_ceil _
  have hJ : 2 * mordellW σ v ≤ ((J0 + m : ℕ) : ℝ) := by
    push_cast
    have : (0 : ℝ) ≤ m := Nat.cast_nonneg m
    linarith
  refine (mordellE_trunc σ v hσ (J0 + m) hJ).trans ?_
  have hA : 0 ≤ mordellAmp σ v := le_trans (mordellTN_nonneg σ v 0) (by
    rw [mordellTN_zero σ v hσ]; exact le_max_left _ _)
  have hhalf := pow_div_factorial_halving (mordellW σ v) hw J0 hJ0le m
  have hexp : mordellW σ v ^ J0 / (J0.factorial : ℝ) ≤ Real.exp (mordellW σ v) :=
    Real.pow_div_factorial_le_exp _ hw J0
  have hbase : mordellW σ v ^ (J0 + m) / ((J0 + m).factorial : ℝ) ≤
      Real.exp (mordellW σ v) * (1 / 2 : ℝ) ^ m := by
    calc _ ≤ (1 / 2 : ℝ) ^ m * (mordellW σ v ^ J0 / (J0.factorial : ℝ)) := hhalf
      _ ≤ (1 / 2 : ℝ) ^ m * Real.exp (mordellW σ v) :=
          mul_le_mul_of_nonneg_left hexp (by positivity)
      _ = _ := by ring
  have h1 := mordellTN_even_le σ v hσ (J0 + m)
  have h2 : mordellTN σ v (1 + 2 * (J0 + m)) ≤
      mordellAmp σ v * (mordellW σ v ^ (J0 + m) / ((J0 + m).factorial : ℝ)) := by
    have := mordellTN_odd_le σ v hσ (J0 + m)
    rwa [add_comm 1] 
  have hmax : max (mordellTN σ v (2 * (J0 + m))) (mordellTN σ v (1 + 2 * (J0 + m))) ≤
      mordellAmp σ v * (Real.exp (mordellW σ v) * (1 / 2 : ℝ) ^ m) := by
    refine max_le ?_ ?_
    · exact h1.trans (mul_le_mul_of_nonneg_left hbase hA)
    · exact h2.trans (mul_le_mul_of_nonneg_left hbase hA)
  have hfin : (2 : ℕ) * (J0 + m) = 2 * (J0 + m) := rfl
  calc 16 / 3 * max (mordellTN σ v (2 * (J0 + m))) (mordellTN σ v (1 + 2 * (J0 + m)))
      ≤ 16 / 3 * (mordellAmp σ v * (Real.exp (mordellW σ v) * (1 / 2 : ℝ) ^ m)) :=
        mul_le_mul_of_nonneg_left hmax (by norm_num)
    _ = 16 / 3 * mordellAmp σ v * Real.exp (mordellW σ v) * (1 / 2 : ℝ) ^ m := by ring

end ThreeTen
end DirichletDivisor
