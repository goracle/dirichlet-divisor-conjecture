module

public import DirichletDivisor.FrequencyLocalized.MidEvaluatorContract
public import DirichletDivisor.FrequencyLocalized.LowMidEvaluatorBridge

@[expose] public section

set_option linter.style.whitespace false

/-!
# Middle-band evaluator family from a paper-form cubic evaluator

The accuracy `midEvalEps N Y` is only needed for `Y ≤ N` (the family contract now says so, since a
fixed approximate evaluator cannot be accurate to `midEvalEps N Y → 0` as `Y → ∞`).  Since
`midEvalEps N Y` is antitone in `Y`, accuracy at `Y = N` suffices.

* `midEvalEps_mono`: `midEvalEps N N ≤ midEvalEps N Y` for `Y ≤ N`.
* `midEvaluatorFamily_of_spec`: a `CubicMomentSpec` at each scale gives a family.
* `midEvaluatorFamily_of_paper`: a paper-form cubic evaluator `G N` with
  `PaperCubicAccuracy (G N) (midEvalEps N N / 2)` and polylog cost gives a family.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem midEvalEps_mono (N Y : ℕ) (hN0 : 0 < N) (hY : 0 < Y) (hYN : Y ≤ N) :
    midEvalEps N N ≤ midEvalEps N Y := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN0
  have hYr : (0 : ℝ) < Y := by exact_mod_cast hY
  have hs := cubicScale_pos N hN0
  have hYNr : (Y : ℝ) ≤ N := by exact_mod_cast hYN
  have hlog : (Nat.log 2 Y : ℝ) ≤ (Nat.log 2 N : ℝ) := by
    exact_mod_cast Nat.log_mono_right hYN
  have hE := Real.exp_pos (2 * Real.pi * (1 / 2 + 2))
  have hs0 := hs.le
  unfold midEvalEps
  apply one_div_le_one_div_of_le
  · have hl : (0 : ℝ) < (Nat.log 2 Y : ℝ) + 1 := by positivity
    exact mul_pos (mul_pos hNr (mul_pos (mul_pos two_pos hYr) hE))
      (mul_pos (mul_pos (by norm_num) hl) hs)
  · gcongr

noncomputable def midEvaluatorFamily_of_spec
    (eval : ℕ → ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ) (cost : ℕ → ℝ) (K0 : ℝ) (j : ℕ)
    (hK0 : 0 ≤ K0) (hcost0 : ∀ N, 0 ≤ cost N)
    (hcost : ∀ N : ℕ, 2 ^ 36 ≤ N → cost N ≤ K0 * (Real.log (N : ℝ)) ^ j)
    (hspec : ∀ N Y : ℕ, 2 ^ 36 ≤ N → 0 < Y → Y ≤ N →
      CubicMomentSpec (eval N) (midEvalEps N Y)) :
    MidEvaluatorFamily where
  eval := eval
  cost := cost
  K0 := K0
  j := j
  hK0 := hK0
  hcost0 := hcost0
  hcost := hcost
  hacc := by
    intro N Y hN hY hYN h hh p hp m _
    exact hspec N Y hN hY hYN _ m _ _ _
      (cubicDyadicBlocks_key3_abs_le N Y hN h (Finset.mem_Icc.1 hh).2 p hp)

/-- **Assembly.**  A family of paper-form cubic evaluators `G N`, each with
`PaperCubicAccuracy (G N) (midEvalEps N N / 2)` and polylog cost, is a `MidEvaluatorFamily`. -/
noncomputable def midEvaluatorFamily_of_paper
    (G : ℕ → ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (cost : ℕ → ℝ) (K0 : ℝ) (j : ℕ)
    (hK0 : 0 ≤ K0) (hcost0 : ∀ N, 0 ≤ cost N)
    (hcost : ∀ N : ℕ, 2 ^ 36 ≤ N → cost N ≤ K0 * (Real.log (N : ℝ)) ^ j)
    (hG : ∀ N : ℕ, 2 ^ 36 ≤ N → PaperCubicAccuracy (G N) (midEvalEps N N / 2)) :
    MidEvaluatorFamily :=
  midEvaluatorFamily_of_spec (fun N => cubicEvalFromReal (realFromPaper (G N))) cost K0 j
    hK0 hcost0 hcost (by
      intro N Y hN hY hYN
      have hN0 : 0 < N := lt_of_lt_of_le (by norm_num) hN
      have h := cubicMomentSpec_of_paper (G N) _ (hG N hN)
      have h2 : 2 * (midEvalEps N N / 2) = midEvalEps N N := by ring
      rw [h2] at h
      exact cubicMomentSpec_mono _ (midEvalEps_mono N Y hN0 hY hYN) h)

end ThreeTen
end DirichletDivisor
