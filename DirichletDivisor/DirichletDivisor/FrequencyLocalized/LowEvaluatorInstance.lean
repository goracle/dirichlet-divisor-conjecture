module

public import DirichletDivisor.FrequencyLocalized.LowEvaluatorContract
public import DirichletDivisor.FrequencyLocalized.LowModeOracleInstance

@[expose] public section

set_option linter.style.whitespace false

/-!
# The low band closed by the explicit quadratic evaluator

`lowQuadEval C N` is `lowMomentEval` at the accuracy exponent `lowEvalE C N`, chosen so that
`2^{-e} ≤ lowEvalEps C N N`.  On the dyadic block family with `Y ≤ N` this meets the accuracy
hypothesis of `LowEvaluatorFamily`, so the low band's weighted oracle error is `≤ 1/N`.  The bit-cost
side of `LowEvaluatorFamily` is not addressed here.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem half_pow_log_le (x : ℝ) (hx : 0 < x) :
    (1 / 2 : ℝ) ^ (Nat.log 2 ⌈1 / x⌉₊ + 1) ≤ x := by
  have h1 : 1 / x ≤ (⌈1 / x⌉₊ : ℝ) := Nat.le_ceil _
  have h2 : (⌈1 / x⌉₊ : ℝ) < 2 ^ (Nat.log 2 ⌈1 / x⌉₊ + 1) := by
    exact_mod_cast Nat.lt_pow_succ_log_self (by norm_num) _
  have h3 : 1 / x < 2 ^ (Nat.log 2 ⌈1 / x⌉₊ + 1) := h1.trans_lt h2
  have h4 : 1 < 2 ^ (Nat.log 2 ⌈1 / x⌉₊ + 1) * x := (div_lt_iff₀ hx).1 h3
  rw [one_div_pow, div_le_iff₀ (by positivity)]
  linarith

/-- The accuracy exponent for the low band at scale `N`. -/
noncomputable def lowEvalE (C N : ℕ) : ℕ := Nat.log 2 ⌈1 / lowEvalEps C N N⌉₊ + 1

/-- The low-band quadratic evaluator at scale `N`. -/
noncomputable def lowQuadEval (C N : ℕ) : ℕ → ℕ → ℕ → ℤ → ℤ → ℂ :=
  lowMomentEval (lowEvalE C N) (lowShellMomentDegree N (lowBandL N C))

theorem lowEvalEps_pos (C N Y : ℕ) (hN : 0 < N) (hY : 0 < Y) : 0 < lowEvalEps C N Y := by
  unfold lowEvalEps
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  have hYr : (0 : ℝ) < Y := by exact_mod_cast hY
  have hsc := cubicScale_pos N hN
  have hE := Real.exp_pos (2 * Real.pi * ((lowBandL N C : ℝ) + 2))
  positivity

theorem lowEvalEps_antitone (C N Y : ℕ) (hN : 0 < N) (hY : 0 < Y) (hYN : Y ≤ N) :
    lowEvalEps C N N ≤ lowEvalEps C N Y := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  have hYr : (0 : ℝ) < Y := by exact_mod_cast hY
  have hYNr : (Y : ℝ) ≤ N := by exact_mod_cast hYN
  have hlog : (Nat.log 2 Y : ℝ) ≤ (Nat.log 2 N : ℝ) := by
    exact_mod_cast Nat.log_mono_right hYN
  have hsc := cubicScale_pos N hN
  have hE := Real.exp_pos (2 * Real.pi * ((lowBandL N C : ℝ) + 2))
  have hl0 : (0 : ℝ) ≤ (Nat.log 2 Y : ℝ) := Nat.cast_nonneg _
  unfold lowEvalEps
  apply one_div_le_one_div_of_le (by positivity)
  gcongr

/-- The explicit quadratic evaluator meets the low band's accuracy requirement for `Y ≤ N`. -/
theorem lowQuadEval_acc (C N Y : ℕ) (hN : 2 ^ 36 ≤ N) (hY : 0 < Y) (hYN : Y ≤ N) :
    ∀ h ∈ Finset.Icc 1 (lowBandL N C), ∀ p ∈ cubicDyadicBlocks N Y,
      ∀ m ≤ lowShellMomentDegree N (lowBandL N C),
      ‖lowQuadEval C N (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2) -
        cubicPrefixMoment (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2) 0‖ ≤ lowEvalEps C N Y := by
  intro h _ p _ m hm
  have hN0 : 0 < N := lt_of_lt_of_le (by norm_num) hN
  refine (lowMomentEval_error_le (lowEvalE C N) (lowShellMomentDegree N (lowBandL N C))
    _ _ m _ _ le_rfl hm).trans ?_
  exact (half_pow_log_le _ (lowEvalEps_pos C N N hN0 hN0)).trans
    (lowEvalEps_antitone C N Y hN0 hY hYN)

/-- **Low band closed by the explicit evaluator**: the weighted oracle error is `≤ 1/N`
for every `Y ≤ N`. -/
theorem lowQuadEval_oracle_error_le_inv (C N Y : ℕ) (hN : 2 ^ 36 ≤ N) (hY : 0 < Y)
    (hYN : Y ≤ N) (hLH : (lowBandL N C : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ)) :
    ∑ h ∈ Finset.Icc 1 (lowBandL N C), (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖lowShellOracleBlock (lowQuadEval C N) N p.1 h (lowBandL N C) p.2
              (cubicBlockLength N p.1) -
            lowShellTaylorBlock N p.1 h (lowBandL N C) p.2 (cubicBlockLength N p.1)‖ ≤
      1 / (N : ℝ) := by
  have hN0 : 0 < N := lt_of_lt_of_le (by norm_num) hN
  have hNr : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN0
  have hYr : (0 : ℝ) < (Y : ℝ) := by exact_mod_cast hY
  have hCc : 0 < 2 * (Y : ℝ) * Real.exp (2 * Real.pi * ((lowBandL N C : ℝ) + 2)) :=
    mul_pos (by positivity) (Real.exp_pos _)
  have hS : 0 < 6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N :=
    mul_pos (by positivity) (cubicScale_pos N hN0)
  exact lowShell_oracle_error_le_inv_closed (lowQuadEval C N) (lowEvalEps C N Y) N Y
    (lowBandL N C) hN hLH (lowEvalEps_pos C N Y hN0 hY).le
    (lowQuadEval_acc C N Y hN hY hYN)
    (oracle_eps_sufficient N hN0 (lowEvalEps C N Y)
      (2 * (Y : ℝ) * Real.exp (2 * Real.pi * ((lowBandL N C : ℝ) + 2)))
      (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) hCc hS
      (by unfold lowEvalEps; exact le_rfl))

end ThreeTen
end DirichletDivisor
