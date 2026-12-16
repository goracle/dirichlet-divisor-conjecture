module

public import DirichletDivisor.FrequencyLocalized.OraclePrecision
public import DirichletDivisor.FrequencyLocalized.CubicTotalCalls
public import DirichletDivisor.CostLedger

@[expose] public section

set_option linter.style.whitespace false

/-!
# The low-band parameter `L = ⌈(log N)^C⌉`

`CoeffMass` / `OraclePrecision` take a low-band cutoff `L` with `L ≤ 2 N^{1/15}`, and the
aggregate ledgers need `L ≤ cubicCutoff N`.  This file instantiates `L = ⌈(log N)^C⌉` and proves
these (together with `1 ≤ L`) for all large `N`, so the low band is formally available at the
roadmap's polylogarithmic cutoff.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The low-band cutoff `L = ⌈(log N)^C⌉`. -/
noncomputable def lowBandL (N C : ℕ) : ℕ := Nat.ceil ((Real.log (N : ℝ)) ^ C)

/-- A polylogarithm plus one is eventually below any fixed power `N^ε`. -/
theorem polylog_add_one_le_rpow (C : ℕ) (ε : ℝ) (hε : 0 < ε) :
    ∃ N₀ : ℝ, 1 ≤ N₀ ∧ ∀ N : ℝ, N₀ ≤ N → (Real.log N) ^ C + 1 ≤ N ^ ε := by
  have hε' : ε ≠ 0 := hε.ne'
  obtain ⟨K, hK, hlog⟩ := log_pow_le_all C (ε / 2) (by positivity)
  refine ⟨max 1 ((K + 1) ^ (2 / ε)), le_max_left _ _, fun N hN => ?_⟩
  have hN1 : 1 ≤ N := (le_max_left _ _).trans hN
  have hN0 : 0 < N := by linarith
  have hm : K + 1 ≤ N ^ (ε / 2) := by
    have h1 : (K + 1) ^ (2 / ε) ≤ N := (le_max_right _ _).trans hN
    have h2 := Real.rpow_le_rpow (Real.rpow_nonneg (by linarith) _) h1
      (by positivity : 0 ≤ ε / 2)
    have e : 2 / ε * (ε / 2) = 1 := by field_simp
    rwa [← Real.rpow_mul (by linarith : 0 ≤ K + 1), e, Real.rpow_one] at h2
  have hm1 : 1 ≤ N ^ (ε / 2) := by linarith
  have hsq : N ^ ε = N ^ (ε / 2) * N ^ (ε / 2) := by
    rw [← Real.rpow_add hN0]
    congr 1
    ring
  have hl := hlog N hN1
  rw [hsq]
  nlinarith [mul_nonneg (sub_nonneg.2 hm1) (sub_nonneg.2 hm)]

/-- For large `N`, `L = ⌈(log N)^C⌉` satisfies every hypothesis the low-band theorems need. -/
theorem lowBandL_spec (C : ℕ) :
    ∃ N₀ : ℕ, 2 ^ 36 ≤ N₀ ∧ ∀ N : ℕ, N₀ ≤ N →
      1 ≤ lowBandL N C ∧ (lowBandL N C : ℝ) ≤ (N : ℝ) ^ (1 / 15 : ℝ) ∧
      (lowBandL N C : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ) ∧
      lowBandL N C ≤ cubicCutoff N := by
  obtain ⟨N₁, hN₁, hN₁'⟩ := polylog_add_one_le_rpow C (1 / 15) (by norm_num)
  refine ⟨max (2 ^ 36) (max 3 (Nat.ceil N₁)), le_max_left _ _, fun N hN => ?_⟩
  have h3 : 3 ≤ N := (le_max_left _ _).trans ((le_max_right _ _).trans hN)
  have hc : Nat.ceil N₁ ≤ N := (le_max_right _ _).trans ((le_max_right _ _).trans hN)
  have hNr1 : N₁ ≤ (N : ℝ) := (Nat.le_ceil N₁).trans (by exact_mod_cast hc)
  have hN3 : (3 : ℝ) ≤ (N : ℝ) := by exact_mod_cast h3
  have hlogpos : 0 < Real.log (N : ℝ) := Real.log_pos (by linarith)
  have hx0 : 0 ≤ (Real.log (N : ℝ)) ^ C := by positivity
  have hxpos : 0 < (Real.log (N : ℝ)) ^ C := pow_pos hlogpos C
  have hL1 : 1 ≤ lowBandL N C := Nat.succ_le_of_lt (Nat.ceil_pos.2 hxpos)
  have hlt : (lowBandL N C : ℝ) < (Real.log (N : ℝ)) ^ C + 1 := Nat.ceil_lt_add_one hx0
  have hle := hN₁' (N : ℝ) hNr1
  have hL : (lowBandL N C : ℝ) ≤ (N : ℝ) ^ (1 / 15 : ℝ) := by linarith
  have hp : 0 ≤ (N : ℝ) ^ (1 / 15 : ℝ) := Real.rpow_nonneg (by linarith) _
  refine ⟨hL1, hL, by linarith, ?_⟩
  have : (lowBandL N C : ℝ) ≤ (cubicCutoff N : ℝ) := hL.trans (cubicCutoff_ge_rpow N)
  exact_mod_cast this

end ThreeTen
end DirichletDivisor
