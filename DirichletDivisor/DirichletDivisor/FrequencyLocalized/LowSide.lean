import DirichletDivisor.Sladkey.LowProductSpineLength
import DirichletDivisor.FrequencyLocalized.Costs

set_option linter.style.whitespace false

/-!
# The low-side forest at the `3/10` frontier (`notes/old_notes/3-10_conditional_case.md` §5)

`Sladkey.lowProductFallback_spineLength_charge_of_endpoints` (already proved) bounds the
branch work of the `m ≤ P` low forest by `4 √t √P (1 + log P / 2)`, where `n = t³` and the
fallback determinant test is `D ≤ 0.62 t`.  Here we instantiate it at `t = N^{1/3}` and any
integer frontier `P ≤ N^{4/15}`, getting the `N^{3/10}` rate of eq. (5.3):

  `Σ length ≤ 4 N^{3/10} (1 + log N / 2)`.

What is NOT proved here (still open, `3-10_low_forest_real_recursion.md` §5): that the
smoothed-correction traversal produces exactly this forest (the hypotheses `hLeaves`,
`hSpines` for the correction heads).
-/

namespace DirichletDivisor
namespace ThreeTen

open Sladkey

/-- **Low side at the balance.**  With `t = N^{1/3}` and frontier `1 ≤ P ≤ N^{4/15}`, the
low-product fallback charge is at most `4 N^{3/10} (1 + log N / 2)`. -/
theorem lowSide_charge_at_balance
    (n C : ℕ) (root : ℕ → Node) (S : Finset (ℕ × List Bool)) (P : ℕ)
    (hLeaves : ∀ x ∈ S, ∃ M r w,
      pathNode n C (root x.1) x.2 = some M ∧
        step n C M = .leaf (.fallback r) w)
    (hs : ∀ x ∈ S, 1 ≤ x.1) (hP : 1 ≤ P)
    (N : ℝ) (hN : 1 ≤ N) (hPN : (P : ℝ) ≤ N ^ (4 / 15 : ℝ))
    (length : (ℕ × List Bool) → ℕ)
    (hSpines : ∀ x ∈ lowProductFallbackSet P S,
      ∃ F k, length x = k ∧
        ((0 < F.p ∧ 0 < F.q ∧ F.p ≤ F.q ∧
            nodeF x = spineW F false k ∧
            ((spineW F false k).D : ℝ) ≤ 62 / 100 * N ^ (1 / 3 : ℝ)) ∨
         (0 < F.p ∧ 0 < F.q ∧ F.q ≤ F.p ∧
            nodeF x = spineW F true k ∧
            ((spineW F true k).D : ℝ) ≤ 62 / 100 * N ^ (1 / 3 : ℝ)))) :
    (∑ x ∈ lowProductFallbackSet P S, (length x : ℝ)) ≤
      4 * N ^ (3 / 10 : ℝ) * (1 + Real.log N / 2) := by
  have hN0 : 0 < N := by linarith
  have ht : 0 < N ^ (1 / 3 : ℝ) := Real.rpow_pos_of_pos hN0 _
  have hcharge := lowProductFallback_spineLength_charge_of_endpoints
    n C root S P hLeaves hs hP (N ^ (1 / 3 : ℝ)) ht length hSpines
  have hP1 : (1 : ℝ) ≤ (P : ℝ) := by exact_mod_cast hP
  have hP0 : (0 : ℝ) < (P : ℝ) := by linarith
  -- `√P ≤ √(N^{4/15})`
  have hsq : Real.sqrt (P : ℝ) ≤ Real.sqrt (N ^ (4 / 15 : ℝ)) := Real.sqrt_le_sqrt hPN
  -- `log P ≤ log N`
  have hQN : N ^ (4 / 15 : ℝ) ≤ N := by
    calc N ^ (4 / 15 : ℝ) ≤ N ^ (1 : ℝ) := Real.rpow_le_rpow_of_exponent_le hN (by norm_num)
      _ = N := Real.rpow_one N
  have hlog : Real.log (P : ℝ) ≤ Real.log N := Real.log_le_log hP0 (hPN.trans hQN)
  have hlogP : 0 ≤ Real.log (P : ℝ) := Real.log_nonneg hP1
  have hA : 0 ≤ 4 * Real.sqrt (N ^ (1 / 3 : ℝ)) := by positivity
  have step1 : 4 * Real.sqrt (N ^ (1 / 3 : ℝ)) * Real.sqrt (P : ℝ) * (1 + Real.log P / 2)
      ≤ 4 * Real.sqrt (N ^ (1 / 3 : ℝ)) * Real.sqrt (N ^ (4 / 15 : ℝ)) * (1 + Real.log N / 2) := by
    apply mul_le_mul
    · exact mul_le_mul_of_nonneg_left hsq hA
    · linarith
    · linarith
    · exact mul_nonneg hA (Real.sqrt_nonneg _)
  have e : 4 * Real.sqrt (N ^ (1 / 3 : ℝ)) * Real.sqrt (N ^ (4 / 15 : ℝ)) * (1 + Real.log N / 2)
      = 4 * N ^ (3 / 10 : ℝ) * (1 + Real.log N / 2) := by
    rw [mul_assoc 4 (Real.sqrt (N ^ (1 / 3 : ℝ))), low_exponent N hN0]
  linarith

end ThreeTen
end DirichletDivisor
