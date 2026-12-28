import DirichletDivisor.FrequencyLocalized.RayMomentExplicit
import DirichletDivisor.FrequencyLocalized.RayMomentExists
import DirichletDivisor.FrequencyLocalized.AirySelSizes

/-!
# Size of the explicit ray-moment evaluator

`rayVal β m k T P` computes `gInc` up to order `k + 2P` (a recursion) and sums `P` terms, so its
operation count in the stated model is linear in `k + P`.  The explicit order `rayP` is bounded by
`a + b + 4 τ0 + 4` when `k!/(2πm)^{k+1} + 1 ≤ 2^a`, `1/ε ≤ 2^b` and `2π|β| T² ≤ τ0`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Operation count of `rayVal β m k T P` (stated model): the `gInc` recursion up to order `k+2P`
and the `P` Taylor terms, 30 word operations per step. -/
def rayValOps (k P : ℕ) : ℕ := 30 * (k + 2 * P + 2)

theorem rayP_le (β m : ℝ) (k : ℕ) (ε : ℝ) (a b τ0 : ℕ) (hm : 0 < m) (hε : 0 < ε)
    (hq : (k.factorial : ℝ) / (2 * Real.pi * m) ^ (k + 1) + 1 ≤ 2 ^ a)
    (hεb : 1 / ε ≤ 2 ^ b) (hτ : 2 * Real.pi * |β| * rayT m k ε ^ 2 ≤ τ0) :
    rayP β m k ε ≤ a + b + 4 * τ0 + 4 := by
  unfold rayP
  have hq0 : 0 ≤ (k.factorial : ℝ) / (2 * Real.pi * m) ^ (k + 1) + 1 := by
    have : 0 ≤ (k.factorial : ℝ) / (2 * Real.pi * m) ^ (k + 1) := by positivity
    linarith
  have h1 : 4 * ((k.factorial : ℝ) / (2 * Real.pi * m) ^ (k + 1) + 1) / ε + 1 ≤ 2 ^ (a + b + 3) := by
    have e1 : 4 * ((k.factorial : ℝ) / (2 * Real.pi * m) ^ (k + 1) + 1) / ε =
        4 * (((k.factorial : ℝ) / (2 * Real.pi * m) ^ (k + 1) + 1) * (1 / ε)) := by ring
    rw [e1]
    have h2 := mul_le_mul hq hεb (by positivity) (by positivity)
    have h3 : (1 : ℝ) ≤ 2 ^ (a + b) := one_le_pow₀ (by norm_num)
    rw [← pow_add] at h2
    have h8 : (2 : ℝ) ^ (a + b + 3) = 8 * 2 ^ (a + b) := by rw [pow_add]; norm_num; ring
    rw [h8]
    nlinarith
  have h4 : Real.exp (2 * (2 * Real.pi * |β| * rayT m k ε ^ 2)) ≤ 2 ^ (4 * τ0) := by
    calc _ ≤ Real.exp (2 * (τ0 : ℝ)) := Real.exp_le_exp.2 (by linarith)
      _ = (Real.exp 1) ^ (2 * τ0) := by rw [← Real.exp_nat_mul]; push_cast; ring_nf
      _ ≤ 3 ^ (2 * τ0) := pow_le_pow_left₀ (Real.exp_pos 1).le (by linarith [Real.exp_one_lt_d9]) _
      _ ≤ 2 ^ (4 * τ0) := by
        have e1 : (3 : ℝ) ^ (2 * τ0) = 9 ^ τ0 := by rw [pow_mul]; norm_num
        have e2 : (2 : ℝ) ^ (4 * τ0) = 16 ^ τ0 := by rw [pow_mul]; norm_num
        rw [e1, e2]
        exact pow_le_pow_left₀ (by norm_num) (by norm_num) _
  have h5 : (4 * ((k.factorial : ℝ) / (2 * Real.pi * m) ^ (k + 1) + 1) / ε + 1) *
      Real.exp (2 * (2 * Real.pi * |β| * rayT m k ε ^ 2)) ≤ 2 ^ (a + b + 3 + 4 * τ0) := by
    calc _ ≤ (2 : ℝ) ^ (a + b + 3) * 2 ^ (4 * τ0) :=
          mul_le_mul h1 h4 (Real.exp_pos _).le (by positivity)
      _ = _ := by rw [← pow_add]
  have h6 : ⌈(4 * ((k.factorial : ℝ) / (2 * Real.pi * m) ^ (k + 1) + 1) / ε + 1) *
      Real.exp (2 * (2 * Real.pi * |β| * rayT m k ε ^ 2))⌉₊ ≤ 2 ^ (a + b + 3 + 4 * τ0) :=
    Nat.ceil_le.2 (by exact_mod_cast h5)
  have h7 : 1 ≤ 2 ^ (a + b + 3 + 4 * τ0) := Nat.one_le_two_pow
  apply Nat.clog_le_of_le_pow
  calc _ ≤ 2 ^ (a + b + 3 + 4 * τ0) + 2 ^ (a + b + 3 + 4 * τ0) := by omega
    _ = 2 ^ (a + b + 4 * τ0 + 4) := by ring

end ThreeTen
end DirichletDivisor
