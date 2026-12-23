module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleParamsCap

@[expose] public section

set_option linter.style.whitespace false

/-!
# One budget inequality for the `K`-side of the saddle error (Hiary Lemma 5.5)

`saddleTotalErr_le_cap` leaves two budget inequalities in `(β, K)`: `hDb` and `hGB0`.  Both are
implied by a single inequality `hB` in which the dependence on `K` is replaced by a cap
`K ≤ V`: the order `nE` is sized for `V`, and `log(K+1), log(2K) ≤ log(2V)`.  The inequality is

  `15 β + (i+3N_V+1) log(i+3N_V+1) + i log(2V) + log(6/ε) ≤ π β K / √(8πβ)`.

Since the right side is `K √(πβ/8)`, this is `K ≳ (β + polylog V)/√β`, i.e. `K ≍ √β` up to
logarithms; together with `|c| K ≤ β/3` this fixes the admissible range of `K`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The order bound for the `K`-side, sized for the cap `V`. -/
noncomputable def satNV (i : ℕ) (V ε : ℝ) : ℝ := satNBound (24 * (2 * V) ^ i) ε

theorem saddleTotalErr_le_cap_budget (i : ℕ) (c β K V R U ε : ℝ)
    (hε : 0 < ε) (hβ1 : 1 ≤ β) (hK1 : 1 ≤ K) (hKV : K ≤ V) (hR : 0 < R) (hU1 : 1 ≤ U)
    (hcK : |c| * K ≤ β / 3)
    (hTK : 1 / Real.sqrt (8 * Real.pi * β) ≤ K)
    (hLU : satCapL i c R ε U ≤ Real.pi * β * U ^ 2)
    (hB : 15 * β + ((i : ℝ) + 3 * satNV i V ε + 1) *
        Real.log ((i : ℝ) + 3 * satNV i V ε + 1) +
      (i : ℝ) * Real.log (2 * V) + Real.log (6 / ε) ≤
      Real.pi * β * K * (1 / Real.sqrt (8 * Real.pi * β))) :
    ∃ n nE : ℕ, 1 ≤ n ∧ 1 ≤ nE ∧
      saddleTotalErr i c β K R (Real.sqrt (satCapL i c R ε U / (Real.pi * β)))
        (1 / Real.sqrt (8 * Real.pi * β)) n nE ≤ ε := by
  have hπ := Real.pi_gt_three
  have hβ : 0 < β := by linarith
  have hK : 0 < K := by linarith
  have hV1 : 1 ≤ V := le_trans hK1 hKV
  have hpb : 0 < Real.pi * β := by nlinarith
  have hpbK3 : 3 ≤ Real.pi * β * K := by nlinarith
  have h8 : 0 < 8 * Real.pi * β := by positivity
  have hT'pos : 0 < 1 / Real.sqrt (8 * Real.pi * β) := by
    have := Real.sqrt_pos.2 h8
    positivity
  set T' := 1 / Real.sqrt (8 * Real.pi * β) with hT'def
  set x := Real.pi * β * K * T' with hx
  have hx0 : 0 ≤ x := by positivity
  have hi0 : (0 : ℝ) ≤ (i : ℝ) := Nat.cast_nonneg i
  have hNV2 : 2 ≤ satNV i V ε := satNBound_ge_two _ _
  have hlog2 : Real.log (2 * K) ≤ Real.log (2 * V) :=
    Real.log_le_log (by linarith) (by linarith)
  have hlog1 : Real.log (K + 1) ≤ Real.log (2 * V) :=
    Real.log_le_log (by linarith) (by linarith)
  have hCpos : 0 < 24 * ((2 * K) ^ i / (Real.pi * β * K)) := by positivity
  have hCle : 24 * ((2 * K) ^ i / (Real.pi * β * K)) ≤ 24 * (2 * V) ^ i := by
    have h1 : (2 * K) ^ i ≤ (2 * V) ^ i := pow_le_pow_left₀ (by linarith) (by linarith) i
    have h2 : (2 * K) ^ i / (Real.pi * β * K) ≤ (2 * K) ^ i :=
      div_le_self (by positivity) (by linarith)
    linarith
  have hNE : satNBound (24 * ((2 * K) ^ i / (Real.pi * β * K))) ε ≤ satNV i V ε :=
    satNBound_mono _ _ ε hε hCpos hCle
  have hNE2 := satNBound_ge_two (24 * ((2 * K) ^ i / (Real.pi * β * K))) ε
  have hAnn : 0 ≤ ((i : ℝ) + 3 * satNV i V ε + 1) *
      Real.log ((i : ℝ) + 3 * satNV i V ε + 1) :=
    mul_nonneg (by linarith) (Real.log_nonneg (by linarith))
  have a3 := mul_log_mono ((i : ℝ) + 3 * satNBound (24 * ((2 * K) ^ i / (Real.pi * β * K))) ε + 1)
    ((i : ℝ) + 3 * satNV i V ε + 1) (by linarith) (by linarith)
  have hiK : (i : ℝ) * Real.log (K + 1) ≤ (i : ℝ) * Real.log (2 * V) :=
    mul_le_mul_of_nonneg_left hlog1 hi0
  have hiK2 : (i : ℝ) * Real.log (2 * K) ≤ (i : ℝ) * Real.log (2 * V) :=
    mul_le_mul_of_nonneg_left hlog2 hi0
  have hDb : (i : ℝ) * Real.log (2 * K) + Real.log (6 / ε) ≤ x := by
    have : 0 ≤ 15 * β := by linarith
    linarith
  have hGB0 : ((i : ℝ) + 3 * satNBound (24 * ((2 * K) ^ i / (Real.pi * β * K))) ε + 1) *
        Real.log ((i : ℝ) + 3 * satNBound (24 * ((2 * K) ^ i / (Real.pi * β * K))) ε + 1) +
      (i : ℝ) * Real.log (K + 1) + 15 * β + Real.log (6 / ε) ≤
      2 * Real.pi * K * β * T' := by
    have e : 2 * Real.pi * K * β * T' = 2 * x := by rw [hx]; ring
    rw [e]
    linarith
  exact saddleTotalErr_le_cap i c β K R U ε hε hβ1 hK1 hR hU1 hcK hTK hLU hDb hGB0

end ThreeTen
end DirichletDivisor
