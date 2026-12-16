module

public import DirichletDivisor.FrequencyLocalized.OracleContract

@[expose] public section

set_option linter.style.whitespace false

/-!
# Bridge from the paper form of the quadratic evaluator to `QuadMomentSpec`

Dictionary steps 1 and 2 of `notes/3-10_low_mid_evaluator_contract.md`, for the low band
(`q₃ = 0`), as finite algebra.

The paper's sum is `F(K,j;a,b) = ∑_{k=0}^{K} (k/K)^j e(a k + b k²)` with real `a, b ∈ [0,1)`.

* `cubicMoment_reduce_keys`: the repo moment depends on `q₁` only mod `K` and on `q₂` only
  mod `K²` (exact, any signs).
* `cubicBlockPhase_self`: the endpoint phase `k = K` is exactly `1` (integer keys).
* `paperQuadSum_eq`: `F(K,j; q₁/K, q₂/K²) = cubicMoment K j q₁ q₂ 0 + 1`.
* `quadMomentSpec_of_paper`: an evaluator `G` for the paper form with accuracy `ε` on
  `a, b ∈ [0,1)` yields `QuadMomentSpec` with the same `ε` (the exact `+1` endpoint is subtracted).

No analytic input is assumed beyond the accuracy hypothesis `PaperQuadAccuracy G ε`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The paper's quadratic sum `F(K,j;a,b) = ∑_{k=0}^{K} (k/K)^j e(a k + b k²)`. -/
noncomputable def paperQuadSum (K j : ℕ) (a b : ℝ) : ℂ :=
  ∑ k ∈ Finset.range (K + 1), ((k : ℂ) / (K : ℂ)) ^ j * unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2)

/-- Accuracy of a paper-form evaluator `G K j a b` for `K ≥ 1` and `a, b ∈ [0,1)`. -/
def PaperQuadAccuracy (G : ℕ → ℕ → ℝ → ℝ → ℂ) (ε : ℝ) : Prop :=
  ∀ (K j : ℕ) (a b : ℝ), 0 < K → 0 ≤ a → a < 1 → 0 ≤ b → b < 1 →
    ‖G K j a b - paperQuadSum K j a b‖ ≤ ε

theorem cubicBlockPhase_add_linear_mul (K k : ℕ) (hK : 0 < K) (q₁ q₂ q₃ t : ℤ) :
    cubicBlockPhase K k (q₁ + (K : ℤ) * t) q₂ q₃ = cubicBlockPhase K k q₁ q₂ q₃ := by
  have hK0 : (K : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hK)
  have harg :
      ((q₁ + (K : ℤ) * t : ℤ) : ℝ) * ((k : ℝ) / (K : ℝ)) + (q₂ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2)
          + (q₃ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 3) =
        ((q₁ : ℝ) * ((k : ℝ) / (K : ℝ)) + (q₂ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2)
          + (q₃ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 3)) + ((t * (k : ℤ) : ℤ) : ℝ) := by
    push_cast
    field_simp [hK0]
    <;> ring
  unfold cubicBlockPhase
  rw [harg, unitPhase_add_int]

theorem cubicBlockPhase_add_quadratic_mul (K k : ℕ) (hK : 0 < K) (q₁ q₂ q₃ t : ℤ) :
    cubicBlockPhase K k q₁ (q₂ + (K : ℤ) ^ 2 * t) q₃ = cubicBlockPhase K k q₁ q₂ q₃ := by
  have hK0 : (K : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hK)
  have harg :
      (q₁ : ℝ) * ((k : ℝ) / (K : ℝ)) + ((q₂ + (K : ℤ) ^ 2 * t : ℤ) : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2)
          + (q₃ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 3) =
        ((q₁ : ℝ) * ((k : ℝ) / (K : ℝ)) + (q₂ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 2)
          + (q₃ : ℝ) * (((k : ℝ) / (K : ℝ)) ^ 3)) + ((t * (k : ℤ) ^ 2 : ℤ) : ℝ) := by
    push_cast
    field_simp [hK0]
    <;> ring
  unfold cubicBlockPhase
  rw [harg, unitPhase_add_int]

/-- Step 1 (periodic reduction), exact for all signs: keys only matter mod `K` and mod `K²`. -/
theorem cubicMoment_reduce_keys (K r : ℕ) (hK : 0 < K) (q₁ q₂ q₃ : ℤ) :
    cubicMoment K r q₁ q₂ q₃ = cubicMoment K r (q₁ % (K : ℤ)) (q₂ % (K : ℤ) ^ 2) q₃ := by
  unfold cubicMoment
  apply Finset.sum_congr rfl
  intro k _
  congr 1
  have h1 : cubicBlockPhase K k q₁ q₂ q₃ = cubicBlockPhase K k (q₁ % (K : ℤ)) q₂ q₃ := by
    have hq : q₁ % (K : ℤ) + (K : ℤ) * (q₁ / (K : ℤ)) = q₁ := by
      have := Int.mul_ediv_add_emod q₁ (K : ℤ)
      linarith
    have := cubicBlockPhase_add_linear_mul K k hK (q₁ % (K : ℤ)) q₂ q₃ (q₁ / (K : ℤ))
    rw [hq] at this
    exact this
  have h2 : cubicBlockPhase K k (q₁ % (K : ℤ)) q₂ q₃ =
      cubicBlockPhase K k (q₁ % (K : ℤ)) (q₂ % (K : ℤ) ^ 2) q₃ := by
    have hq : q₂ % (K : ℤ) ^ 2 + (K : ℤ) ^ 2 * (q₂ / (K : ℤ) ^ 2) = q₂ := by
      have := Int.mul_ediv_add_emod q₂ ((K : ℤ) ^ 2)
      linarith
    have := cubicBlockPhase_add_quadratic_mul K k hK (q₁ % (K : ℤ)) (q₂ % (K : ℤ) ^ 2) q₃
      (q₂ / (K : ℤ) ^ 2)
    rw [hq] at this
    exact this
  exact h1.trans h2

/-- The endpoint sample `k = K` has phase exactly `1` for integer keys. -/
theorem cubicBlockPhase_self (K : ℕ) (hK : 0 < K) (q₁ q₂ q₃ : ℤ) :
    cubicBlockPhase K K q₁ q₂ q₃ = 1 := by
  have hK0 : (K : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hK)
  unfold cubicBlockPhase
  rw [div_self hK0]
  have harg : (q₁ : ℝ) * 1 + (q₂ : ℝ) * 1 ^ 2 + (q₃ : ℝ) * 1 ^ 3 =
      ((q₁ + q₂ + q₃ : ℤ) : ℝ) := by
    push_cast
    ring
  have h := unitPhase_add_int 0 (q₁ + q₂ + q₃)
  rw [zero_add] at h
  rw [harg, h]
  simp [unitPhase]

/-- The paper phase with keys `q₁/K`, `q₂/K²` is the repo's block phase (`q₃ = 0`). -/
theorem paperPhase_eq (K k : ℕ) (hK : 0 < K) (q₁ q₂ : ℤ) :
    unitPhase (((q₁ : ℝ) / (K : ℝ)) * (k : ℝ) + ((q₂ : ℝ) / (K : ℝ) ^ 2) * (k : ℝ) ^ 2) =
      cubicBlockPhase K k q₁ q₂ 0 := by
  have hK0 : (K : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hK)
  unfold cubicBlockPhase
  congr 1
  push_cast
  field_simp [hK0]
  <;> ring

/-- Step 2 (endpoint): the paper sum over `0..K` is the repo moment plus exactly `1`. -/
theorem paperQuadSum_eq (K j : ℕ) (hK : 0 < K) (q₁ q₂ : ℤ) :
    paperQuadSum K j ((q₁ : ℝ) / (K : ℝ)) ((q₂ : ℝ) / (K : ℝ) ^ 2) =
      cubicMoment K j q₁ q₂ 0 + 1 := by
  have hKc : (K : ℂ) ≠ 0 := Nat.cast_ne_zero.2 (Nat.ne_of_gt hK)
  unfold paperQuadSum cubicMoment
  rw [Finset.sum_range_succ]
  congr 1
  · apply Finset.sum_congr rfl
    intro k _
    rw [paperPhase_eq K k hK q₁ q₂]
  · rw [paperPhase_eq K K hK q₁ q₂, cubicBlockPhase_self K hK, div_self hKc, one_pow, one_mul]

/-- **Bridge.**  A paper-form evaluator `G` with accuracy `ε` on `a, b ∈ [0,1)` gives a
`QuadMomentSpec` evaluator with the same accuracy: reduce the keys mod `K`, `K²`, call `G`,
and subtract the exact endpoint term `1`. -/
theorem quadMomentSpec_of_paper (G : ℕ → ℕ → ℝ → ℝ → ℂ) (ε : ℝ)
    (hG : PaperQuadAccuracy G ε) :
    QuadMomentSpec
      (fun K _s m q₁ q₂ =>
        if K = 0 then 0 else
          G K m (((q₁ % (K : ℤ) : ℤ) : ℝ) / (K : ℝ))
            (((q₂ % (K : ℤ) ^ 2 : ℤ) : ℝ) / (K : ℝ) ^ 2) - 1) ε := by
  have hε : 0 ≤ ε := le_trans (norm_nonneg _) (hG 1 0 0 0 Nat.one_pos le_rfl zero_lt_one le_rfl
    zero_lt_one)
  intro K m q₁ q₂
  by_cases hK0 : K = 0
  · subst hK0
    simpa [cubicPrefixMoment] using hε
  · have hK : 0 < K := Nat.pos_of_ne_zero hK0
    have hKr : (0 : ℝ) < (K : ℝ) := by exact_mod_cast hK
    have hKz : (0 : ℤ) < (K : ℤ) := by exact_mod_cast hK
    have hKz2 : (0 : ℤ) < (K : ℤ) ^ 2 := by positivity
    have ha0 : 0 ≤ ((q₁ % (K : ℤ) : ℤ) : ℝ) / (K : ℝ) :=
      div_nonneg (by exact_mod_cast Int.emod_nonneg q₁ hKz.ne') hKr.le
    have ha1 : ((q₁ % (K : ℤ) : ℤ) : ℝ) / (K : ℝ) < 1 := by
      rw [div_lt_one hKr]
      exact_mod_cast Int.emod_lt_of_pos q₁ hKz
    have hb0 : 0 ≤ ((q₂ % (K : ℤ) ^ 2 : ℤ) : ℝ) / (K : ℝ) ^ 2 :=
      div_nonneg (by exact_mod_cast Int.emod_nonneg q₂ hKz2.ne') (by positivity)
    have hb1 : ((q₂ % (K : ℤ) ^ 2 : ℤ) : ℝ) / (K : ℝ) ^ 2 < 1 := by
      rw [div_lt_one (by positivity)]
      have := Int.emod_lt_of_pos q₂ hKz2
      exact_mod_cast this
    have e1 : cubicPrefixMoment K K m q₁ q₂ 0 =
        cubicMoment K m (q₁ % (K : ℤ)) (q₂ % (K : ℤ) ^ 2) 0 :=
      cubicMoment_reduce_keys K m hK q₁ q₂ 0
    have e2 := paperQuadSum_eq K m hK (q₁ % (K : ℤ)) (q₂ % (K : ℤ) ^ 2)
    show ‖(if K = 0 then 0 else
        G K m (((q₁ % (K : ℤ) : ℤ) : ℝ) / (K : ℝ))
          (((q₂ % (K : ℤ) ^ 2 : ℤ) : ℝ) / (K : ℝ) ^ 2) - 1) -
      cubicPrefixMoment K K m q₁ q₂ 0‖ ≤ ε
    rw [if_neg hK0, e1]
    have key : G K m (((q₁ % (K : ℤ) : ℤ) : ℝ) / (K : ℝ))
          (((q₂ % (K : ℤ) ^ 2 : ℤ) : ℝ) / (K : ℝ) ^ 2) - 1 -
        cubicMoment K m (q₁ % (K : ℤ)) (q₂ % (K : ℤ) ^ 2) 0 =
      G K m (((q₁ % (K : ℤ) : ℤ) : ℝ) / (K : ℝ))
          (((q₂ % (K : ℤ) ^ 2 : ℤ) : ℝ) / (K : ℝ) ^ 2) -
        paperQuadSum K m (((q₁ % (K : ℤ) : ℤ) : ℝ) / (K : ℝ))
          (((q₂ % (K : ℤ) ^ 2 : ℤ) : ℝ) / (K : ℝ) ^ 2) := by
      rw [e2]
      ring
    rw [key]
    exact hG K m _ _ hK ha0 ha1 hb0 hb1

end ThreeTen
end DirichletDivisor
