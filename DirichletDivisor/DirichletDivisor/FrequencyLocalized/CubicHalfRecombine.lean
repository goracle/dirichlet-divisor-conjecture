module

public import DirichletDivisor.FrequencyLocalized.OracleContract

@[expose] public section

set_option linter.style.whitespace false

/-!
# Half-block recentering and moment recombination (risk R1 of `3-10_low_mid_evaluator_contract.md`)

Hiary's cubic theorem (Thm 2.2 of arXiv 0711.5005, `μ = 1`) covers `0 ≤ c ≤ L⁻²` on a block of
length `L`; the formalized parent-block estimate is only `|q₃| ≤ 2K`.  The ceil/floor split
`K₁ = ⌈K/2⌉`, `K₂ = ⌊K/2⌋` (`cubicLeftHalfLength`, `cubicRightHalfLength`) repairs this, since
`2 Kᵢ² ≤ K²` for `K ≥ 3` (`cubicHalfLengths_sq_le`).  This file supplies the missing exact algebra
and the evaluator bridge.

## Contents

* `realBlockMoment L m a b c = ∑_{k<L} (k/L)^m e(a k + b k² + c k³)` with *real* coefficients.
* **Exact recombination** `cubicMoment_half_split`: for `K = K₁ + K₂`, `K₁,K₂ > 0`,
  `μ_m(K;q) = (K₁/K)^m μ_m(K₁; q₁/K, q₂/K², q₃/K³)
     + e(d) ∑_{i≤m} C(m,i) (K₁/K)^{m-i} (K₂/K)^i μ_i(K₂; a₂, b₂, q₃/K³)`.
* **Coefficient mass** `halfWeight_norm_sum_eq_one`: the weights of the second term sum to `1`;
  `halfRecombine_error_le`: two subblock families accurate to `ε` give total error `≤ 2ε`.
* `halfCubic_abs_le`: `|q₃| ≤ 2K` and `2Kᵢ² ≤ K²` give `|q₃/K³| ≤ 1/Kᵢ²` (Hiary's range, `μ = 1`).
* **Adapters** for a paper-form evaluator: periodic reduction of real `a, b` mod `1`
  (`realBlockMoment_reduce`), the sign adapter via complex conjugation
  (`realBlockMoment_neg_eq_conj`, `cubicPrefixMoment_eq_conj_neg`), and the endpoint term `k = L`
  (`paperCubicSum_eq`).  `realMomentAccuracy_of_paper` composes them.
* `cubicMomentSpec_of_real`: a real-coefficient evaluator with accuracy `ε` on `|c| ≤ L⁻²`
  yields `CubicMomentSpec` with accuracy `2ε` on the full `|q₃| ≤ 2K` range.  For `K < 3`
  (at most two samples) the evaluator is the exact moment.

No analytic input is assumed beyond accuracy hypotheses.  Running time is not modelled.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ### Real-coefficient moments and the unit phase under conjugation -/

/-- The `m`-th normalized moment of a block of length `L` with real phase coefficients. -/
noncomputable def realBlockMoment (L m : ℕ) (a b c : ℝ) : ℂ :=
  ∑ k ∈ Finset.range L, (((k : ℂ) / (L : ℂ)) ^ m) *
    unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2 + c * (k : ℝ) ^ 3)

/-- The paper's cubic sum `H(L,j;a,b,c) = ∑_{k=0}^{L} (k/L)^j e(a k + b k² + c k³)`. -/
noncomputable def paperCubicSum (L j : ℕ) (a b c : ℝ) : ℂ :=
  ∑ k ∈ Finset.range (L + 1), (((k : ℂ) / (L : ℂ)) ^ j) *
    unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2 + c * (k : ℝ) ^ 3)

theorem unitPhase_neg_eq_conj (x : ℝ) : unitPhase (-x) = (starRingEnd ℂ) (unitPhase x) := by
  have h : ∀ y : ℝ, 2 * Real.pi * Complex.I * (y : ℂ) = ((2 * Real.pi * y : ℝ) : ℂ) * Complex.I := by
    intro y
    push_cast
    ring
  unfold unitPhase
  rw [h, h, ← Complex.exp_conj, map_mul (starRingEnd ℂ), Complex.conj_ofReal, Complex.conj_I]
  congr 1
  push_cast
  ring

theorem cubicBlockPhase_eq_conj_neg (K k : ℕ) (q₁ q₂ q₃ : ℤ) :
    cubicBlockPhase K k q₁ q₂ q₃ = (starRingEnd ℂ) (cubicBlockPhase K k (-q₁) (-q₂) (-q₃)) := by
  unfold cubicBlockPhase
  rw [← unitPhase_neg_eq_conj]
  congr 1
  push_cast
  ring

/-- **Sign adapter (integer keys).**  `μ(q) = conj μ(-q)`. -/
theorem cubicPrefixMoment_eq_conj_neg (K s m : ℕ) (q₁ q₂ q₃ : ℤ) :
    cubicPrefixMoment K s m q₁ q₂ q₃ =
      (starRingEnd ℂ) (cubicPrefixMoment K s m (-q₁) (-q₂) (-q₃)) := by
  unfold cubicPrefixMoment
  rw [map_sum (starRingEnd ℂ)]
  apply Finset.sum_congr rfl
  intro k _
  rw [map_mul (starRingEnd ℂ), map_pow (starRingEnd ℂ), map_div₀ (starRingEnd ℂ),
    map_natCast (starRingEnd ℂ) k, map_natCast (starRingEnd ℂ) K, ← cubicBlockPhase_eq_conj_neg]

/-- **Sign adapter for the named contract.**  An evaluator accurate on the negated keys, conjugated,
is accurate on the original keys, with the same `|q₃| ≤ 2K` range. -/
theorem cubicMomentSpec_conj (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ) (ε : ℝ)
    (h : CubicMomentSpec eval ε) :
    CubicMomentSpec
      (fun K s m q₁ q₂ q₃ => (starRingEnd ℂ) (eval K s m (-q₁) (-q₂) (-q₃))) ε := by
  intro K m q₁ q₂ q₃ hq
  have h' := h K m (-q₁) (-q₂) (-q₃) (by rwa [abs_neg])
  show ‖(starRingEnd ℂ) (eval K K m (-q₁) (-q₂) (-q₃)) - cubicPrefixMoment K K m q₁ q₂ q₃‖ ≤ ε
  rw [cubicPrefixMoment_eq_conj_neg K K m q₁ q₂ q₃, ← map_sub (starRingEnd ℂ), Complex.norm_conj]
  exact h'

theorem realBlockMoment_neg_eq_conj (L m : ℕ) (a b c : ℝ) :
    realBlockMoment L m (-a) (-b) (-c) = (starRingEnd ℂ) (realBlockMoment L m a b c) := by
  unfold realBlockMoment
  rw [map_sum (starRingEnd ℂ)]
  apply Finset.sum_congr rfl
  intro k _
  have harg : -a * (k : ℝ) + -b * (k : ℝ) ^ 2 + -c * (k : ℝ) ^ 3 =
      -(a * (k : ℝ) + b * (k : ℝ) ^ 2 + c * (k : ℝ) ^ 3) := by ring
  rw [map_mul (starRingEnd ℂ), map_pow (starRingEnd ℂ), map_div₀ (starRingEnd ℂ),
    map_natCast (starRingEnd ℂ) k, map_natCast (starRingEnd ℂ) L, ← unitPhase_neg_eq_conj, harg]

/-- **Periodic reduction (real coefficients).**  `a, b` matter only mod `1`. -/
theorem realBlockMoment_reduce (L m : ℕ) (a b c : ℝ) :
    realBlockMoment L m a b c = realBlockMoment L m (Int.fract a) (Int.fract b) c := by
  unfold realBlockMoment
  apply Finset.sum_congr rfl
  intro k _
  have harg : a * (k : ℝ) + b * (k : ℝ) ^ 2 + c * (k : ℝ) ^ 3 =
      (Int.fract a * (k : ℝ) + Int.fract b * (k : ℝ) ^ 2 + c * (k : ℝ) ^ 3) +
        (((Int.floor a) * (k : ℤ) + (Int.floor b) * (k : ℤ) ^ 2 : ℤ) : ℝ) := by
    have ha : Int.fract a = a - ((Int.floor a : ℤ) : ℝ) := rfl
    have hb : Int.fract b = b - ((Int.floor b : ℤ) : ℝ) := rfl
    rw [ha, hb]
    push_cast
    ring
  rw [harg, unitPhase_add_int]

/-- **Endpoint adapter.**  The paper sum over `k = 0..L` is the block moment plus the single
exactly computable endpoint term `e(aL + bL² + cL³)`. -/
theorem paperCubicSum_eq (L j : ℕ) (hL : 0 < L) (a b c : ℝ) :
    paperCubicSum L j a b c =
      realBlockMoment L j a b c +
        unitPhase (a * (L : ℝ) + b * (L : ℝ) ^ 2 + c * (L : ℝ) ^ 3) := by
  have hLc : (L : ℂ) ≠ 0 := Nat.cast_ne_zero.2 hL.ne'
  unfold paperCubicSum realBlockMoment
  rw [Finset.sum_range_succ, div_self hLc, one_pow, one_mul]

/-- Accuracy of a paper-form cubic evaluator (`a, b ∈ [0,1)`, `0 ≤ c ≤ L⁻²`, i.e. `μ = 1`). -/
def PaperCubicAccuracy (G : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (ε : ℝ) : Prop :=
  ∀ (L j : ℕ) (a b c : ℝ), 0 < L → 0 ≤ a → a < 1 → 0 ≤ b → b < 1 → 0 ≤ c →
    c ≤ 1 / (L : ℝ) ^ 2 → ‖G L j a b c - paperCubicSum L j a b c‖ ≤ ε

/-- Accuracy of a real-coefficient block-moment evaluator on `|c| ≤ L⁻²`. -/
def RealMomentAccuracy (R : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (ε : ℝ) : Prop :=
  ∀ (L m : ℕ) (a b c : ℝ), 0 < L → |c| ≤ 1 / (L : ℝ) ^ 2 →
    ‖R L m a b c - realBlockMoment L m a b c‖ ≤ ε

/-- From a paper-form evaluator `G` to a real-coefficient evaluator on all real `a, b` and signed
`c`: reduce `a, b` mod `1`, conjugate when `c < 0`, subtract the endpoint term. -/
noncomputable def realFromPaper (G : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (L m : ℕ) (a b c : ℝ) : ℂ :=
  if 0 ≤ c then
    G L m (Int.fract a) (Int.fract b) c -
      unitPhase (Int.fract a * (L : ℝ) + Int.fract b * (L : ℝ) ^ 2 + c * (L : ℝ) ^ 3)
  else
    (starRingEnd ℂ)
      (G L m (Int.fract (-a)) (Int.fract (-b)) (-c) -
        unitPhase (Int.fract (-a) * (L : ℝ) + Int.fract (-b) * (L : ℝ) ^ 2 +
          (-c) * (L : ℝ) ^ 3))

theorem realMomentAccuracy_of_paper (G : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (ε : ℝ)
    (hG : PaperCubicAccuracy G ε) : RealMomentAccuracy (realFromPaper G) ε := by
  intro L m a b c hL hc
  by_cases hc0 : 0 ≤ c
  · unfold realFromPaper
    rw [if_pos hc0]
    have hGa := hG L m (Int.fract a) (Int.fract b) c hL (Int.fract_nonneg a) (Int.fract_lt_one a)
      (Int.fract_nonneg b) (Int.fract_lt_one b) hc0 (le_trans (le_abs_self c) hc)
    have e := paperCubicSum_eq L m hL (Int.fract a) (Int.fract b) c
    rw [realBlockMoment_reduce L m a b c]
    have key : G L m (Int.fract a) (Int.fract b) c -
          unitPhase (Int.fract a * (L : ℝ) + Int.fract b * (L : ℝ) ^ 2 + c * (L : ℝ) ^ 3) -
        realBlockMoment L m (Int.fract a) (Int.fract b) c =
      G L m (Int.fract a) (Int.fract b) c - paperCubicSum L m (Int.fract a) (Int.fract b) c := by
      rw [e]
      ring
    rw [key]
    exact hGa
  · have hc1 : 0 ≤ -c := by linarith [not_le.1 hc0]
    have hc2 : -c ≤ 1 / (L : ℝ) ^ 2 := by
      have := neg_le_abs c
      linarith
    unfold realFromPaper
    rw [if_neg hc0]
    have hGa := hG L m (Int.fract (-a)) (Int.fract (-b)) (-c) hL (Int.fract_nonneg _)
      (Int.fract_lt_one _) (Int.fract_nonneg _) (Int.fract_lt_one _) hc1 hc2
    have e := paperCubicSum_eq L m hL (Int.fract (-a)) (Int.fract (-b)) (-c)
    have hneg := realBlockMoment_neg_eq_conj L m (-a) (-b) (-c)
    rw [neg_neg, neg_neg, neg_neg] at hneg
    rw [hneg, ← map_sub (starRingEnd ℂ), Complex.norm_conj,
      realBlockMoment_reduce L m (-a) (-b) (-c)]
    have key : G L m (Int.fract (-a)) (Int.fract (-b)) (-c) -
          unitPhase (Int.fract (-a) * (L : ℝ) + Int.fract (-b) * (L : ℝ) ^ 2 +
            (-c) * (L : ℝ) ^ 3) -
        realBlockMoment L m (Int.fract (-a)) (Int.fract (-b)) (-c) =
      G L m (Int.fract (-a)) (Int.fract (-b)) (-c) -
        paperCubicSum L m (Int.fract (-a)) (Int.fract (-b)) (-c) := by
      rw [e]
      ring
    rw [key]
    exact hGa

/-! ### The exact half-block split -/

noncomputable def halfPhaseConst (K K1 : ℕ) (q₁ q₂ q₃ : ℤ) : ℝ :=
  (q₁ : ℝ) * (K1 : ℝ) / (K : ℝ) + (q₂ : ℝ) * (K1 : ℝ) ^ 2 / (K : ℝ) ^ 2
    + (q₃ : ℝ) * (K1 : ℝ) ^ 3 / (K : ℝ) ^ 3

noncomputable def halfLin (K K1 : ℕ) (q₁ q₂ q₃ : ℤ) : ℝ :=
  (q₁ : ℝ) / (K : ℝ) + 2 * (q₂ : ℝ) * (K1 : ℝ) / (K : ℝ) ^ 2
    + 3 * (q₃ : ℝ) * (K1 : ℝ) ^ 2 / (K : ℝ) ^ 3

noncomputable def halfQuad (K K1 : ℕ) (q₂ q₃ : ℤ) : ℝ :=
  (q₂ : ℝ) / (K : ℝ) ^ 2 + 3 * (q₃ : ℝ) * (K1 : ℝ) / (K : ℝ) ^ 3

/-- The binomial weight `C(m,i) (K₁/K)^{m-i} (K₂/K)^i`. -/
noncomputable def halfWeight (K K1 K2 m i : ℕ) : ℂ :=
  (m.choose i : ℂ) * ((K1 : ℂ) / (K : ℂ)) ^ (m - i) * ((K2 : ℂ) / (K : ℂ)) ^ i

theorem cubicBlockPhase_eq_real (K k : ℕ) (hK : 0 < K) (q₁ q₂ q₃ : ℤ) :
    cubicBlockPhase K k q₁ q₂ q₃ =
      unitPhase ((q₁ : ℝ) / (K : ℝ) * (k : ℝ) + (q₂ : ℝ) / (K : ℝ) ^ 2 * (k : ℝ) ^ 2
        + (q₃ : ℝ) / (K : ℝ) ^ 3 * (k : ℝ) ^ 3) := by
  have hK0 : (K : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hK)
  unfold cubicBlockPhase
  congr 1
  field_simp [hK0]
  <;> ring

/-- Recentering at the split point `K₁`: the phase of sample `K₁ + j` is a constant phase times a
cubic phase in `j` with coefficients `(halfLin, halfQuad, q₃/K³)`. -/
theorem cubicBlockPhase_shift (K K1 j : ℕ) (hK : 0 < K) (q₁ q₂ q₃ : ℤ) :
    cubicBlockPhase K (K1 + j) q₁ q₂ q₃ =
      unitPhase (halfPhaseConst K K1 q₁ q₂ q₃) *
        unitPhase (halfLin K K1 q₁ q₂ q₃ * (j : ℝ) + halfQuad K K1 q₂ q₃ * (j : ℝ) ^ 2
          + (q₃ : ℝ) / (K : ℝ) ^ 3 * (j : ℝ) ^ 3) := by
  have hK0 : (K : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hK)
  rw [← unitPhase_add]
  unfold cubicBlockPhase halfPhaseConst halfLin halfQuad
  congr 1
  push_cast
  field_simp [hK0]
  <;> ring

theorem left_half_sum (K K1 m : ℕ) (hK : 0 < K) (hK1 : 0 < K1) (q₁ q₂ q₃ : ℤ) :
    ∑ k ∈ Finset.range K1, (((k : ℂ) / (K : ℂ)) ^ m) * cubicBlockPhase K k q₁ q₂ q₃ =
      ((K1 : ℂ) / (K : ℂ)) ^ m *
        realBlockMoment K1 m ((q₁ : ℝ) / (K : ℝ)) ((q₂ : ℝ) / (K : ℝ) ^ 2)
          ((q₃ : ℝ) / (K : ℝ) ^ 3) := by
  have hKc : (K : ℂ) ≠ 0 := Nat.cast_ne_zero.2 hK.ne'
  have hK1c : (K1 : ℂ) ≠ 0 := Nat.cast_ne_zero.2 hK1.ne'
  unfold realBlockMoment
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k _
  rw [cubicBlockPhase_eq_real K k hK]
  have hk : ((k : ℂ) / (K : ℂ)) = ((K1 : ℂ) / (K : ℂ)) * ((k : ℂ) / (K1 : ℂ)) := by
    field_simp [hKc, hK1c]
    <;> ring
  rw [hk, mul_pow]
  ring

theorem shifted_pow (K K1 K2 j m : ℕ) (hK : 0 < K) (hK2 : 0 < K2) :
    (((K1 + j : ℕ) : ℂ) / (K : ℂ)) ^ m =
      ∑ i ∈ Finset.range (m + 1), halfWeight K K1 K2 m i * ((j : ℂ) / (K2 : ℂ)) ^ i := by
  have hKc : (K : ℂ) ≠ 0 := Nat.cast_ne_zero.2 hK.ne'
  have hK2c : (K2 : ℂ) ≠ 0 := Nat.cast_ne_zero.2 hK2.ne'
  have h1 : (((K1 + j : ℕ) : ℂ) / (K : ℂ)) = (j : ℂ) / (K : ℂ) + (K1 : ℂ) / (K : ℂ) := by
    push_cast
    ring
  have h2 : (j : ℂ) / (K : ℂ) = ((K2 : ℂ) / (K : ℂ)) * ((j : ℂ) / (K2 : ℂ)) := by
    field_simp [hKc, hK2c]
    <;> ring
  rw [h1, add_pow]
  apply Finset.sum_congr rfl
  intro i _
  unfold halfWeight
  rw [h2, mul_pow]
  ring

theorem shifted_half_sum (K K1 K2 m : ℕ) (hK : 0 < K) (hK2 : 0 < K2) (q₁ q₂ q₃ : ℤ) :
    ∑ j ∈ Finset.range K2,
        ((((K1 + j : ℕ) : ℂ) / (K : ℂ)) ^ m) * cubicBlockPhase K (K1 + j) q₁ q₂ q₃ =
      unitPhase (halfPhaseConst K K1 q₁ q₂ q₃) *
        ∑ i ∈ Finset.range (m + 1), halfWeight K K1 K2 m i *
          realBlockMoment K2 i (halfLin K K1 q₁ q₂ q₃) (halfQuad K K1 q₂ q₃)
            ((q₃ : ℝ) / (K : ℝ) ^ 3) := by
  unfold realBlockMoment
  calc ∑ j ∈ Finset.range K2,
        ((((K1 + j : ℕ) : ℂ) / (K : ℂ)) ^ m) * cubicBlockPhase K (K1 + j) q₁ q₂ q₃
      = ∑ j ∈ Finset.range K2, ∑ i ∈ Finset.range (m + 1),
          unitPhase (halfPhaseConst K K1 q₁ q₂ q₃) *
            (halfWeight K K1 K2 m i *
              (((j : ℂ) / (K2 : ℂ)) ^ i *
                unitPhase (halfLin K K1 q₁ q₂ q₃ * (j : ℝ) + halfQuad K K1 q₂ q₃ * (j : ℝ) ^ 2
                  + (q₃ : ℝ) / (K : ℝ) ^ 3 * (j : ℝ) ^ 3))) := by
        apply Finset.sum_congr rfl
        intro j _
        rw [cubicBlockPhase_shift K K1 j hK, shifted_pow K K1 K2 j m hK hK2, Finset.sum_mul]
        apply Finset.sum_congr rfl
        intro i _
        ring
    _ = ∑ i ∈ Finset.range (m + 1), ∑ j ∈ Finset.range K2,
          unitPhase (halfPhaseConst K K1 q₁ q₂ q₃) *
            (halfWeight K K1 K2 m i *
              (((j : ℂ) / (K2 : ℂ)) ^ i *
                unitPhase (halfLin K K1 q₁ q₂ q₃ * (j : ℝ) + halfQuad K K1 q₂ q₃ * (j : ℝ) ^ 2
                  + (q₃ : ℝ) / (K : ℝ) ^ 3 * (j : ℝ) ^ 3))) :=
        Finset.sum_comm
    _ = unitPhase (halfPhaseConst K K1 q₁ q₂ q₃) *
        ∑ i ∈ Finset.range (m + 1), halfWeight K K1 K2 m i *
          ∑ j ∈ Finset.range K2,
            (((j : ℂ) / (K2 : ℂ)) ^ i *
              unitPhase (halfLin K K1 q₁ q₂ q₃ * (j : ℝ) + halfQuad K K1 q₂ q₃ * (j : ℝ) ^ 2
                + (q₃ : ℝ) / (K : ℝ) ^ 3 * (j : ℝ) ^ 3)) := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro i _
        rw [Finset.mul_sum, Finset.mul_sum]

/-- **Exact half-block recombination.**  For `K = K₁ + K₂` with both parts positive. -/
theorem cubicMoment_half_split (K K1 K2 m : ℕ) (hK : K = K1 + K2) (hK1 : 0 < K1)
    (hK2 : 0 < K2) (q₁ q₂ q₃ : ℤ) :
    cubicMoment K m q₁ q₂ q₃ =
      ((K1 : ℂ) / (K : ℂ)) ^ m *
          realBlockMoment K1 m ((q₁ : ℝ) / (K : ℝ)) ((q₂ : ℝ) / (K : ℝ) ^ 2)
            ((q₃ : ℝ) / (K : ℝ) ^ 3) +
        unitPhase (halfPhaseConst K K1 q₁ q₂ q₃) *
          ∑ i ∈ Finset.range (m + 1), halfWeight K K1 K2 m i *
            realBlockMoment K2 i (halfLin K K1 q₁ q₂ q₃) (halfQuad K K1 q₂ q₃)
              ((q₃ : ℝ) / (K : ℝ) ^ 3) := by
  have hKpos : 0 < K := by omega
  have hs := Finset.sum_range_add
    (fun k => ((k : ℂ) / (K : ℂ)) ^ m * cubicBlockPhase K k q₁ q₂ q₃) K1 K2
  rw [← hK] at hs
  unfold cubicMoment
  rw [hs, left_half_sum K K1 m hKpos hK1 q₁ q₂ q₃, shifted_half_sum K K1 K2 m hKpos hK2 q₁ q₂ q₃]

/-! ### Coefficient mass and error transfer -/

theorem halfWeight_norm (K K1 K2 m i : ℕ) :
    ‖halfWeight K K1 K2 m i‖ =
      (m.choose i : ℝ) * ((K1 : ℝ) / (K : ℝ)) ^ (m - i) * ((K2 : ℝ) / (K : ℝ)) ^ i := by
  unfold halfWeight
  rw [norm_mul, norm_mul, norm_pow, norm_pow, norm_div, norm_div, Complex.norm_natCast,
    Complex.norm_natCast, Complex.norm_natCast, Complex.norm_natCast]

/-- The coefficient masses of the second recombination term sum to exactly `1`. -/
theorem halfWeight_norm_sum_eq_one (K K1 K2 m : ℕ) (hK : K1 + K2 = K) (hKpos : 0 < K) :
    ∑ i ∈ Finset.range (m + 1), ‖halfWeight K K1 K2 m i‖ = 1 := by
  have hKr : (K : ℝ) ≠ 0 := by exact_mod_cast hKpos.ne'
  have hsum : (K2 : ℝ) / (K : ℝ) + (K1 : ℝ) / (K : ℝ) = 1 := by
    rw [← add_div]
    have : (K2 : ℝ) + (K1 : ℝ) = (K : ℝ) := by
      rw [add_comm]
      exact_mod_cast hK
    rw [this, div_self hKr]
  have hs : ∑ i ∈ Finset.range (m + 1), ‖halfWeight K K1 K2 m i‖ =
      ((K2 : ℝ) / (K : ℝ) + (K1 : ℝ) / (K : ℝ)) ^ m := by
    rw [add_pow]
    apply Finset.sum_congr rfl
    intro i _
    rw [halfWeight_norm]
    ring
  rw [hs, hsum, one_pow]

/-- The recombination of two half-block moment families. -/
noncomputable def halfRecombine (K K1 K2 : ℕ) (q₁ q₂ q₃ : ℤ) (E1 E2 : ℕ → ℂ) (m : ℕ) : ℂ :=
  ((K1 : ℂ) / (K : ℂ)) ^ m * E1 m +
    unitPhase (halfPhaseConst K K1 q₁ q₂ q₃) *
      ∑ i ∈ Finset.range (m + 1), halfWeight K K1 K2 m i * E2 i

/-- **Error transfer.**  Two half-block families, each within `ε`, recombine to within `2ε`
(coefficient masses `(K₁/K)^m ≤ 1` and exactly `1`). -/
theorem halfRecombine_error_le (K K1 K2 m : ℕ) (hK : K1 + K2 = K) (hKpos : 0 < K) (φ : ℂ)
    (hφ : ‖φ‖ = 1) (E1 μ1 E2 μ2 : ℕ → ℂ) (ε : ℝ) (h1 : ‖E1 m - μ1 m‖ ≤ ε)
    (h2 : ∀ i ∈ Finset.range (m + 1), ‖E2 i - μ2 i‖ ≤ ε) :
    ‖(((K1 : ℂ) / (K : ℂ)) ^ m * E1 m +
          φ * ∑ i ∈ Finset.range (m + 1), halfWeight K K1 K2 m i * E2 i) -
        (((K1 : ℂ) / (K : ℂ)) ^ m * μ1 m +
          φ * ∑ i ∈ Finset.range (m + 1), halfWeight K K1 K2 m i * μ2 i)‖ ≤ 2 * ε := by
  have hKr : (0 : ℝ) < (K : ℝ) := by exact_mod_cast hKpos
  have hA : ‖((K1 : ℂ) / (K : ℂ)) ^ m‖ ≤ 1 := by
    rw [norm_pow, norm_div, Complex.norm_natCast, Complex.norm_natCast]
    apply pow_le_one₀ (by positivity)
    rw [div_le_one hKr]
    exact_mod_cast (by omega : K1 ≤ K)
  have hdiff : (((K1 : ℂ) / (K : ℂ)) ^ m * E1 m +
          φ * ∑ i ∈ Finset.range (m + 1), halfWeight K K1 K2 m i * E2 i) -
        (((K1 : ℂ) / (K : ℂ)) ^ m * μ1 m +
          φ * ∑ i ∈ Finset.range (m + 1), halfWeight K K1 K2 m i * μ2 i) =
      ((K1 : ℂ) / (K : ℂ)) ^ m * (E1 m - μ1 m) +
        φ * ∑ i ∈ Finset.range (m + 1), halfWeight K K1 K2 m i * (E2 i - μ2 i) := by
    have hs : ∑ i ∈ Finset.range (m + 1), halfWeight K K1 K2 m i * (E2 i - μ2 i) =
        ∑ i ∈ Finset.range (m + 1), halfWeight K K1 K2 m i * E2 i -
          ∑ i ∈ Finset.range (m + 1), halfWeight K K1 K2 m i * μ2 i := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl (fun i _ => mul_sub _ _ _)
    rw [hs]
    ring
  rw [hdiff]
  refine (norm_add_le _ _).trans ?_
  have t1 : ‖((K1 : ℂ) / (K : ℂ)) ^ m * (E1 m - μ1 m)‖ ≤ ε := by
    rw [norm_mul]
    calc ‖((K1 : ℂ) / (K : ℂ)) ^ m‖ * ‖E1 m - μ1 m‖ ≤ 1 * ε :=
          mul_le_mul hA h1 (norm_nonneg _) zero_le_one
      _ = ε := one_mul _
  have t2 : ‖φ * ∑ i ∈ Finset.range (m + 1), halfWeight K K1 K2 m i * (E2 i - μ2 i)‖ ≤ ε := by
    rw [norm_mul, hφ, one_mul]
    calc ‖∑ i ∈ Finset.range (m + 1), halfWeight K K1 K2 m i * (E2 i - μ2 i)‖
        ≤ ∑ i ∈ Finset.range (m + 1), ‖halfWeight K K1 K2 m i * (E2 i - μ2 i)‖ :=
          norm_sum_le _ _
      _ ≤ ∑ i ∈ Finset.range (m + 1), ‖halfWeight K K1 K2 m i‖ * ε := by
          apply Finset.sum_le_sum
          intro i hi
          rw [norm_mul]
          exact mul_le_mul_of_nonneg_left (h2 i hi) (norm_nonneg _)
      _ = (∑ i ∈ Finset.range (m + 1), ‖halfWeight K K1 K2 m i‖) * ε := by
          rw [Finset.sum_mul]
      _ = ε := by rw [halfWeight_norm_sum_eq_one K K1 K2 m hK hKpos, one_mul]
  linarith

/-- The recombination of two accurate half-block families approximates `cubicMoment K m q`
within `2ε`. -/
theorem halfRecombine_cubicMoment_error_le (K K1 K2 m : ℕ) (hK : K = K1 + K2) (hK1 : 0 < K1)
    (hK2 : 0 < K2) (q₁ q₂ q₃ : ℤ) (E1 E2 : ℕ → ℂ) (ε : ℝ)
    (h1 : ‖E1 m - realBlockMoment K1 m ((q₁ : ℝ) / (K : ℝ)) ((q₂ : ℝ) / (K : ℝ) ^ 2)
      ((q₃ : ℝ) / (K : ℝ) ^ 3)‖ ≤ ε)
    (h2 : ∀ i ∈ Finset.range (m + 1),
      ‖E2 i - realBlockMoment K2 i (halfLin K K1 q₁ q₂ q₃) (halfQuad K K1 q₂ q₃)
        ((q₃ : ℝ) / (K : ℝ) ^ 3)‖ ≤ ε) :
    ‖halfRecombine K K1 K2 q₁ q₂ q₃ E1 E2 m - cubicMoment K m q₁ q₂ q₃‖ ≤ 2 * ε := by
  have hKpos : 0 < K := by omega
  rw [cubicMoment_half_split K K1 K2 m hK hK1 hK2 q₁ q₂ q₃]
  exact halfRecombine_error_le K K1 K2 m hK.symm hKpos
    (unitPhase (halfPhaseConst K K1 q₁ q₂ q₃)) (unitPhase_norm _) E1
    (fun m' => realBlockMoment K1 m' ((q₁ : ℝ) / (K : ℝ)) ((q₂ : ℝ) / (K : ℝ) ^ 2)
      ((q₃ : ℝ) / (K : ℝ) ^ 3)) E2
    (fun i => realBlockMoment K2 i (halfLin K K1 q₁ q₂ q₃) (halfQuad K K1 q₂ q₃)
      ((q₃ : ℝ) / (K : ℝ) ^ 3)) ε h1 h2

/-! ### Hiary's coefficient range on the halves, and the bridge to `CubicMomentSpec` -/

/-- `|q₃| ≤ 2K` and `2 Kᵢ² ≤ K²` give `|q₃/K³| ≤ 1/Kᵢ²`: Hiary's range at `μ = 1`. -/
theorem halfCubic_abs_le (K Ki : ℕ) (hK : 0 < K) (hKi : 0 < Ki) (q₃ : ℤ)
    (hq : |q₃| ≤ 2 * (K : ℤ)) (hsq : 2 * (Ki : ℝ) ^ 2 ≤ (K : ℝ) ^ 2) :
    |(q₃ : ℝ) / (K : ℝ) ^ 3| ≤ 1 / (Ki : ℝ) ^ 2 := by
  have hKr : (0 : ℝ) < (K : ℝ) := by exact_mod_cast hK
  have hKir : (0 : ℝ) < (Ki : ℝ) := by exact_mod_cast hKi
  have hq' : |(q₃ : ℝ)| ≤ 2 * (K : ℝ) := by exact_mod_cast hq
  rw [abs_div, abs_of_pos (by positivity : (0 : ℝ) < (K : ℝ) ^ 3),
    div_le_div_iff₀ (by positivity) (by positivity)]
  calc |(q₃ : ℝ)| * (Ki : ℝ) ^ 2 ≤ (2 * (K : ℝ)) * (Ki : ℝ) ^ 2 :=
        mul_le_mul_of_nonneg_right hq' (by positivity)
    _ = (K : ℝ) * (2 * (Ki : ℝ) ^ 2) := by ring
    _ ≤ (K : ℝ) * (K : ℝ) ^ 2 := mul_le_mul_of_nonneg_left hsq hKr.le
    _ = 1 * (K : ℝ) ^ 3 := by ring

/-- The middle-band evaluator built from a real-coefficient half-block evaluator `R`:
split `K` as `⌈K/2⌉ + ⌊K/2⌋` and recombine.  For `K < 3` (at most two samples) the exact moment
is returned.  Only queried with `s = K`. -/
noncomputable def cubicEvalFromReal (R : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (K s m : ℕ) (q₁ q₂ q₃ : ℤ) :
    ℂ :=
  if K < 3 then cubicPrefixMoment K s m q₁ q₂ q₃ else
    halfRecombine K (cubicLeftHalfLength K) (cubicRightHalfLength K) q₁ q₂ q₃
      (fun i => R (cubicLeftHalfLength K) i ((q₁ : ℝ) / (K : ℝ)) ((q₂ : ℝ) / (K : ℝ) ^ 2)
        ((q₃ : ℝ) / (K : ℝ) ^ 3))
      (fun i => R (cubicRightHalfLength K) i
        (halfLin K (cubicLeftHalfLength K) q₁ q₂ q₃) (halfQuad K (cubicLeftHalfLength K) q₂ q₃)
        ((q₃ : ℝ) / (K : ℝ) ^ 3)) m

/-- **Bridge.**  A real-coefficient evaluator with accuracy `ε` on `|c| ≤ L⁻²` yields
`CubicMomentSpec` with accuracy `2ε` on the formalized range `|q₃| ≤ 2K`. -/
theorem cubicMomentSpec_of_real (R : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (ε : ℝ)
    (hR : RealMomentAccuracy R ε) : CubicMomentSpec (cubicEvalFromReal R) (2 * ε) := by
  have hε : 0 ≤ ε := le_trans (norm_nonneg _) (hR 1 0 0 0 0 Nat.one_pos (by norm_num))
  intro K m q₁ q₂ q₃ hq
  by_cases hK3 : K < 3
  · unfold cubicEvalFromReal
    rw [if_pos hK3, sub_self, norm_zero]
    linarith
  · have hK3' : 3 ≤ K := not_lt.1 hK3
    obtain ⟨hp1, hp2⟩ := cubicHalfLengths_pos K hK3'
    obtain ⟨hs1, hs2⟩ := cubicHalfLengths_sq_le K hK3'
    have hadd := cubicHalfLengths_add K
    have hKpos : 0 < K := by omega
    have hc1 := halfCubic_abs_le K (cubicLeftHalfLength K) hKpos hp1 q₃ hq hs1
    have hc2 := halfCubic_abs_le K (cubicRightHalfLength K) hKpos hp2 q₃ hq hs2
    unfold cubicEvalFromReal
    rw [if_neg hK3]
    exact halfRecombine_cubicMoment_error_le K (cubicLeftHalfLength K) (cubicRightHalfLength K) m
      hadd.symm hp1 hp2 q₁ q₂ q₃
      (fun i => R (cubicLeftHalfLength K) i ((q₁ : ℝ) / (K : ℝ)) ((q₂ : ℝ) / (K : ℝ) ^ 2)
        ((q₃ : ℝ) / (K : ℝ) ^ 3))
      (fun i => R (cubicRightHalfLength K) i
        (halfLin K (cubicLeftHalfLength K) q₁ q₂ q₃) (halfQuad K (cubicLeftHalfLength K) q₂ q₃)
        ((q₃ : ℝ) / (K : ℝ) ^ 3)) ε
      (hR (cubicLeftHalfLength K) m _ _ _ hp1 hc1)
      (fun i _ => hR (cubicRightHalfLength K) i _ _ _ hp2 hc2)

/-- Composite: a paper-form cubic evaluator (Hiary Thm 2.2, `μ = 1`) with accuracy `ε` gives
`CubicMomentSpec` with accuracy `2ε`. -/
theorem cubicMomentSpec_of_paper (G : ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (ε : ℝ)
    (hG : PaperCubicAccuracy G ε) :
    CubicMomentSpec (cubicEvalFromReal (realFromPaper G)) (2 * ε) :=
  cubicMomentSpec_of_real _ ε (realMomentAccuracy_of_paper G ε hG)

end ThreeTen
end DirichletDivisor
