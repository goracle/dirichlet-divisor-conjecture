module

public import DirichletDivisor.FrequencyLocalized.QuadOuterLinearSplit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Clean error budget for the linear three-piece split

The two side pieces each have length at most `K`, and the middle piece has length
`2g/|θ|`.  Hence the total error is at most
`2 K^j rate(β,g) K + K^j (4/√β) (2g/|θ|)` with
`rate(β,g) = 2(4πβ)⁻² / (g/2β)³ + 1/(2πg)`.
The first term decreases in `g` (like `g⁻¹`), the second increases linearly, which is the
tuning problem for `g`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Per-unit-length error rate on a side piece where `|α - θ y| ≥ g`. -/
noncomputable def quadOuterSideRate (β g : ℝ) : ℝ :=
  2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3 + 1 / (2 * Real.pi * g)

theorem quadOuterSideRate_nonneg (β g : ℝ) (hβ : 0 < β) (hg : 0 < g) :
    0 ≤ quadOuterSideRate β g := by
  unfold quadOuterSideRate
  positivity

theorem quadOuter_linear_split_posθ_budget (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β)
    (hK : 0 ≤ K) (hθ : 0 < θ) (g a d : ℝ) (hg : 0 < g) (ha : 0 ≤ a)
    (hab : a ≤ (α - g) / θ) (hbd : (α + g) / θ ≤ d) (hdK : d ≤ K) :
    ‖(∫ y in a..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in a..(α - g) / θ,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      2 * (K ^ j * quadOuterSideRate β g) * K +
        K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|) := by
  refine (quadOuter_linear_split_posθ α β θ c K j hβ hK hθ g a d hg ha hab hbd hdK).trans ?_
  have hmid : (α + g) / θ - (α - g) / θ = 2 * g / |θ| := by
    rw [abs_of_pos hθ]
    field_simp
    ring
  have hmid0 : (α - g) / θ ≤ (α + g) / θ :=
    div_le_div_of_nonneg_right (by linarith) hθ.le
  have hx1 : (α - g) / θ - a ≤ K := by linarith
  have hx2 : d - (α + g) / θ ≤ K := by linarith
  have hR : 0 ≤ K ^ j * quadOuterSideRate β g :=
    mul_nonneg (pow_nonneg hK j) (quadOuterSideRate_nonneg β g hβ hg)
  have h1 := mul_le_mul_of_nonneg_left hx1 hR
  have h2 := mul_le_mul_of_nonneg_left hx2 hR
  rw [hmid]
  unfold quadOuterSideRate at h1 h2 hR ⊢
  linarith [h1, h2]

theorem quadOuter_linear_split_negθ_budget (α β θ c K : ℝ) (j : ℕ) (hβ : 0 < β)
    (hK : 0 ≤ K) (hθ : θ < 0) (g a d : ℝ) (hg : 0 < g) (ha : 0 ≤ a)
    (hab : a ≤ (α + g) / θ) (hbd : (α - g) / θ ≤ d) (hdK : d ≤ K) :
    ‖(∫ y in a..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            quadHalfLineValue (α - θ * y) β) -
        ∫ y in (α - g) / θ..d,
          (((y : ℂ) ^ j) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
            (2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) * fresnelInf β)‖ ≤
      2 * (K ^ j * quadOuterSideRate β g) * K +
        K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|) := by
  refine (quadOuter_linear_split_negθ α β θ c K j hβ hK hθ g a d hg ha hab hbd hdK).trans ?_
  have hmid : (α - g) / θ - (α + g) / θ = 2 * g / |θ| := by
    rw [abs_of_neg hθ]
    field_simp
    ring
  have hmid0 : (α + g) / θ ≤ (α - g) / θ :=
    div_le_div_of_nonpos_of_le hθ.le (by linarith)
  have hx1 : (α + g) / θ - a ≤ K := by linarith
  have hx2 : d - (α - g) / θ ≤ K := by linarith
  have hR : 0 ≤ K ^ j * quadOuterSideRate β g :=
    mul_nonneg (pow_nonneg hK j) (quadOuterSideRate_nonneg β g hβ hg)
  have h1 := mul_le_mul_of_nonneg_left hx1 hR
  have h2 := mul_le_mul_of_nonneg_left hx2 hR
  rw [hmid]
  unfold quadOuterSideRate at h1 h2 hR ⊢
  linarith [h1, h2]

/-- For `g² ≥ β` the side rate is at most `1/g`. -/
theorem quadOuterSideRate_le_inv (β g : ℝ) (hβ : 0 < β) (hg : 0 < g) (hgβ : β ≤ g ^ 2) :
    quadOuterSideRate β g ≤ 1 / g := by
  have hpi := Real.pi_gt_three
  have hpipos : 0 < Real.pi := Real.pi_pos
  have e : 2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3 =
      β / (Real.pi ^ 2 * g ^ 3) := by
    field_simp
    ring
  have hπ2 : 9 ≤ Real.pi ^ 2 := by nlinarith
  have h1 : β / (Real.pi ^ 2 * g ^ 3) ≤ 1 / (3 * g) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    have a1 : β * g ≤ g ^ 2 * g := mul_le_mul_of_nonneg_right hgβ hg.le
    have a2 : 9 * g ^ 3 ≤ Real.pi ^ 2 * g ^ 3 :=
      mul_le_mul_of_nonneg_right hπ2 (by positivity)
    nlinarith
  have h2 : 1 / (2 * Real.pi * g) ≤ 1 / (3 * g) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith
  have h3 : 1 / (3 * g) + 1 / (3 * g) ≤ 1 / g := by
    rw [← add_div, div_le_div_iff₀ (by positivity) hg]
    nlinarith
  unfold quadOuterSideRate
  rw [e]
  linarith

/-- Simplified budget once `g² ≥ β`: a `1/g` term and a `g` term. -/
theorem quadOuter_budget_le_simple (β θ K g : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hg : 0 < g) (hgβ : β ≤ g ^ 2) :
    2 * (K ^ j * quadOuterSideRate β g) * K +
        K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|) ≤
      2 * K ^ j * K / g + 8 * K ^ j * g / (Real.sqrt β * |θ|) := by
  have hrate := quadOuterSideRate_le_inv β g hβ hg hgβ
  have h : K ^ j * quadOuterSideRate β g ≤ K ^ j * (1 / g) :=
    mul_le_mul_of_nonneg_left hrate (pow_nonneg hK j)
  have h2 : 2 * (K ^ j * quadOuterSideRate β g) * K ≤ 2 * (K ^ j * (1 / g)) * K :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h (by norm_num)) hK
  have e1 : 2 * (K ^ j * (1 / g)) * K = 2 * K ^ j * K / g := by ring
  have e2 : K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|) =
      8 * K ^ j * g / (Real.sqrt β * |θ|) := by ring
  rw [e2]
  linarith

/-- Balanced choice `g² = K √β |θ| / 4`: both budget terms equal `2 K^{j+1}/g`. -/
theorem quadOuter_budget_balanced (β θ K : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hθ : θ ≠ 0) (h4 : 4 * Real.sqrt β ≤ K * |θ|) :
    ∃ g : ℝ, 0 < g ∧ β ≤ g ^ 2 ∧ g ^ 2 = K * Real.sqrt β * |θ| / 4 ∧
      2 * K ^ j * K / g + 8 * K ^ j * g / (Real.sqrt β * |θ|) = 4 * K ^ j * K / g := by
  have hs : 0 < Real.sqrt β := Real.sqrt_pos.2 hβ
  have ht : 0 < |θ| := abs_pos.2 hθ
  have hG : 0 < K * Real.sqrt β * |θ| / 4 := by positivity
  refine ⟨Real.sqrt (K * Real.sqrt β * |θ| / 4), Real.sqrt_pos.2 hG, ?_, ?_, ?_⟩
  · rw [Real.sq_sqrt hG.le]
    have hb : Real.sqrt β ^ 2 = β := Real.sq_sqrt hβ.le
    have := mul_le_mul_of_nonneg_left h4 hs.le
    nlinarith
  · exact Real.sq_sqrt hG.le
  · set g := Real.sqrt (K * Real.sqrt β * |θ| / 4) with hgdef
    have hgpos : 0 < g := Real.sqrt_pos.2 hG
    have hg2 : g ^ 2 = K * Real.sqrt β * |θ| / 4 := Real.sq_sqrt hG.le
    have hst : Real.sqrt β * |θ| = 4 * g ^ 2 / K := by
      rw [hg2]
      field_simp
    rw [hst]
    field_simp
    ring

/-- Final budget: if `K|θ| ≥ 4√β` and `64 K^{2j+6} ≤ ε² K √β |θ|`, some admissible split width
`g` (with `g² ≥ β`) makes the two-term budget at most `ε / K²`. -/
theorem quadOuter_budget_final (β θ K ε : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hε : 0 < ε) (hθ : θ ≠ 0) (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|)) :
    ∃ g : ℝ, 0 < g ∧ β ≤ g ^ 2 ∧
      2 * K ^ j * K / g + 8 * K ^ j * g / (Real.sqrt β * |θ|) ≤ ε / K ^ 2 := by
  obtain ⟨g, hg, hgβ, hg2, hsum⟩ := quadOuter_budget_balanced β θ K j hβ hK hθ h4
  refine ⟨g, hg, hgβ, ?_⟩
  rw [hsum]
  have hmain : 4 * K ^ (j + 3) ≤ ε * g := by
    by_contra h
    push Not at h
    have hnn : 0 ≤ ε * g := by positivity
    have h1 := mul_self_lt_mul_self hnn h
    have e1 : (ε * g) * (ε * g) = ε ^ 2 * (K * Real.sqrt β * |θ| / 4) := by
      rw [← hg2]
      ring
    have e2 : (4 * K ^ (j + 3)) * (4 * K ^ (j + 3)) = 16 * K ^ (2 * j + 6) := by ring
    rw [e1, e2] at h1
    nlinarith
  rw [div_le_div_iff₀ hg (by positivity)]
  have e3 : 4 * K ^ j * K * K ^ 2 = 4 * K ^ (j + 3) := by ring
  rw [e3]
  linarith

end ThreeTen
end DirichletDivisor
