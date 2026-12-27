module

public import DirichletDivisor.FrequencyLocalized.Lemma55FamilyValue
public import DirichletDivisor.FrequencyLocalized.AiryConvexSaddle
public import DirichletDivisor.FrequencyLocalized.QuadI1RecentreBdy

@[expose] public section

set_option linter.style.whitespace false

/-!
# The explicit Airy evaluator on an arbitrary interval
`airyWinV` needs `0 ≤ p`; the recentred `I₁` windows `[a - t₀, b - t₀]` straddle `0`, so here the
negative part is reflected (`y ↦ -y` swaps `(c, η3)` to `(-c, -η3)` and contributes `(-1)^j`).
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem airyPhaseTerm_reflect (c η4 η3 η0 : ℝ) (j : ℕ) (y : ℝ) :
    airyPhaseTerm c η4 η3 η0 j (-y) = (-1 : ℂ) ^ j * airyPhaseTerm (-c) η4 (-η3) η0 j y := by
  unfold airyPhaseTerm
  have h : (-(y : ℂ)) ^ j = (-1 : ℂ) ^ j * (y : ℂ) ^ j := by rw [neg_eq_neg_one_mul, mul_pow]
  push_cast
  rw [h]
  have e : (c : ℂ) * (-(y : ℂ)) ^ 3 + (η4 : ℂ) * (-(y : ℂ)) ^ 2 + (η3 : ℂ) * (-(y : ℂ)) + (η0 : ℂ) =
      (-(c : ℂ)) * (y : ℂ) ^ 3 + (η4 : ℂ) * (y : ℂ) ^ 2 + (-(η3 : ℂ)) * (y : ℂ) + (η0 : ℂ) := by
    ring
  rw [e]
  ring

theorem airy_integral_reflect (c η4 η3 η0 : ℝ) (j : ℕ) (p q : ℝ) :
    (∫ y in p..q, airyPhaseTerm c η4 η3 η0 j y) =
      (-1 : ℂ) ^ j * ∫ y in (-q)..(-p), airyPhaseTerm (-c) η4 (-η3) η0 j y := by
  have h := intervalIntegral.integral_comp_neg (a := -q) (b := -p)
    (fun y : ℝ => airyPhaseTerm c η4 η3 η0 j y)
  simp only [neg_neg] at h
  rw [← h, ← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_congr (fun y _ => ?_)
  exact airyPhaseTerm_reflect c η4 η3 η0 j y

/-- The explicit evaluator on any `[p, q]`. -/
noncomputable def airyWinGen (c η4 η3 η0 εA : ℝ) (j : ℕ) (p q : ℝ) : ℂ :=
  if 0 ≤ p then airyWinV c η4 η3 η0 εA j p q
  else if q ≤ 0 then (-1 : ℂ) ^ j * airyWinV (-c) η4 (-η3) η0 εA j (-q) (-p)
  else (-1 : ℂ) ^ j * airyWinV (-c) η4 (-η3) η0 εA j 0 (-p) + airyWinV c η4 η3 η0 εA j 0 q

theorem airyWinGen_spec (c η4 η3 η0 εA : ℝ) (j : ℕ) (hεA : 0 < εA) (p q : ℝ) (hpq : p ≤ q) :
    ‖(∫ y in p..q, airyPhaseTerm c η4 η3 η0 j y) - airyWinGen c η4 η3 η0 εA j p q‖ ≤ 2 * εA := by
  unfold airyWinGen
  by_cases h1 : 0 ≤ p
  · rw [if_pos h1]
    exact (airyWinV_spec c η4 η3 η0 εA j hεA p q h1 hpq).trans (by linarith)
  · rw [if_neg h1]
    by_cases h2 : q ≤ 0
    · rw [if_pos h2, airy_integral_reflect, ← mul_sub, norm_mul, norm_pow, norm_neg, norm_one,
        one_pow, one_mul]
      exact (airyWinV_spec (-c) η4 (-η3) η0 εA j hεA (-q) (-p) (by linarith) (by linarith)).trans
        (by linarith)
    · rw [if_neg h2]
      push Not at h1 h2
      have hf : ∀ a b : ℝ, IntervalIntegrable (fun y : ℝ => airyPhaseTerm c η4 η3 η0 j y)
          MeasureTheory.volume a b := fun a b =>
        (airyPhaseTerm_continuous c η4 η3 η0 j).intervalIntegrable a b
      rw [← intervalIntegral.integral_add_adjacent_intervals (hf p 0) (hf 0 q),
        airy_integral_reflect c η4 η3 η0 j p 0, neg_zero]
      have e : (-1 : ℂ) ^ j * (∫ y in (0:ℝ)..(-p), airyPhaseTerm (-c) η4 (-η3) η0 j y) +
          (∫ y in (0:ℝ)..q, airyPhaseTerm c η4 η3 η0 j y) -
          ((-1 : ℂ) ^ j * airyWinV (-c) η4 (-η3) η0 εA j 0 (-p) +
            airyWinV c η4 η3 η0 εA j 0 q) =
          (-1 : ℂ) ^ j * ((∫ y in (0:ℝ)..(-p), airyPhaseTerm (-c) η4 (-η3) η0 j y) -
            airyWinV (-c) η4 (-η3) η0 εA j 0 (-p)) +
          ((∫ y in (0:ℝ)..q, airyPhaseTerm c η4 η3 η0 j y) - airyWinV c η4 η3 η0 εA j 0 q) := by
        ring
      rw [e]
      refine (norm_add_le _ _).trans ?_
      rw [norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
      have a1 := airyWinV_spec (-c) η4 (-η3) η0 εA j hεA 0 (-p) le_rfl (by linarith)
      have a2 := airyWinV_spec c η4 η3 η0 εA j hεA 0 q le_rfl h2.le
      linarith

/-- The explicit value of `quadI1ApproxC`: the shifted-window Airy integrals by `airyWinGen`. -/
noncomputable def quadI1ApproxCV (c η4 η3 η0 α1 θ β x0 t0 a b : ℝ) (j r m' : ℕ)
    (coef' : ℕ → ℂ) (εA : ℝ) : ℂ :=
  (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)) * ∑ u ∈ Finset.range m',
    coef' u * ∑ k ∈ Finset.range (j + 1),
      ((j.choose k : ℂ) * ((t0 : ℝ) : ℂ) ^ (j - k)) *
        airyWinGen (c) (3 * c * t0 + η4)
          (3 * c * t0 ^ 2 + 2 * η4 * t0 + (η3 + (-(θ * x0))))
          (c * t0 ^ 3 + η4 * t0 ^ 2 + (η3 + (-(θ * x0))) * t0 + (η0 + (α1 * x0 - β * x0 ^ 2)))
          εA (k + u) (a - t0) (b - t0)

/-- The ledger of the substitution: `2 εA` per Airy integral. -/
noncomputable def quadI1ApproxCVErr (β : ℝ) (t0 : ℝ) (j r m' : ℕ) (coef' : ℕ → ℂ) (εA : ℝ) : ℝ :=
  ‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ * ∑ u ∈ Finset.range m',
    ‖coef' u‖ * ∑ k ∈ Finset.range (j + 1), ‖((j.choose k : ℂ) * ((t0 : ℝ) : ℂ) ^ (j - k))‖ *
      (2 * εA)

theorem quadI1ApproxC_value_err (c η4 η3 η0 α1 θ β x0 t0 a b : ℝ) (j r m' : ℕ)
    (coef' : ℕ → ℂ) (εA : ℝ) (hεA : 0 < εA) (hab : a ≤ b) :
    ‖quadI1ApproxC c η4 η3 η0 α1 θ β x0 t0 a b j r m' coef' -
        quadI1ApproxCV c η4 η3 η0 α1 θ β x0 t0 a b j r m' coef' εA‖ ≤
      quadI1ApproxCVErr β t0 j r m' coef' εA := by
  unfold quadI1ApproxC quadI1ApproxCV quadI1ApproxCVErr
  rw [← mul_sub, norm_mul]
  refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun u _ => ?_))
  rw [← mul_sub, norm_mul]
  refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun k _ => ?_))
  rw [← mul_sub, norm_mul]
  exact mul_le_mul_of_nonneg_left
    (airyWinGen_spec _ _ _ _ εA (k + u) hεA (a - t0) (b - t0) (by linarith)) (norm_nonneg _)

end ThreeTen
end DirichletDivisor
