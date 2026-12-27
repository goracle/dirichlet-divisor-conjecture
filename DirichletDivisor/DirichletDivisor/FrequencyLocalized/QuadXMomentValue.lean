module

public import DirichletDivisor.FrequencyLocalized.QuadXMomentExplicit
public import DirichletDivisor.FrequencyLocalized.AiryWinGen
public import DirichletDivisor.FrequencyLocalized.QuadXMomentOuter
public import DirichletDivisor.FrequencyLocalized.AiryI2Value

@[expose] public section

set_option linter.style.whitespace false

/-!
# The outer x-moment integral with explicit value
Given an explicit band value for `quadOuterTermLin` (any regime), the x-moment integral
`∫ airyPhaseTerm · ∫ xʳ quadPhase` is `Σ aA_i BV_i + Σ aC_i Airy_i + Σ aD_i Airy_i`, the coefficients
being those of `momAP`, `momCP`, `momDP`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem poly_weight_value (g : ℕ → ℝ → ℂ) (hg : ∀ i, Continuous (g i)) (j n : ℕ) (a : ℕ → ℂ)
    (hmul : ∀ (i : ℕ) (y : ℝ), (y : ℂ) ^ i * g j y = g (j + i) y) (K : ℝ)
    (V : ℕ → ℂ) (e : ℕ → ℝ)
    (hV : ∀ i, i < n → ‖(∫ y in (0 : ℝ)..K, g (j + i) y) - V i‖ ≤ e i) :
    ‖(∫ y in (0 : ℝ)..K, (∑ i ∈ Finset.range n, a i * (y : ℂ) ^ i) * g j y) -
        ∑ i ∈ Finset.range n, a i * V i‖ ≤ ∑ i ∈ Finset.range n, ‖a i‖ * e i := by
  have heq : (fun y : ℝ => (∑ i ∈ Finset.range n, a i * (y : ℂ) ^ i) * g j y) =
      fun y => ∑ i ∈ Finset.range n, a i * g (j + i) y := by
    funext y
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [← hmul i y]; ring
  rw [heq, intervalIntegral.integral_finsetSum
    (fun i _ => (show Continuous (fun y : ℝ => a i * g (j + i) y) from
      continuous_const.mul (hg (j + i))).intervalIntegrable _ _)]
  simp only [intervalIntegral.integral_const_mul]
  exact wsum_err _ _ _ _ _ (fun i hi => hV i (Finset.mem_range.mp hi))

/-- The explicit x-moment value. -/
noncomputable def xmomentVal (η α β θ c K w εA : ℝ) (j r : ℕ) (BV : ℕ → ℂ) : ℂ :=
  let u : ℂ := (α : ℂ) / (2 * (β : ℂ))
  let v : ℂ := (-(θ : ℂ)) / (2 * (β : ℂ))
  let κ : ℂ := 1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))
  (∑ i ∈ Finset.range (r + 1), (momAP u v κ r).coeff i * BV i) +
  (∑ i ∈ Finset.range (r + 1), (momCP u v κ (w : ℂ) r).coeff i *
    airyWinV c 0 (η - θ * w) (α * w - β * w ^ 2) εA (j + i) 0 K) +
  (∑ i ∈ Finset.range (r + 1), (momDP u v κ r).coeff i * airyWinV c 0 η 0 εA (j + i) 0 K)

noncomputable def xmomentErr (η α β θ c K w εA : ℝ) (j r : ℕ) (E : ℕ → ℝ) : ℝ :=
  let u : ℂ := (α : ℂ) / (2 * (β : ℂ))
  let v : ℂ := (-(θ : ℂ)) / (2 * (β : ℂ))
  let κ : ℂ := 1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))
  (∑ i ∈ Finset.range (r + 1), ‖(momAP u v κ r).coeff i‖ * E i) +
  (∑ i ∈ Finset.range (r + 1), ‖(momCP u v κ (w : ℂ) r).coeff i‖ * εA) +
  (∑ i ∈ Finset.range (r + 1), ‖(momDP u v κ r).coeff i‖ * εA)

theorem xmoment_outer_value (η α β θ c K w εA : ℝ) (j r : ℕ)
    (hβ : 0 < β) (hK : 0 ≤ K) (hw : 0 ≤ w) (hεA : 0 < εA)
    (BV : ℕ → ℂ) (E : ℕ → ℝ)
    (hBV : ∀ i, i < r + 1 → ‖(∫ y in (0 : ℝ)..K, quadOuterTermLin η α β θ c w (j + i) y) - BV i‖ ≤ E i) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in (0 : ℝ)..w, (x : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) -
      xmomentVal η α β θ c K w εA j r BV‖ ≤ xmomentErr η α β θ c K w εA j r E := by
  have hβ0 : β ≠ 0 := hβ.ne'
  set u : ℂ := (α : ℂ) / (2 * (β : ℂ)) with hu
  set v : ℂ := (-(θ : ℂ)) / (2 * (β : ℂ)) with hv
  set κ : ℂ := 1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ)) with hκ
  have hp : ∀ y : ℝ, (((α - θ * y : ℝ) : ℂ)) / (2 * (β : ℂ)) = u + v * (y : ℂ) := by
    intro y
    have : (2 * (β : ℂ)) ≠ 0 := by exact_mod_cast (by positivity : (2 * β) ≠ 0)
    simp only [hu, hv]; push_cast; field_simp; ring
  set aA : ℕ → ℂ := fun i => (momAP u v κ r).coeff i with haA
  set aC : ℕ → ℂ := fun i => (momCP u v κ (w : ℂ) r).coeff i with haC
  set aD : ℕ → ℂ := fun i => (momDP u v κ r).coeff i with haD
  have hAa : ∀ y : ℝ, momA (u + v * (y : ℂ)) κ r = ∑ i ∈ Finset.range (r + 1), aA i * (y : ℂ) ^ i :=
    fun y => by rw [← momAP_eval]; exact poly_eval_sum_range _ r (momAP_degree u v κ r) _
  have hCa : ∀ y : ℝ, momC (u + v * (y : ℂ)) κ (w : ℂ) r =
      ∑ i ∈ Finset.range (r + 1), aC i * (y : ℂ) ^ i :=
    fun y => by rw [← momCP_eval]; exact poly_eval_sum_range _ r (momCP_degree u v κ _ r) _
  have hDa : ∀ y : ℝ, momD (u + v * (y : ℂ)) κ r = ∑ i ∈ Finset.range (r + 1), aD i * (y : ℂ) ^ i :=
    fun y => by rw [← momDP_eval]; exact poly_eval_sum_range _ r (momDP_degree u v κ r) _
  have hpt : ∀ y : ℝ, airyPhaseTerm c 0 η 0 j y *
        (∫ x in (0 : ℝ)..w, (x : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) =
      ((∑ i ∈ Finset.range (r + 1), aA i * (y : ℂ) ^ i) * quadOuterTermLin η α β θ c w j y +
        (∑ i ∈ Finset.range (r + 1), aC i * (y : ℂ) ^ i) *
          airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) j y) +
        (∑ i ∈ Finset.range (r + 1), aD i * (y : ℂ) ^ i) * airyPhaseTerm c 0 η 0 j y := by
    intro y
    rw [quadPhase_xmoment_closed (α - θ * y) β w hβ0 r, hp y, ← hAa y, ← hCa y, ← hDa y,
      ← airy_mul_quadPhase_edge c η α β θ w j y]
    have hq : quadOuterTermLin η α β θ c w j y =
        airyPhaseTerm c 0 η 0 j y * ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ) := by
      unfold quadOuterTermLin airyPhaseTerm
      simp
    rw [hq]
    ring
  have hfun : (fun y : ℝ => airyPhaseTerm c 0 η 0 j y *
        ∫ x in (0 : ℝ)..w, (x : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) =
      fun y : ℝ => ((∑ i ∈ Finset.range (r + 1), aA i * (y : ℂ) ^ i) * quadOuterTermLin η α β θ c w j y +
        (∑ i ∈ Finset.range (r + 1), aC i * (y : ℂ) ^ i) *
          airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) j y) +
        (∑ i ∈ Finset.range (r + 1), aD i * (y : ℂ) ^ i) * airyPhaseTerm c 0 η 0 j y :=
    funext hpt
  have hcont1 : Continuous fun y : ℝ => (∑ i ∈ Finset.range (r + 1), aA i * (y : ℂ) ^ i) *
      quadOuterTermLin η α β θ c w j y :=
    (continuous_finsetSum _ (fun i _ =>
      continuous_const.mul (Complex.continuous_ofReal.pow i))).mul
        (quadOuterTerm_continuousLin η α β θ c w j)
  have hcont2 := airyPhaseTerm_cont_mul_poly c 0 (η - θ * w) (α * w - β * w ^ 2) j
    (fun y : ℝ => ∑ i ∈ Finset.range (r + 1), aC i * (y : ℂ) ^ i) aC (r + 1) (fun y => rfl)
  have hcont3 := airyPhaseTerm_cont_mul_poly c 0 η 0 j
    (fun y : ℝ => ∑ i ∈ Finset.range (r + 1), aD i * (y : ℂ) ^ i) aD (r + 1) (fun y => rfl)
  have hc12 : Continuous fun y : ℝ =>
      (∑ i ∈ Finset.range (r + 1), aA i * (y : ℂ) ^ i) * quadOuterTermLin η α β θ c w j y +
        (∑ i ∈ Finset.range (r + 1), aC i * (y : ℂ) ^ i) *
          airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) j y := hcont1.add hcont2
  rw [hfun, intervalIntegral.integral_add (hc12.intervalIntegrable _ _)
    (hcont3.intervalIntegrable _ _),
    intervalIntegral.integral_add (hcont1.intervalIntegrable _ _) (hcont2.intervalIntegrable _ _)]
  have p1 := poly_weight_value (fun i y => quadOuterTermLin η α β θ c w i y)
    (fun i => quadOuterTerm_continuousLin η α β θ c w i) j (r + 1) aA
    (fun i y => by simp only [quadOuterTermLin]; ring) K BV E hBV
  have p2 := poly_weight_value (fun i y => airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) i y)
    (fun i => airyPhaseTerm_continuous _ _ _ _ i) j (r + 1) aC
    (fun i y => by simp only [airyPhaseTerm]; ring) K
    (fun i => airyWinV c 0 (η - θ * w) (α * w - β * w ^ 2) εA (j + i) 0 K) (fun _ => εA)
    (fun i _ => airyWinV_spec _ _ _ _ εA (j + i) hεA 0 K le_rfl hK)
  have p3 := poly_weight_value (fun i y => airyPhaseTerm c 0 η 0 i y)
    (fun i => airyPhaseTerm_continuous _ _ _ _ i) j (r + 1) aD
    (fun i y => by simp only [airyPhaseTerm]; ring) K
    (fun i => airyWinV c 0 η 0 εA (j + i) 0 K) (fun _ => εA)
    (fun i _ => airyWinV_spec _ _ _ _ εA (j + i) hεA 0 K le_rfl hK)
  have e : ∀ A B C A' B' C' : ℂ, (A + B + C) - (A' + B' + C') = (A - A') + (B - B') + (C - C') := by
    intros; ring
  unfold xmomentVal xmomentErr
  simp only
  rw [e]
  exact (norm_add_le _ _).trans (add_le_add ((norm_add_le _ _).trans (add_le_add p1 p2)) p3)

end ThreeTen
end DirichletDivisor
