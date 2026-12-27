module

public import DirichletDivisor.FrequencyLocalized.QuadWindowPolyApprox

@[expose] public section

set_option linter.style.whitespace false

/-!
# The outer integral of an `x`-moment window, at any accuracy (WP2 assembly)

`∫₀^K y^j e(cy³+ηy) · ∫₀^w x^r e((α−θy)x − βx²) dx dy` is within any `δ > 0` of an evaluator value
(`β > 0`, `w ≥ 0`, `θ < 0`), by `quadPhase_xmoment_closed` (`M_r = A_r M_0 + C_r E_w + D_r`),
`window_poly_weight_approx` and `airy_monomial_family_approx`.
-/

open Complex MeasureTheory intervalIntegral Polynomial

namespace DirichletDivisor
namespace ThreeTen

theorem PolyLe.coeffs {d : ℕ} {f : ℝ → ℂ} (h : PolyLe d f) :
    ∃ a : ℕ → ℂ, ∀ y : ℝ, f y = ∑ i ∈ Finset.range (d + 1), a i * (y : ℂ) ^ i := by
  obtain ⟨P, hP, hf⟩ := h
  refine ⟨fun i => P.coeff i, fun y => ?_⟩
  rw [hf y, Polynomial.eval_eq_sum_range' (Nat.lt_succ_of_le hP)]

theorem airyPhaseTerm_cont_mul_poly (c η4 η3 η0 : ℝ) (j : ℕ) (f : ℝ → ℂ) (a : ℕ → ℂ) (n : ℕ)
    (hf : ∀ y : ℝ, f y = ∑ i ∈ Finset.range n, a i * (y : ℂ) ^ i) :
    Continuous fun y : ℝ => f y * airyPhaseTerm c η4 η3 η0 j y := by
  have : (fun y : ℝ => f y * airyPhaseTerm c η4 η3 η0 j y) =
      fun y : ℝ => (∑ i ∈ Finset.range n, a i * (y : ℂ) ^ i) * airyPhaseTerm c η4 η3 η0 j y := by
    funext y; rw [hf y]
  rw [this]
  exact (continuous_finsetSum _ (fun i _ =>
    continuous_const.mul (Complex.continuous_ofReal.pow i))).mul
      (airyPhaseTerm_continuous c η4 η3 η0 j)

theorem airy_mul_quadPhase_edge (c η α β θ w : ℝ) (j : ℕ) (y : ℝ) :
    airyPhaseTerm c 0 η 0 j y * quadPhase (α - θ * y) β (w : ℂ) =
      airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) j y := by
  unfold airyPhaseTerm quadPhase
  rw [mul_assoc, ← Complex.exp_add]
  congr 2
  push_cast
  ring

theorem xmoment_outer_approx (η α β θ c K w δ : ℝ) (j r : ℕ)
    (hβ : 0 < β) (hK : 0 ≤ K) (hw : 0 ≤ w) (hθ : θ < 0) (hδ : 0 < δ) :
    ∃ v : ℂ, ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in (0 : ℝ)..w, (x : ℂ) ^ r * quadPhase (α - θ * y) β (x : ℂ)) - v‖ ≤ δ := by
  have hβ0 : β ≠ 0 := hβ.ne'
  set u : ℂ := (α : ℂ) / (2 * (β : ℂ)) with hu
  set v : ℂ := (-(θ : ℂ)) / (2 * (β : ℂ)) with hv
  set κ : ℂ := 1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ)) with hκ
  have hp : ∀ y : ℝ, (((α - θ * y : ℝ) : ℂ)) / (2 * (β : ℂ)) = u + v * (y : ℂ) := by
    intro y
    have : (2 * (β : ℂ)) ≠ 0 := by exact_mod_cast (by positivity : (2 * β) ≠ 0)
    simp only [hu, hv]; push_cast; field_simp; ring
  obtain ⟨⟨hA, -⟩⟩ : (∃ _ : PolyLe r (fun y : ℝ => momA (u + v * (y : ℂ)) κ r) ∧
      PolyLe (r + 1) (fun y : ℝ => momA (u + v * (y : ℂ)) κ (r + 1)), True) :=
    ⟨momA_poly u v κ r, trivial⟩
  obtain ⟨⟨hC, -⟩⟩ : (∃ _ : PolyLe r (fun y : ℝ => momC (u + v * (y : ℂ)) κ (w : ℂ) r) ∧
      PolyLe (r + 1) (fun y : ℝ => momC (u + v * (y : ℂ)) κ (w : ℂ) (r + 1)), True) :=
    ⟨momC_poly u v κ (w : ℂ) r, trivial⟩
  obtain ⟨⟨hD, -⟩⟩ : (∃ _ : PolyLe r (fun y : ℝ => momD (u + v * (y : ℂ)) κ r) ∧
      PolyLe (r + 1) (fun y : ℝ => momD (u + v * (y : ℂ)) κ (r + 1)), True) :=
    ⟨momD_poly u v κ r, trivial⟩
  obtain ⟨aA, hAa⟩ := hA.coeffs
  obtain ⟨aC, hCa⟩ := hC.coeffs
  obtain ⟨aD, hDa⟩ := hD.coeffs
  have hcont1 : Continuous fun y : ℝ => (∑ i ∈ Finset.range (r + 1), aA i * (y : ℂ) ^ i) *
      quadOuterTermLin η α β θ c w j y :=
    (continuous_finsetSum _ (fun i _ =>
      continuous_const.mul (Complex.continuous_ofReal.pow i))).mul
        (quadOuterTerm_continuousLin η α β θ c w j)
  have hcont2 := airyPhaseTerm_cont_mul_poly c 0 (η - θ * w) (α * w - β * w ^ 2) j (fun y : ℝ => ∑ i ∈ Finset.range (r + 1), aC i * (y : ℂ) ^ i) aC (r + 1) (fun _ => rfl)
  have hcont3 := airyPhaseTerm_cont_mul_poly c 0 η 0 j (fun y : ℝ => ∑ i ∈ Finset.range (r + 1), aD i * (y : ℂ) ^ i) aD (r + 1) (fun _ => rfl)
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
  have hc12 : Continuous fun y : ℝ =>
      (∑ i ∈ Finset.range (r + 1), aA i * (y : ℂ) ^ i) * quadOuterTermLin η α β θ c w j y +
        (∑ i ∈ Finset.range (r + 1), aC i * (y : ℂ) ^ i) *
          airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) j y := hcont1.add hcont2
  rw [hfun, intervalIntegral.integral_add (hc12.intervalIntegrable _ _)
    (hcont3.intervalIntegrable _ _),
    intervalIntegral.integral_add (hcont1.intervalIntegrable _ _) (hcont2.intervalIntegrable _ _)]
  have hd3 : 0 < δ / 3 := by positivity
  obtain ⟨v1, h1⟩ := window_poly_weight_approx η α β θ c K w (δ / 3) j (r + 1) aA hβ hK hw hθ hd3
  obtain ⟨v2, h2⟩ := airy_monomial_family_approx c 0 (η - θ * w) (α * w - β * w ^ 2) j (r + 1) aC K
    (δ / 3) hK hd3
  obtain ⟨v3, h3⟩ := airy_monomial_family_approx c 0 η 0 j (r + 1) aD K (δ / 3) hK hd3
  refine ⟨v1 + v2 + v3, ?_⟩
  calc _ = ‖((∫ y in (0 : ℝ)..K, (∑ i ∈ Finset.range (r + 1), aA i * (y : ℂ) ^ i) *
            quadOuterTermLin η α β θ c w j y) - v1) +
          ((∫ y in (0 : ℝ)..K, (∑ i ∈ Finset.range (r + 1), aC i * (y : ℂ) ^ i) *
            airyPhaseTerm c 0 (η - θ * w) (α * w - β * w ^ 2) j y) - v2) +
          ((∫ y in (0 : ℝ)..K, (∑ i ∈ Finset.range (r + 1), aD i * (y : ℂ) ^ i) *
            airyPhaseTerm c 0 η 0 j y) - v3)‖ := by congr 1; ring
    _ ≤ δ / 3 + δ / 3 + δ / 3 :=
        (norm_add_le _ _).trans (add_le_add ((norm_add_le _ _).trans (add_le_add h1 h2)) h3)
    _ = δ := by ring

end ThreeTen
end DirichletDivisor
