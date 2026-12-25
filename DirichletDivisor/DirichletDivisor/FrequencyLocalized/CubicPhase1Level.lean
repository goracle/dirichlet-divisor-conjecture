module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Piece
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Iterate

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 at level `i`: the edge pieces `S₁ + S₃` and the piece `S₄`

`phase1Edge i` is the sum of the integrals over `I₁ = [-1/2,-1/4]` and `I₃ = [1/4,1/2]`;
`phase1Four i` is the integral over `I₄ = [1/4,3/4]` of the shifted factor.  Each is a
`cubicS` of a continuous factor on a piece inside `[-3/4,3/4]`, with a sum of `2^(R-i)·s = K+1`
terms, so `cubic_phase1_piece` bounds each against `Lead + cubicEndpointsApprox`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Sum of two piece estimates: the edge piece `S₁ + S₃` at one level. -/
theorem phase1_edge_error (G : ℝ → ℂ) (hG : Continuous G) (B : ℝ)
    (hB : ∀ x : ℝ, |x| ≤ 3 / 4 → ‖G x‖ ≤ B) (K j : ℕ) (hK : 4 ≤ K) (c : ℝ)
    (hc : |c| * (K : ℝ) ^ 2 ≤ 1 / 48) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    {M : ℕ} (hM1 : 1 ≤ M) (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ))
    (hΛ : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4) (η δ : ℝ)
    (T₁ T₃ : ℝ → ℕ → ℂ) (L₁ L₃ : ℂ)
    (hT10 : ∀ l ≤ 2 * M, ‖T₁ 0 l - l53G G l 0 (-1 / 2) (-1 / 4)‖ ≤ η)
    (hT1K : ∀ l ≤ 2 * M, ‖T₁ (K : ℝ) l - l53G G l (K : ℝ) (-1 / 2) (-1 / 4)‖ ≤ η)
    (hL1 : ‖L₁ - ∫ x in (-1 / 2 : ℝ)..(-1 / 4), G x * (∫ y in (0 : ℝ)..(K : ℝ),
      cubicIntegrand K j x c y)‖ ≤ δ)
    (hT30 : ∀ l ≤ 2 * M, ‖T₃ 0 l - l53G G l 0 (1 / 4) (1 / 2)‖ ≤ η)
    (hT3K : ∀ l ≤ 2 * M, ‖T₃ (K : ℝ) l - l53G G l (K : ℝ) (1 / 4) (1 / 2)‖ ≤ η)
    (hL3 : ‖L₃ - ∫ x in (1 / 4 : ℝ)..(1 / 2), G x * (∫ y in (0 : ℝ)..(K : ℝ),
      cubicIntegrand K j x c y)‖ ≤ δ) :
    ‖((K : ℂ) ^ j)⁻¹ * (cubicS G (K + 1) j c (-1 / 2) (-1 / 4) + cubicS G (K + 1) j c (1 / 4) (1 / 2)) -
        ((L₁ + cubicEndpointsApprox K j M c T₁) + (L₃ + cubicEndpointsApprox K j M c T₃))‖ ≤
      2 * (B * ε * (1 / 4) + η * cubicEndpointsWeight K j M c + δ) := by
  have h1 := cubic_phase1_piece G hG B hB K j hK c hc hε0 hε1 hM1 hM hΛ
    (u := -1 / 2) (v := -1 / 4) (by norm_num [abs_of_neg]) (by norm_num [abs_of_neg])
    η δ T₁ L₁ hT10 hT1K hL1
  have h3 := cubic_phase1_piece G hG B hB K j hK c hc hε0 hε1 hM1 hM hΛ
    (u := 1 / 4) (v := 1 / 2) (by norm_num [abs_of_pos]) (by norm_num [abs_of_pos])
    η δ T₃ L₃ hT30 hT3K hL3
  have e1 : |(-1 / 4 : ℝ) - (-1 / 2)| = 1 / 4 := by norm_num [abs_of_pos]
  have e3 : |(1 / 2 : ℝ) - 1 / 4| = 1 / 4 := by norm_num [abs_of_pos]
  rw [e1] at h1
  rw [e3] at h3
  have e : ((K : ℂ) ^ j)⁻¹ * (cubicS G (K + 1) j c (-1 / 2) (-1 / 4) + cubicS G (K + 1) j c (1 / 4) (1 / 2)) -
        ((L₁ + cubicEndpointsApprox K j M c T₁) + (L₃ + cubicEndpointsApprox K j M c T₃)) =
      (((K : ℂ) ^ j)⁻¹ * cubicS G (K + 1) j c (-1 / 2) (-1 / 4) - (L₁ + cubicEndpointsApprox K j M c T₁)) +
      (((K : ℂ) ^ j)⁻¹ * cubicS G (K + 1) j c (1 / 4) (1 / 2) - (L₃ + cubicEndpointsApprox K j M c T₃)) := by
    ring
  rw [e]
  calc _ ≤ _ := norm_add_le _ _
    _ ≤ _ := by linarith

/-- The piece `S₄` over `I₄ = [1/4, 3/4]` (the factor is the shifted `G' y = G (y - 1/2)`, bounded
by `B'` on `[-3/4, 3/4]`). -/
theorem phase1_four_error (G' : ℝ → ℂ) (hG : Continuous G') (B : ℝ)
    (hB : ∀ x : ℝ, |x| ≤ 3 / 4 → ‖G' x‖ ≤ B) (K j : ℕ) (hK : 4 ≤ K) (c : ℝ)
    (hc : |c| * (K : ℝ) ^ 2 ≤ 1 / 48) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    {M : ℕ} (hM1 : 1 ≤ M) (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ))
    (hΛ : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4) (η δ : ℝ) (T : ℝ → ℕ → ℂ) (L : ℂ)
    (hT0 : ∀ l ≤ 2 * M, ‖T 0 l - l53G G' l 0 (1 / 4) (3 / 4)‖ ≤ η)
    (hTK : ∀ l ≤ 2 * M, ‖T (K : ℝ) l - l53G G' l (K : ℝ) (1 / 4) (3 / 4)‖ ≤ η)
    (hL : ‖L - ∫ x in (1 / 4 : ℝ)..(3 / 4), G' x * (∫ y in (0 : ℝ)..(K : ℝ),
      cubicIntegrand K j x c y)‖ ≤ δ) :
    ‖((K : ℂ) ^ j)⁻¹ * cubicS G' (K + 1) j c (1 / 4) (3 / 4) -
        (L + cubicEndpointsApprox K j M c T)‖ ≤
      B * ε * (1 / 2) + η * cubicEndpointsWeight K j M c + δ := by
  have h := cubic_phase1_piece G' hG B hB K j hK c hc hε0 hε1 hM1 hM hΛ
    (u := 1 / 4) (v := 3 / 4) (by norm_num [abs_of_pos]) (by norm_num [abs_of_pos])
    η δ T L hT0 hTK hL
  have e : |(3 / 4 : ℝ) - 1 / 4| = 1 / 2 := by norm_num [abs_of_pos]
  rwa [e] at h

/-- **Phase 1 error budget over `r` levels.**  From the exact unrolling `phase1_unroll`, if at each
level the edge term and the `S₄` term are approximated by `Ê i`, `F̂ i` within `e i`, `f i`, then
`main 0 - 2^(rj) main r` is approximated by `∑ 2^(ij) (Ê i - F̂ i)` within `∑ 2^(ij) (e i + f i)`. -/
theorem phase1_total_error (G₀ : ℝ → ℂ) (R s j : ℕ) (c : ℝ) (hG : Continuous G₀) (r : ℕ)
    (hr : r ≤ R) (Eh Fh : ℕ → ℂ) (e f : ℕ → ℝ)
    (hE : ∀ i < r, ‖2 ^ j * phase1Edge G₀ R s j c (i + 1) - Eh i‖ ≤ e i)
    (hF : ∀ i < r, ‖phase1Four G₀ R s j c i - Fh i‖ ≤ f i) :
    ‖phase1Main G₀ R s j c 0 - 2 ^ (r * j) * phase1Main G₀ R s j c r -
        ∑ i ∈ Finset.range r, 2 ^ (i * j) * (Eh i - Fh i)‖ ≤
      ∑ i ∈ Finset.range r, 2 ^ (i * j) * (e i + f i) := by
  rw [phase1_unroll G₀ R s j c hG r hr, add_sub_cancel_left, ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i hi => ?_)
  have hi' := Finset.mem_range.mp hi
  rw [← mul_sub, norm_mul]
  have h2 : ‖(2 : ℂ) ^ (i * j)‖ = 2 ^ (i * j) := by simp
  rw [h2]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  have e1 := hE i hi'
  have f1 := hF i hi'
  calc ‖(2 ^ j * phase1Edge G₀ R s j c (i + 1) - phase1Four G₀ R s j c i) - (Eh i - Fh i)‖
      = ‖(2 ^ j * phase1Edge G₀ R s j c (i + 1) - Eh i) - (phase1Four G₀ R s j c i - Fh i)‖ := by
        congr 1; ring
    _ ≤ _ := (norm_sub_le _ _).trans (by linarith)

end ThreeTen
end DirichletDivisor
