module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1EMApprox
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Levels

@[expose] public section

set_option linter.style.whitespace false

/-!
# One Phase 1 piece: Euler–Maclaurin, endpoints and the leading integral combined

For a continuous quadratic factor `G` (level `i`: `G x = F(a, b; α_i x)`), a piece `[u, v] ⊆ [-3/4, 3/4]`,
and the cubic sum of `K + 1` terms: if a table `T` is `η`-accurate for the Lemma 5.3 integrals
`l53G G l y u v` at `y ∈ {0, K}`, and `Lead` is within `δ` of the leading integral
`∫_u^v G(x) ∫_0^K f(x, y) dy dx`, then
`K^{-j} · cubicS G (K+1) j c u v` is within `B ε |v-u| + η · weight + δ` of
`Lead + cubicEndpointsApprox K j M c T`.
-/

open intervalIntegral
open scoped Nat

namespace DirichletDivisor
namespace ThreeTen

theorem cubic_phase1_piece (G : ℝ → ℂ) (hG : Continuous G) (B : ℝ)
    (hB : ∀ x : ℝ, |x| ≤ 3 / 4 → ‖G x‖ ≤ B) (K j : ℕ) (hK : 4 ≤ K) (c : ℝ)
    (hc : |c| * (K : ℝ) ^ 2 ≤ 1 / 48) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    {M : ℕ} (hM1 : 1 ≤ M) (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ))
    (hΛ : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4) {u v : ℝ} (hu : |u| ≤ 3 / 4) (hv : |v| ≤ 3 / 4)
    (η δ : ℝ) (T : ℝ → ℕ → ℂ) (Lead : ℂ)
    (hT0 : ∀ l ≤ 2 * M, ‖T 0 l - l53G G l 0 u v‖ ≤ η)
    (hTK : ∀ l ≤ 2 * M, ‖T (K : ℝ) l - l53G G l (K : ℝ) u v‖ ≤ η)
    (hLead : ‖Lead - ∫ x in u..v, G x * (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y)‖ ≤ δ) :
    ‖((K : ℂ) ^ j)⁻¹ * cubicS G (K + 1) j c u v - (Lead + cubicEndpointsApprox K j M c T)‖ ≤
      B * ε * |v - u| + η * cubicEndpointsWeight K j M c + δ := by
  have h1 := cubicS_EM_split' G hG B hB K j hK c hc hε0 hε1 hM1 hM hΛ hu hv
  have h2 := cubicEndpointsApproxG_error G K j M c u v η T hT0 hTK
  have h3 := G_mul_cubicEMMain_integral_eq G hG K j M (by omega) c u v
  simp only [add_assoc] at h3 h2
  generalize hE : ((2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * l53G G 0 0 u v) +
        ((2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * l53G G 0 (K : ℝ) u v) +
        ∑ s ∈ Finset.Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
              (emEndpointG G K j (2 * s - 1) c (K : ℝ) u v
                - emEndpointG G K j (2 * s - 1) c 0 u v))) = E at h2 h3
  generalize hL : (∫ x in u..v, G x * (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y)) = Lt
    at h3 hLead
  generalize hS : ((K : ℂ) ^ j)⁻¹ * cubicS G (K + 1) j c u v = S at h1 ⊢
  generalize hA : cubicEndpointsApprox K j M c T = A at h2 ⊢
  rw [h3] at h1
  have e : S - (Lead + A) = (S - (Lt + E)) + (Lt - Lead) + (E - A) := by ring
  rw [e]
  have n1 : ‖Lt - Lead‖ ≤ δ := by rw [norm_sub_rev]; exact hLead
  have n2 : ‖E - A‖ ≤ η * cubicEndpointsWeight K j M c := by rw [norm_sub_rev]; exact h2
  calc _ ≤ ‖S - (Lt + E)‖ + ‖Lt - Lead‖ + ‖E - A‖ := (norm_add₃_le)
    _ ≤ _ := by linarith

end ThreeTen
end DirichletDivisor
