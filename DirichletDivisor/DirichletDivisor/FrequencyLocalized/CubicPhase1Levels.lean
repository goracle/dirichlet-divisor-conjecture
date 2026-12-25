module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1EM
public import DirichletDivisor.FrequencyLocalized.CubicEMMainContinuous

@[expose] public section

set_option linter.style.whitespace false

/-!
# Hiary §4.1: the Euler–Maclaurin hypotheses hold at every level `i < m` of Phase 1

Before the stopping index `m`, minimality gives `Λ ≤ N_i` and `c_i N_i² ≤ 1/Λ`.  If `Λ ≥ 48` and the
sum at level `i` has `K + 1 = N_i` terms, then `4 ≤ K` and `|c_i| K² ≤ 1/48`, which are exactly the
hypotheses of `cubicS_EM_split`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_level_EM_hyp (Λ Kreal c₀ : ℝ) (hΛ : 48 ≤ Λ) (hc : 0 ≤ c₀) (m : ℕ)
    (hmin : ∀ i < m, ¬(phase1N Kreal i < Λ ∨ 1 / Λ < phase1c c₀ i * phase1N Kreal i ^ 2))
    (i : ℕ) (hi : i < m) (K : ℕ) (hKN : (K : ℝ) + 1 = phase1N Kreal i) :
    4 ≤ K ∧ |phase1c c₀ i| * (K : ℝ) ^ 2 ≤ 1 / 48 := by
  have h := hmin i hi
  simp only [not_or, not_lt] at h
  obtain ⟨hN, hcN⟩ := h
  have hΛ0 : 0 < Λ := by linarith
  have hc' : 0 ≤ phase1c c₀ i := by
    unfold phase1c; positivity
  refine ⟨?_, ?_⟩
  · have : (4 : ℝ) ≤ K := by linarith
    exact_mod_cast this
  · have hK0 : (0 : ℝ) ≤ K := Nat.cast_nonneg K
    have hKle : (K : ℝ) ≤ phase1N Kreal i := by linarith
    have h1 : (K : ℝ) ^ 2 ≤ phase1N Kreal i ^ 2 := by gcongr
    rw [abs_of_nonneg hc']
    calc phase1c c₀ i * (K : ℝ) ^ 2 ≤ phase1c c₀ i * phase1N Kreal i ^ 2 := by gcongr
      _ ≤ 1 / Λ := hcN
      _ ≤ 1 / 48 := by gcongr

/-- `cubicS_EM_split` with the integrability hypothesis discharged by `cubicEMMain_continuous`. -/
theorem cubicS_EM_split' (G : ℝ → ℂ) (hG : Continuous G) (B : ℝ)
    (hB : ∀ x : ℝ, |x| ≤ 3 / 4 → ‖G x‖ ≤ B) (K j : ℕ) (hK : 4 ≤ K) (c : ℝ)
    (hc : |c| * (K : ℝ) ^ 2 ≤ 1 / 48) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    {M : ℕ} (hM1 : 1 ≤ M) (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ))
    (hΛ : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4) {u v : ℝ} (hu : |u| ≤ 3 / 4) (hv : |v| ≤ 3 / 4) :
    ‖((K : ℂ) ^ j)⁻¹ * cubicS G (K + 1) j c u v -
        ∫ x in u..v, G x * cubicEMMain K j M x c‖ ≤ B * ε * |v - u| :=
  cubicS_EM_split G hG B hB K j hK c hc hε0 hε1 hM1 hM hΛ hu hv
    ((hG.mul (cubicEMMain_continuous K j M (by omega) c)).intervalIntegrable _ _)

end ThreeTen
end DirichletDivisor
