module

public import DirichletDivisor.FrequencyLocalized.QuadPhaseLeadHP
public import DirichletDivisor.FrequencyLocalized.QuadOuterTermValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 lead (route B) with an explicit value
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem weighted_sum_val {ι : Type*} (s : Finset ι) (X V w : ι → ℂ) (d : ι → ℝ)
    (h : ∀ i ∈ s, ‖X i - V i‖ ≤ d i) :
    ‖(∑ i ∈ s, w i * X i) - ∑ i ∈ s, w i * V i‖ ≤ ∑ i ∈ s, ‖w i‖ * d i := by
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun i hi => ?_))
  rw [← mul_sub, norm_mul]
  exact mul_le_mul_of_nonneg_left (h i hi) (norm_nonneg _)

/-- The explicit value of the route-B lead. -/
noncomputable def phase1LeadValHP (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ) (u v c : ℝ) (Kn j : ℕ)
    (δ : ℝ) : ℂ :=
  ∑ k ∈ Finset.range (schedLens (phase1State a0 αG b0 i) n0 L),
    (((Kn : ℂ) ^ j)⁻¹ *
      (schedD (phase1State a0 αG b0 i) L *
        unitPhase ((schedStates (phase1State a0 αG b0 i) L).1 * k +
          (schedStates (phase1State a0 αG b0 i) L).2.2 * (k : ℝ) ^ 2)) *
      unitPhase (((schedStates (phase1State a0 αG b0 i) L).2.1 * k -
        schedA1 (phase1State a0 αG b0 i) L) * u - schedB (phase1State a0 αG b0 i) L * u ^ 2)) *
    lb55Val c u j (((schedStates (phase1State a0 αG b0 i) L).2.1 * k -
        schedA1 (phase1State a0 αG b0 i) L) - 2 * schedB (phase1State a0 αG b0 i) L * u)
      (-(-1)) (schedB (phase1State a0 αG b0 i) L) (v - u) (Kn : ℝ) δ

theorem phase1_lead_value_hp (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ)
    (hτ : ∀ l < L, (schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l) ≠ 0)
    (u v c : ℝ) (Kn j : ℕ) (δ ε₀ : ℝ) (huv : u ≤ v)
    (hβ : 0 < schedB (phase1State a0 αG b0 i) L) (hK : 0 < (Kn : ℝ))
    (hδ : 0 < δ) (hε₀ : 0 < ε₀)
    (hL : 0 < schedLens (phase1State a0 αG b0 i) n0 L)
    (hx : ∀ x ∈ Set.Icc u v, ∀ l < L, |(schedStates (phase1State a0 αG b0 i) l).2.1 * x| ≤ 1 / 2)
    (hn : (n0 : ℝ) * (35 * (v - u) * Kn) ^ 2 ≤
      ε₀ ^ 2 * (schedLens (phase1State a0 αG b0 i) n0 L : ℝ)) :
    ‖(∫ x in u..v, phase1G (thetaG0 n0 a0 αG b0) i x *
          (∫ y in (0 : ℝ)..(Kn : ℝ), cubicIntegrand Kn j x c y)) -
        phase1LeadValHP n0 a0 αG b0 i L u v c Kn j δ‖ ≤
        ((Kn : ℝ) ^ j)⁻¹ *
            Real.sqrt ((n0 : ℝ) * (schedLens (phase1State a0 αG b0 i) n0 L : ℝ)) * δ + ε₀ := by
  set s0 := phase1State a0 αG b0 i with hs0
  have hcG : Continuous (phase1G (thetaG0 n0 a0 αG b0) i) := by
    have : phase1G (thetaG0 n0 a0 αG b0) i =
        fun x => thetaSum n0 (a0 + αG / 2 ^ i * x) b0 := by
      funext x; rw [phase1G_theta]; rfl
    rw [this]; exact thetaSum_affine_continuous _ _ _ _
  obtain ⟨hD1, hD2⟩ := schedKExact_diff s0 L hτ
  have hd := phase1_lead_outer_decomp n0 a0 αG b0 i L (schedKExact s0) hτ hD1 hD2 u v c Kn j
  simp only at hd
  rw [phase1_lead_swap _ hcG Kn j c u v huv hK.le, hd]
  set Ck : ℕ → ℂ := fun k => (((Kn : ℂ) ^ j)⁻¹ *
          (schedD s0 L * unitPhase ((schedStates s0 L).1 * k + (schedStates s0 L).2.2 * (k : ℝ) ^ 2)) *
          unitPhase (((schedStates s0 L).2.1 * k - schedA1 s0 L) * u - schedB s0 L * u ^ 2)) with hCk
  set Qk : ℕ → ℂ := fun k => ∫ y in (0 : ℝ)..(Kn : ℝ), quadOuterTermLin u
          (((schedStates s0 L).2.1 * k - schedA1 s0 L) - 2 * schedB s0 L * u) (schedB s0 L) (-1) c
          (v - u) j y with hQk
  have hE : ∀ k ∈ Finset.range (schedLens s0 n0 L), ‖Qk k - lb55Val c u j
      (((schedStates s0 L).2.1 * k - schedA1 s0 L) - 2 * schedB s0 L * u) (-(-1)) (schedB s0 L)
      (v - u) (Kn : ℝ) δ‖ ≤ δ := fun k _ =>
    lemma55_large_beta_neg_value u _ (schedB s0 L) (-1) c (Kn : ℝ) (v - u) δ j hβ hK.le
      (by linarith) (by norm_num) hδ
  have hw := weighted_sum_val (Finset.range (schedLens s0 n0 L)) Qk _ Ck _ hE
  have hLV : phase1LeadValHP n0 a0 αG b0 i L u v c Kn j δ = ∑ k ∈ Finset.range (schedLens s0 n0 L),
      Ck k * lb55Val c u j
      (((schedStates s0 L).2.1 * k - schedA1 s0 L) - 2 * schedB s0 L * u) (-(-1)) (schedB s0 L)
      (v - u) (Kn : ℝ) δ := rfl
  rw [hLV]
  generalize (∑ k ∈ Finset.range (schedLens s0 n0 L), Ck k * lb55Val c u j
      (((schedStates s0 L).2.1 * k - schedA1 s0 L) - 2 * schedB s0 L * u) (-(-1)) (schedB s0 L)
      (v - u) (Kn : ℝ) δ) = w at hw ⊢
  have hr := phase1_rem_integral_le_eps s0 n0 L u v c ε₀ Kn j huv hL hε₀ hx hn
  -- weights
  have hCn : ∀ k, ‖Ck k‖ = ((Kn : ℝ) ^ j)⁻¹ * ‖schedD s0 L‖ := by
    intro k
    rw [hCk]; dsimp only
    rw [norm_mul, norm_mul, norm_mul, unitPhase_norm, mul_one, unitPhase_norm, mul_one, norm_inv,
      norm_pow, Complex.norm_natCast]
  have hDn := sched_D_norm_sq_mul_len_le s0 n0 L
  have hLp : (0 : ℝ) < schedLens s0 n0 L := by exact_mod_cast hL
  have hDsum : ‖schedD s0 L‖ * (schedLens s0 n0 L : ℝ) ≤
      Real.sqrt ((n0 : ℝ) * (schedLens s0 n0 L : ℝ)) := by
    apply Real.le_sqrt_of_sq_le
    nlinarith [hDn, hLp, norm_nonneg (schedD s0 L)]
  have hsum : ∑ k ∈ Finset.range (schedLens s0 n0 L), ‖Ck k‖ *
      δ ≤
      ((Kn : ℝ) ^ j)⁻¹ * Real.sqrt ((n0 : ℝ) * (schedLens s0 n0 L : ℝ)) *
        δ := by
    simp only [hCn, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    have : (schedLens s0 n0 L : ℝ) * (((Kn : ℝ) ^ j)⁻¹ * ‖schedD s0 L‖ *
        δ) =
        ((Kn : ℝ) ^ j)⁻¹ * (‖schedD s0 L‖ * (schedLens s0 n0 L : ℝ)) *
          δ := by ring
    rw [this]
    gcongr
  generalize (∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
    ∫ x in u..v, schedRem s0 n0 (schedKExact s0) L x * unitPhase (x * y)) = R at hr ⊢
  have : (∑ k ∈ Finset.range (schedLens s0 n0 L), Ck k * ∫ y in (0 : ℝ)..(Kn : ℝ),
      quadOuterTermLin u (((schedStates s0 L).2.1 * k - schedA1 s0 L) - 2 * schedB s0 L * u)
        (schedB s0 L) (-1) c (v - u) j y) + R - w =
      ((∑ k ∈ Finset.range (schedLens s0 n0 L), Ck k * Qk k) - w) + R := by
    simp only [hQk]; ring
  rw [this]
  exact (norm_add_le _ _).trans (add_le_add (hw.trans hsum) hr)


end ThreeTen
end DirichletDivisor
