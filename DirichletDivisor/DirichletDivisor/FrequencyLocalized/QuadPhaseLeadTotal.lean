module

public import DirichletDivisor.FrequencyLocalized.QuadPhaseLeadHPValue
public import DirichletDivisor.FrequencyLocalized.Phase1LeadExplicit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 lead with explicit rem and explicit route-B lead values
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_lead_total_value (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ)
    (hτ : ∀ l < L, (schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l) ≠ 0)
    (u v c : ℝ) (Kn j : ℕ) (δ ε2 εA2 δ2 η2 : ℝ) (R m : ℕ) (huv : u ≤ v)
    (hβ : 0 < schedB (phase1State a0 αG b0 i) L) (hK : 0 < (Kn : ℝ))
    (hδ : 0 < δ) (hε2 : 0 < ε2) (hεA2 : 0 < εA2) (hδ2 : 0 < δ2) (hη2 : 0 < η2)
    (hL : 0 < schedLens (phase1State a0 αG b0 i) n0 L) :
    ‖(∫ x in u..v, phase1G (thetaG0 n0 a0 αG b0) i x *
          (∫ y in (0 : ℝ)..(Kn : ℝ), cubicIntegrand Kn j x c y)) -
        ((((1 / (Kn : ℝ) : ℝ) : ℂ) ^ j) *
          schedRemVal (phase1State a0 αG b0 i) n0 L 0 0 0 c (Kn : ℝ) u v ε2 εA2 δ2 η2 j R m +
          phase1LeadValHP n0 a0 αG b0 i L u v c Kn j δ)‖ ≤
        ((Kn : ℝ) ^ j)⁻¹ *
            Real.sqrt ((n0 : ℝ) * (schedLens (phase1State a0 αG b0 i) n0 L : ℝ)) * δ +
        (1 / (Kn : ℝ)) ^ j * schedRemErr (phase1State a0 αG b0 i) n0 L 0 0 0 c (Kn : ℝ) u v ε2 εA2 δ2 η2 j R m := by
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
  have hrem := schedRem_value s0 n0 L 0 0 0 c (Kn : ℝ) u v ε2 εA2 δ2 η2 j R m
    (fun l hl => abs_pos.2 (hτ l hl)) hK (by linarith) hε2 hεA2 hδ2 hη2
  have hb := rem_double_eq_remI c Kn j u v hK (schedRem s0 n0 (schedKExact s0) L)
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
  rw [hb]
  set Rm := remI c (Kn : ℝ) j u v 0 0 0 (schedRem s0 n0 (schedKExact s0) L)
  set Vl := schedRemVal s0 n0 L 0 0 0 c (Kn : ℝ) u v ε2 εA2 δ2 η2 j R m
  set cc : ℂ := (((1 / (Kn : ℝ) : ℝ) : ℂ) ^ j)
  have hcn : ‖cc‖ = (1 / (Kn : ℝ)) ^ j := by
    simp only [cc, norm_pow, Complex.norm_real, Real.norm_eq_abs]
    rw [abs_of_nonneg (by positivity)]
  have : (∑ k ∈ Finset.range (schedLens s0 n0 L), Ck k * ∫ y in (0 : ℝ)..(Kn : ℝ),
      quadOuterTermLin u (((schedStates s0 L).2.1 * k - schedA1 s0 L) - 2 * schedB s0 L * u)
        (schedB s0 L) (-1) c (v - u) j y) + cc * Rm - (cc * Vl + w) =
      ((∑ k ∈ Finset.range (schedLens s0 n0 L), Ck k * Qk k) - w) + cc * (Rm - Vl) := by
    simp only [hQk]; ring
  rw [this]
  refine (norm_add_le _ _).trans (add_le_add (hw.trans hsum) ?_)
  rw [norm_mul, hcn]
  exact mul_le_mul_of_nonneg_left hrem (by positivity)

end ThreeTen
end DirichletDivisor
