module

public import DirichletDivisor.FrequencyLocalized.QuadPhaseLeadExact
public import DirichletDivisor.FrequencyLocalized.QuadPhaseRecentre

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Phase 1 lead and rem together, for every sign of the final quadratic coefficient

Un-recentred decomposition: `∫_y w(y) ∫_u^v G_i e(xy) = Σ_k C_k J_k + R` with `J_k` the outer integral of
`airyPhaseTerm · ∫_u^v e(A_k x - β x² + x y)`; each `J_k` is `RemEv` (constant weight, *any* `β`, including
`β ≤ 0`), so no sign hypothesis on `schedB` remains.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_lead_outer_decomp_any (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ) (K : ℕ → ℝ → ℂ)
    (hτ : ∀ l < L, (schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l) ≠ 0)
    (hD1 : ∀ l < L, MordellDiff1 (K l) |(schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l)|)
    (hD2 : ∀ l < L, MordellDiff2 (K l) |(schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l)|) (u v c : ℝ) (Kn j : ℕ) :
    let s0 := phase1State a0 αG b0 i
    ∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
        l53G (phase1G (thetaG0 n0 a0 αG b0) i) 0 y u v =
      (∑ k ∈ range (schedLens s0 n0 L),
        (((Kn : ℂ) ^ j)⁻¹ *
          (schedD s0 L * unitPhase ((schedStates s0 L).1 * k + (schedStates s0 L).2.2 * (k : ℝ) ^ 2))) *
        ∫ y in (0 : ℝ)..(Kn : ℝ), airyPhaseTerm c 0 0 0 j y *
          ∫ x in u..v, unitPhase (0 + ((schedStates s0 L).2.1 * k - schedA1 s0 L) * x +
            (-schedB s0 L) * x ^ 2 + x * y) * (fun _ => (1 : ℂ)) x) +
      ∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
        ∫ x in u..v, schedRem s0 n0 K L x * unitPhase (x * y) := by
  intro s0
  have hcG : Continuous (phase1G (thetaG0 n0 a0 αG b0) i) := by
    have : phase1G (thetaG0 n0 a0 αG b0) i =
        fun x => thetaSum n0 (a0 + αG / 2 ^ i * x) b0 := by
      funext x; rw [phase1G_theta]; rfl
    rw [this]; exact thetaSum_affine_continuous _ _ _ _
  set A : ℕ → ℝ := fun k => ((schedStates s0 L).2.1 * k - schedA1 s0 L) with hA
  set β : ℝ := schedB s0 L with hβ
  set Ck : ℕ → ℂ := fun k => ((Kn : ℂ) ^ j)⁻¹ *
          (schedD s0 L * unitPhase ((schedStates s0 L).1 * k + (schedStates s0 L).2.2 * (k : ℝ) ^ 2))
    with hCk
  set J : ℕ → ℝ → ℂ := fun k y => airyPhaseTerm c 0 0 0 j y *
      ∫ x in u..v, unitPhase (0 + A k * x + (-β) * x ^ 2 + x * y) * (fun _ => (1 : ℂ)) x with hJ
  set F : ℝ → ℂ := fun y => (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
        l53G (phase1G (thetaG0 n0 a0 αG b0) i) 0 y u v with hF
  set R : ℝ → ℂ := fun y => (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
        ∫ x in u..v, schedRem s0 n0 K L x * unitPhase (x * y) with hR
  have hpt : ∀ y : ℝ, F y = (∑ k ∈ range (schedLens s0 n0 L), Ck k * J k y) + R y := by
    intro y
    have hP := phase1_piece_integral n0 a0 αG b0 i L K hτ hD1 hD2 u v y
    have hl : l53G (phase1G (thetaG0 n0 a0 αG b0) i) 0 y u v =
        ∫ x in u..v, phase1G (thetaG0 n0 a0 αG b0) i x * unitPhase (x * y) := by
      unfold l53G
      refine intervalIntegral.integral_congr fun x _ => ?_
      simp only [pow_zero, one_mul]
      rw [mul_comm y x]
    have hy : (((y / (Kn : ℝ) : ℝ) : ℂ)) ^ j = ((Kn : ℂ) ^ j)⁻¹ * (y : ℂ) ^ j := by
      push_cast; rw [div_pow, div_eq_inv_mul]
    simp only [hF, hR, hl]
    rw [hP, mul_add, mul_sum]
    congr 1
    refine sum_congr rfl fun k _ => ?_
    have hin : ∫ x in u..v, quadPhase (A k - (-1) * y) β (x : ℂ) =
        ∫ x in u..v, unitPhase (0 + A k * x + (-β) * x ^ 2 + x * y) * (fun _ => (1 : ℂ)) x := by
      refine intervalIntegral.integral_congr (fun x _ => ?_)
      show _ = _
      rw [unitPhase_eq_quadPhase 0 (A k) (-β) (-1) x y rfl]
      simp [unitPhase]
    rw [hin]
    simp only [hCk, hJ]
    rw [hy, airyPhaseTerm_zero_eq]
    ring
  have hFc : Continuous F := by
    refine Continuous.mul ?_ (l53G_zero_continuous_in_y _ hcG u v)
    have : Continuous fun y : ℝ => (((y / (Kn : ℝ) : ℝ) : ℂ)) ^ j := by fun_prop
    exact this.mul (unitPhase_continuous.comp (by fun_prop))
  have hJc : ∀ k, Continuous (J k) := fun k =>
    (airyPhaseTerm_continuous c 0 0 0 j).mul
      (continuous_phase_window 0 (A k) (-β) u v (fun _ => (1 : ℂ)) continuous_const)
  have hSc : Continuous fun y => ∑ k ∈ range (schedLens s0 n0 L), Ck k * J k y :=
    continuous_finsetSum _ fun k _ => continuous_const.mul (hJc k)
  have hRc : Continuous R := by
    have : R = fun y => F y - ∑ k ∈ range (schedLens s0 n0 L), Ck k * J k y := by
      funext y; rw [hpt y]; ring
    rw [this]; exact hFc.sub hSc
  have h1 : ∫ y in (0 : ℝ)..(Kn : ℝ), F y =
      (∫ y in (0 : ℝ)..(Kn : ℝ), ∑ k ∈ range (schedLens s0 n0 L), Ck k * J k y) +
        ∫ y in (0 : ℝ)..(Kn : ℝ), R y := by
    simp_rw [hpt]
    exact intervalIntegral.integral_add (hSc.intervalIntegrable _ _) (hRc.intervalIntegrable _ _)
  have h2 : ∫ y in (0 : ℝ)..(Kn : ℝ), ∑ k ∈ range (schedLens s0 n0 L), Ck k * J k y =
      ∑ k ∈ range (schedLens s0 n0 L), Ck k * ∫ y in (0 : ℝ)..(Kn : ℝ), J k y := by
    have hint : ∀ k ∈ range (schedLens s0 n0 L),
        IntervalIntegrable (fun y => Ck k * J k y) MeasureTheory.volume 0 (Kn : ℝ) :=
      fun k _ => (continuous_const.mul (hJc k)).intervalIntegrable _ _
    refine (intervalIntegral.integral_finsetSum hint).trans ?_
    refine Finset.sum_congr rfl fun k _ => ?_
    exact intervalIntegral.integral_const_mul _ _
  rw [h2] at h1
  exact h1

theorem phase1_lead_eval_any (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ)
    (hτ : ∀ l < L, (schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l) ≠ 0)
    (u v c : ℝ) (Kn j : ℕ) (δ δ' : ℝ) (huv : u ≤ v)
    (hK : 0 < (Kn : ℝ))
    (hδ : 0 < δ) (hδ' : 0 < δ')
    (hL : 0 < schedLens (phase1State a0 αG b0 i) n0 L)
    :
    ∃ w : ℂ,
      ‖(∫ x in u..v, phase1G (thetaG0 n0 a0 αG b0) i x *
          (∫ y in (0 : ℝ)..(Kn : ℝ), cubicIntegrand Kn j x c y)) - w‖ ≤
        ((Kn : ℝ) ^ j)⁻¹ *
            Real.sqrt ((n0 : ℝ) * (schedLens (phase1State a0 αG b0 i) n0 L : ℝ)) * δ + δ' := by
  set s0 := phase1State a0 αG b0 i with hs0
  have hcG : Continuous (phase1G (thetaG0 n0 a0 αG b0) i) := by
    have : phase1G (thetaG0 n0 a0 αG b0) i =
        fun x => thetaSum n0 (a0 + αG / 2 ^ i * x) b0 := by
      funext x; rw [phase1G_theta]; rfl
    rw [this]; exact thetaSum_affine_continuous _ _ _ _
  obtain ⟨hD1, hD2⟩ := schedKExact_diff s0 L hτ
  have hd := phase1_lead_outer_decomp_any n0 a0 αG b0 i L (schedKExact s0) hτ hD1 hD2 u v c Kn j
  simp only at hd
  rw [phase1_lead_swap _ hcG Kn j c u v huv hK.le, hd]
  set Ck : ℕ → ℂ := fun k => (((Kn : ℂ) ^ j)⁻¹ *
          (schedD s0 L * unitPhase ((schedStates s0 L).1 * k + (schedStates s0 L).2.2 * (k : ℝ) ^ 2))) with hCk
  set Qk : ℕ → ℂ := fun k => ∫ y in (0 : ℝ)..(Kn : ℝ), airyPhaseTerm c 0 0 0 j y *
          ∫ x in u..v, unitPhase (0 + ((schedStates s0 L).2.1 * k - schedA1 s0 L) * x +
            (-schedB s0 L) * x ^ 2 + x * y) * (fun _ => (1 : ℂ)) x with hQk
  have hE : ∀ k ∈ Finset.range (schedLens s0 n0 L), ∃ w : ℂ, ‖Qk k - w‖ ≤
      δ := fun k _ =>
    rem_ev_of_poly_any c (Kn : ℝ) j u v 0 _ (-schedB s0 L) _ continuous_const hK.le huv
      (fun ε hε => ⟨1, fun _ => 1, fun x _ _ => by simp [hε.le]⟩) δ hδ
  obtain ⟨w, hw⟩ := approx_weighted_sum (Finset.range (schedLens s0 n0 L)) Qk Ck _ hE
  obtain ⟨wr, hr⟩ := phase1_rem_integral_eval s0 n0 L u v c Kn j (by exact_mod_cast hK) huv hτ δ' hδ'
  refine ⟨w + wr, ?_⟩
  -- weights
  have hCn : ∀ k, ‖Ck k‖ = ((Kn : ℝ) ^ j)⁻¹ * ‖schedD s0 L‖ := by
    intro k
    rw [hCk]; dsimp only
    rw [norm_mul, norm_mul, unitPhase_norm, mul_one, norm_inv,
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
      airyPhaseTerm c 0 0 0 j y *
          ∫ x in u..v, unitPhase (0 + ((schedStates s0 L).2.1 * k - schedA1 s0 L) * x +
            (-schedB s0 L) * x ^ 2 + x * y) * (fun _ => (1 : ℂ)) x) + R - (w + wr) =
      (((∑ k ∈ Finset.range (schedLens s0 n0 L), Ck k * Qk k) - w)) + (R - wr) := by
    simp only [hQk]; ring
  rw [this]
  exact (norm_add_le _ _).trans (add_le_add (hw.trans hsum) hr)



end ThreeTen
end DirichletDivisor
