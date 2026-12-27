module

public import DirichletDivisor.FrequencyLocalized.QuadPhaseLTotal
public import DirichletDivisor.FrequencyLocalized.QuadQAmpValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 window integral, any sign of the leading coefficient and any depth `L`
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem qampSum_exists (n : ℕ) (w : ℕ → ℝ) (hw : ∀ k, 0 ≤ w k) (q1f : ℕ → ℝ) (q2 c K xa xb : ℝ)
    (j R m : ℕ) (hK : 0 ≤ K) (hx : xa ≤ xb) (T : ℝ) (hT : 0 < T) :
    ∃ ε εA η : ℝ, 0 < ε ∧ 0 < εA ∧ 0 < η ∧
      ∑ k ∈ range n, w k * qampErr 1 0 0 0 0 (q1f k) q2 c K xa xb ε εA η j R m ≤ T := by
  set Cq : ℝ := K ^ j * K * ((xb - xa) * (2 * Real.pi * (|xa| + |xb|) ^ 2)) with hCq
  set S : ℝ := (∑ k ∈ range n, w k) * Cq with hS
  have hS0 : 0 ≤ S := by
    have := sub_nonneg.2 hx
    rw [hS, hCq]; have := Finset.sum_nonneg (fun k (_ : k ∈ range n) => hw k); positivity
  set η : ℝ := T / (4 * (S + 1)) with hη
  have hη0 : 0 < η := by positivity
  have hfl : ∑ k ∈ range n, w k * qampErr 1 0 0 0 0 (q1f k) q2 c K xa xb 0 0 η j R m ≤ T / 4 := by
    calc _ ≤ ∑ k ∈ range n, w k * (η * (‖(1 : ℂ)‖ * Cq)) :=
          Finset.sum_le_sum (fun k _ => mul_le_mul_of_nonneg_left
            (qampErr_floor 1 0 0 0 0 (q1f k) q2 c K xa xb η j R m hη0.le hK hx) (hw k))
      _ = η * S := by
          rw [hS, norm_one, one_mul, Finset.sum_mul, Finset.mul_sum]
          exact Finset.sum_congr rfl (fun k _ => by ring)
      _ ≤ T / 4 := by
          rw [hη, div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
          nlinarith [hS0, hT]
  have hc : Continuous fun p : ℝ × ℝ =>
      ∑ k ∈ range n, w k * qampErr 1 0 0 0 0 (q1f k) q2 c K xa xb p.1 p.2 η j R m :=
    continuous_finsetSum _ (fun k _ => continuous_const.mul (qampErr_continuous _ _ _ _ _ _ _ _ _ _ _ _ _ _ _))
  have hlt : ∑ k ∈ range n, w k * qampErr 1 0 0 0 0 (q1f k) q2 c K xa xb ((0 : ℝ), (0 : ℝ)).1
      ((0 : ℝ), (0 : ℝ)).2 η j R m < T := by
    simp only; linarith
  have hev := hc.continuousAt.eventually_lt continuousAt_const hlt
  obtain ⟨r, hr, hball⟩ := Metric.mem_nhds_iff.1 hev
  refine ⟨r / 2, r / 2, η, by positivity, by positivity, hη0, ?_⟩
  have : ((r / 2, r / 2) : ℝ × ℝ) ∈ Metric.ball ((0, 0) : ℝ × ℝ) r := by
    rw [Metric.mem_ball, Prod.dist_eq]
    have : dist (r / 2) (0 : ℝ) = r / 2 := by
      rw [Real.dist_eq, sub_zero, abs_of_pos (by positivity)]
    simp only [this, max_self]
    linarith
  exact (hball this).le

theorem phase1_L_total_any (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ)
    (hτ : ∀ l < L, (schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l) ≠ 0)
    (u v c : ℝ) (Kn j : ℕ) (huv : u ≤ v) (hK : 0 < (Kn : ℝ))
    (hL : 0 < schedLens (phase1State a0 αG b0 i) n0 L) (T : ℝ) (hT : 0 < T) :
    ∃ ε εA η ε2 εA2 δ2 η2 : ℝ, 0 < ε ∧ 0 < εA ∧ 0 < η ∧ 0 < ε2 ∧ 0 < εA2 ∧ 0 < δ2 ∧ 0 < η2 ∧
      ‖(∫ x in u..v, phase1G (thetaG0 n0 a0 αG b0) i x *
          (∫ y in (0 : ℝ)..(Kn : ℝ), cubicIntegrand Kn j x c y)) -
        ((((1 / (Kn : ℝ) : ℝ) : ℂ) ^ j) *
          schedRemVal (phase1State a0 αG b0 i) n0 L 0 0 0 c (Kn : ℝ) u v ε2 εA2 δ2 η2 j 0 0 +
          ∑ k ∈ Finset.range (schedLens (phase1State a0 αG b0 i) n0 L),
            (((Kn : ℂ) ^ j)⁻¹ * (schedD (phase1State a0 αG b0 i) L *
              unitPhase ((schedStates (phase1State a0 αG b0 i) L).1 * k +
                (schedStates (phase1State a0 αG b0 i) L).2.2 * (k : ℝ) ^ 2))) *
            qampVal 1 0 0 0 0 (((schedStates (phase1State a0 αG b0 i) L).2.1 * k -
              schedA1 (phase1State a0 αG b0 i) L)) (-schedB (phase1State a0 αG b0 i) L) c
              (Kn : ℝ) u v ε εA η j 0 0)‖ ≤ T := by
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
  set q1f : ℕ → ℝ := fun k => (schedStates s0 L).2.1 * k - schedA1 s0 L with hq1f
  set cj : ℝ := (1 / (Kn : ℝ)) ^ j with hcj
  have hcj0 : 0 < cj := by positivity
  obtain ⟨ε, εA, η, hε, hεA, hη, hq⟩ := qampSum_exists (schedLens s0 n0 L) (fun k => ‖Ck k‖)
    (fun k => norm_nonneg _) q1f (-schedB s0 L) c (Kn : ℝ) u v j 0 0 hK.le huv (T / 2) (by positivity)
  obtain ⟨ε2, εA2, δ2, η2, hε2, hεA2, hδ2, hη2, hrem⟩ := schedRemErr_exists s0 n0 L 0 0 0 c (Kn : ℝ) u v j 0 0
    hK.le huv (T / (2 * cj)) (by positivity)
  refine ⟨ε, εA, η, ε2, εA2, δ2, η2, hε, hεA, hη, hε2, hεA2, hδ2, hη2, ?_⟩
  set Qk : ℕ → ℂ := fun k => ∫ y in (0 : ℝ)..(Kn : ℝ), airyPhaseTerm c 0 0 0 j y *
          ∫ x in u..v, unitPhase (0 + (q1f k) * x +
            (-schedB s0 L) * x ^ 2 + x * y) * (fun _ => (1 : ℂ)) x with hQk
  have hQ : ∀ k, ‖Qk k - qampVal 1 0 0 0 0 (q1f k) (-schedB s0 L) c (Kn : ℝ) u v ε εA η j 0 0‖ ≤
      qampErr 1 0 0 0 0 (q1f k) (-schedB s0 L) c (Kn : ℝ) u v ε εA η j 0 0 := by
    intro k
    have h := qamp_rem_value 1 0 0 0 0 (q1f k) (-schedB s0 L) c (Kn : ℝ) u v ε εA η j 0 0 hη hK huv hε hεA
    have e : Qk k = remI c (Kn : ℝ) j u v 0 (q1f k) (-schedB s0 L)
        (fun x => 1 * unitPhase (0 + 0 * x + 0 * x ^ 2)) := by
      unfold remI
      refine intervalIntegral.integral_congr (fun y _ => ?_)
      show _ = _
      simp [hQk, unitPhase]
    rw [e]; exact h
  have hrem' := schedRem_value s0 n0 L 0 0 0 c (Kn : ℝ) u v ε2 εA2 δ2 η2 j 0 0
    (fun l hl => abs_pos.2 (hτ l hl)) hK huv hε2 hεA2 hδ2 hη2
  have hb := rem_double_eq_remI c Kn j u v hK (schedRem s0 n0 (schedKExact s0) L)
  generalize (∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
    ∫ x in u..v, schedRem s0 n0 (schedKExact s0) L x * unitPhase (x * y)) = R at hb ⊢
  rw [hb]
  set Rm := remI c (Kn : ℝ) j u v 0 0 0 (schedRem s0 n0 (schedKExact s0) L)
  set Vl := schedRemVal s0 n0 L 0 0 0 c (Kn : ℝ) u v ε2 εA2 δ2 η2 j 0 0
  have hcn : ‖(((1 / (Kn : ℝ) : ℝ) : ℂ) ^ j)‖ = cj := by
    simp only [hcj, norm_pow, Complex.norm_real, Real.norm_eq_abs]
    rw [abs_of_nonneg (by positivity)]
  have e3 : (∑ k ∈ Finset.range (schedLens s0 n0 L), Ck k * Qk k) +
      (((1 / (Kn : ℝ) : ℝ) : ℂ) ^ j) * Rm -
      ((((1 / (Kn : ℝ) : ℝ) : ℂ) ^ j) * Vl + ∑ k ∈ Finset.range (schedLens s0 n0 L), Ck k *
        qampVal 1 0 0 0 0 (q1f k) (-schedB s0 L) c (Kn : ℝ) u v ε εA η j 0 0) =
      (∑ k ∈ Finset.range (schedLens s0 n0 L), Ck k * (Qk k -
        qampVal 1 0 0 0 0 (q1f k) (-schedB s0 L) c (Kn : ℝ) u v ε εA η j 0 0)) +
      (((1 / (Kn : ℝ) : ℝ) : ℂ) ^ j) * (Rm - Vl) := by
    simp only [mul_sub, Finset.sum_sub_distrib]; ring
  rw [e3]
  refine (norm_add_le _ _).trans ?_
  have hs1 : ‖∑ k ∈ Finset.range (schedLens s0 n0 L), Ck k * (Qk k -
        qampVal 1 0 0 0 0 (q1f k) (-schedB s0 L) c (Kn : ℝ) u v ε εA η j 0 0)‖ ≤ T / 2 := by
    refine (norm_sum_le _ _).trans (le_trans (Finset.sum_le_sum (fun k _ => ?_)) hq)
    rw [norm_mul]
    exact mul_le_mul_of_nonneg_left (hQ k) (norm_nonneg _)
  have hs2 : ‖(((1 / (Kn : ℝ) : ℝ) : ℂ) ^ j) * (Rm - Vl)‖ ≤ T / 2 := by
    rw [norm_mul, hcn]
    calc cj * ‖Rm - Vl‖ ≤ cj * (T / (2 * cj)) := mul_le_mul_of_nonneg_left (hrem'.trans hrem) hcj0.le
      _ = T / 2 := by field_simp
  linarith

theorem phase1_L_total_mid (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ)
    (hτ : ∀ l < L, (schedLevel (schedStates (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) l)).τ'
      (schedStates (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) l) ≠ 0)
    (c : ℝ) (Kn j : ℕ) (hK : 0 < (Kn : ℝ))
    (hL : 0 < schedLens (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) n0 L) (T : ℝ) (hT : 0 < T) :
    ∃ ε εA η ε2 εA2 δ2 η2 : ℝ, 0 < ε ∧ 0 < εA ∧ 0 < η ∧ 0 < ε2 ∧ 0 < εA2 ∧ 0 < δ2 ∧ 0 < η2 ∧
      ‖(∫ x in (1 / 4 : ℝ)..(3 / 4), phase1G (thetaG0 n0 a0 αG b0) i (x - 1 / 2) *
          (∫ y in (0 : ℝ)..(Kn : ℝ), cubicIntegrand Kn j x c y)) -
        ((((1 / (Kn : ℝ) : ℝ) : ℂ) ^ j) *
          schedRemVal (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) n0 L 0 0 0 c (Kn : ℝ) (1 / 4) (3 / 4)
            ε2 εA2 δ2 η2 j 0 0 +
          ∑ k ∈ Finset.range (schedLens (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) n0 L),
            (((Kn : ℂ) ^ j)⁻¹ * (schedD (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) L *
              unitPhase ((schedStates (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) L).1 * k +
                (schedStates (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) L).2.2 * (k : ℝ) ^ 2))) *
            qampVal 1 0 0 0 0 (((schedStates (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) L).2.1 * k -
              schedA1 (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) L))
              (-schedB (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) L) c
              (Kn : ℝ) (1 / 4) (3 / 4) ε εA η j 0 0)‖ ≤ T := by
  have hfun : (fun x : ℝ => phase1G (thetaG0 n0 a0 αG b0) i (x - 1 / 2) *
        (∫ y in (0 : ℝ)..(Kn : ℝ), cubicIntegrand Kn j x c y)) =
      fun x => phase1G (thetaG0 n0 (a0 - αG / 2 ^ (i + 1)) αG b0) i x *
        (∫ y in (0 : ℝ)..(Kn : ℝ), cubicIntegrand Kn j x c y) := by
    funext x
    unfold phase1G thetaG0
    congr 2
    rw [pow_succ]
    field_simp
    ring
  rw [hfun]
  exact phase1_L_total_any n0 (a0 - αG / 2 ^ (i + 1)) αG b0 i L hτ (1 / 4) (3 / 4) c Kn j (by norm_num)
    hK hL T hT

end ThreeTen
end DirichletDivisor
