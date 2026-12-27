module

public import DirichletDivisor.FrequencyLocalized.QuadRemSched
public import DirichletDivisor.FrequencyLocalized.QuadPhaseRemInt

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `rem` x-window outer integral is evaluable at any accuracy (WP4 closure of `rem`)

`phase1_rem_integral_eval`: for the exact scheduled kernels, the double integral of `schedRem`
against the unimodular weights `((y/Kn)^j e(c y³)) · e(x y)` is within every `δ > 0` of some value.
-/

open Finset MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem rem_ev_finset_sum {ι : Type*} (S : Finset ι) (c K : ℝ) (j : ℕ) (xa xb q0 q1 q2 : ℝ)
    (hxab : xa ≤ xb) (hK : 0 ≤ K) (f : ι → ℝ → ℂ) (hc : ∀ i ∈ S, Continuous (f i))
    (he : ∀ i ∈ S, RemEv c K j xa xb q0 q1 q2 (f i)) :
    RemEv c K j xa xb q0 q1 q2 (fun x => ∑ i ∈ S, f i x) := by
  classical
  induction S using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty]
    exact rem_ev_of_poly_any c K j xa xb q0 q1 q2 _ continuous_const hK hxab
      (fun ε hε => ⟨0, fun _ => 0, fun x _ _ => by simp [hε.le]⟩)
  | insert a S ha ih =>
    have e1 := he a (Finset.mem_insert_self a S)
    have e2 := ih (fun i hi => hc i (Finset.mem_insert_of_mem hi))
      (fun i hi => he i (Finset.mem_insert_of_mem hi))
    have hcS : Continuous fun x => ∑ i ∈ S, f i x :=
      continuous_finsetSum _ (fun i hi => hc i (Finset.mem_insert_of_mem hi))
    have := rem_ev_add c K j xa xb q0 q1 q2 _ _ (hc a (Finset.mem_insert_self a S)) hcS hK e1 e2
    simpa [Finset.sum_insert ha] using this

theorem schedRem_remEv (s0 : RecipState) (n0 L : ℕ)
    (hτ : ∀ l < L, (schedLevel (schedStates s0 l)).τ' (schedStates s0 l) ≠ 0)
    (xa xb : ℝ) (hxab : xa ≤ xb) (c K : ℝ) (j : ℕ) (q0 q1 q2 : ℝ) (hK : 0 ≤ K) :
    RemEv c K j xa xb q0 q1 q2 (schedRem s0 n0 (schedKExact s0) L) := by
  -- each level's summand
  have hlev : ∀ l ∈ range L, ∃ f1 f2 : ℝ → ℂ,
      KTerm |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| f1 ∧
      KTerm |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| f2 ∧
      ∀ x, (∏ j ∈ range l, (schedLevel (schedStates s0 j)).coeff2 (schedStates s0 j) x) *
        (schedLevel (schedStates s0 l)).bd2 (schedKExact s0 l) (schedStates s0 l) x
          (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l) = f1 x + f2 x := by
    intro l hl
    obtain ⟨f1, f2, k1, k2, hf⟩ := bd2_kterms (schedLevel (schedStates s0 l)) (schedStates s0 l)
      (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l) (hτ l (Finset.mem_range.1 hl))
    obtain ⟨lam, a0, a1, a2, hq⟩ := qamp_prod (fun l => schedLevel (schedStates s0 l))
      (fun l => schedStates s0 l) l
    refine ⟨fun x => lam * unitPhase (a0 + a1 * x + a2 * x ^ 2) * f1 x,
      fun x => lam * unitPhase (a0 + a1 * x + a2 * x ^ 2) * f2 x,
      k1.mul_phase lam a0 a1 a2, k2.mul_phase lam a0 a1 a2, fun x => ?_⟩
    have := hq x
    simp only at this
    show (∏ j ∈ range l, (schedLevel (schedStates s0 j)).coeff2 (schedStates s0 j) x) *
      (schedLevel (schedStates s0 l)).bd2 (mordellK |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|)
        (schedStates s0 l) x (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l) = _
    rw [this, hf x]
    ring
  choose! F1 F2 hk1 hk2 hF using hlev
  have hsum : schedRem s0 n0 (schedKExact s0) L = fun x => ∑ l ∈ range L, (F1 l x + F2 l x) := by
    funext x
    unfold schedRem
    exact Finset.sum_congr rfl (fun l hl => hF l hl x)
  rw [hsum]
  refine rem_ev_finset_sum (range L) c K j xa xb q0 q1 q2 hxab hK _ (fun l hl => ?_) (fun l hl => ?_)
  · have hp : 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| :=
      abs_pos.2 (hτ l (Finset.mem_range.1 hl))
    exact (kterm_continuous _ hp (hk1 l hl)).add (kterm_continuous _ hp (hk2 l hl))
  · have hp : 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| :=
      abs_pos.2 (hτ l (Finset.mem_range.1 hl))
    have e := rem_ev_add c K j xa xb q0 q1 q2 _ _ (kterm_continuous _ hp (hk1 l hl))
      (kterm_continuous _ hp (hk2 l hl)) hK (kterm_remEv _ hp (hk1 l hl) xa xb hxab c K j q0 q1 q2 hK)
      (kterm_remEv _ hp (hk2 l hl) xa xb hxab c K j q0 q1 q2 hK)
    exact e

theorem airyPhaseTerm_zero_eq (c : ℝ) (j : ℕ) (y : ℝ) :
    airyPhaseTerm c 0 0 0 j y = (y : ℂ) ^ j * unitPhase (c * y ^ 3) := by
  unfold airyPhaseTerm unitPhase
  congr 2
  push_cast
  ring

/-- **The `rem` double integral is evaluable at any accuracy** (exact scheduled kernels). -/
theorem phase1_rem_integral_eval (s0 : RecipState) (n0 L : ℕ) (u v c : ℝ) (Kn j : ℕ)
    (hKn : 0 < Kn) (huv : u ≤ v)
    (hτ : ∀ l < L, (schedLevel (schedStates s0 l)).τ' (schedStates s0 l) ≠ 0)
    (δ : ℝ) (hδ : 0 < δ) :
    ∃ w : ℂ, ‖(∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
        ∫ x in u..v, schedRem s0 n0 (schedKExact s0) L x * unitPhase (x * y)) - w‖ ≤ δ := by
  have hKp : (0 : ℝ) < Kn := by exact_mod_cast hKn
  have hKj : (0 : ℝ) < (Kn : ℝ) ^ j := by positivity
  obtain ⟨w, hw⟩ := schedRem_remEv s0 n0 L hτ u v huv c (Kn : ℝ) j 0 0 0 hKp.le (δ * (Kn : ℝ) ^ j)
    (by positivity)
  refine ⟨(((Kn : ℝ) ^ j)⁻¹ : ℝ) * w, ?_⟩
  have hI : (∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
        ∫ x in u..v, schedRem s0 n0 (schedKExact s0) L x * unitPhase (x * y)) =
      (((Kn : ℝ) ^ j)⁻¹ : ℝ) * ∫ y in (0 : ℝ)..(Kn : ℝ), airyPhaseTerm c 0 0 0 j y *
        ∫ x in u..v, unitPhase (0 + 0 * x + 0 * x ^ 2 + x * y) *
          schedRem s0 n0 (schedKExact s0) L x := by
    rw [← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    show _ = _
    have h1 : (∫ x in u..v, schedRem s0 n0 (schedKExact s0) L x * unitPhase (x * y)) =
        ∫ x in u..v, unitPhase (0 + 0 * x + 0 * x ^ 2 + x * y) *
          schedRem s0 n0 (schedKExact s0) L x :=
      intervalIntegral.integral_congr (fun x _ => by
        show _ = _
        rw [show (0 : ℝ) + 0 * x + 0 * x ^ 2 + x * y = x * y by ring]; ring)
    rw [h1, airyPhaseTerm_zero_eq]
    push_cast
    rw [div_pow]
    field_simp
  rw [hI, ← mul_sub, norm_mul]
  have hn : ‖((((Kn : ℝ) ^ j)⁻¹ : ℝ) : ℂ)‖ = ((Kn : ℝ) ^ j)⁻¹ := by
    rw [Complex.norm_real, Real.norm_eq_abs, abs_of_pos (inv_pos.2 hKj)]
  rw [hn]
  calc ((Kn : ℝ) ^ j)⁻¹ * _ ≤ ((Kn : ℝ) ^ j)⁻¹ * (δ * (Kn : ℝ) ^ j) :=
        mul_le_mul_of_nonneg_left hw (inv_pos.2 hKj).le
    _ = δ := by field_simp

end ThreeTen
end DirichletDivisor
