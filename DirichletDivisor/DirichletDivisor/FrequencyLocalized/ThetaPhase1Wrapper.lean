module

public import DirichletDivisor.FrequencyLocalized.ThetaIterLemma55Match
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Iterate

@[expose] public section

set_option linter.style.whitespace false

/-!
# WP1 (middle modes): the Phase 1 wrapper

Phase 1 hands the quadratic factor `G₀(x) = F(K; a₀ + α_G x, b₀) = thetaSum K (a₀ + α_G x) b₀` to
the level-`i` pieces `phase1G G₀ i x = G₀(x/2^i)`, which is `thetaSum K (a₀ + (α_G/2^i) x) b₀`: the
state `s₀ = (a₀, α_G/2^i, b₀)` with `n₀ = K`.  This file runs the scheduled reciprocity iteration on
it and integrates against the outer phase `e(xy)`:

`∫_u^v G_i(x) e(xy) dx = ∑_{k<n_L} wt_k ∫_u^v quadPhase(α_k + y) β x dx + ∫_u^v rem(x) e(xy) dx`

with `β = schedB`, `α_k = α_L k - schedA1`, `wt_k = schedD · e(z_L k + τ_L k²)`.  The first sum is the
Lemma 5.5 inner integral (θ = -1 for `e(+xy)`); `rem` is the exact accumulated boundary terms.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset MeasureTheory intervalIntegral

theorem thetaSum_affine_continuous (n : ℕ) (z α τ : ℝ) :
    Continuous (fun x : ℝ => thetaSum n (z + α * x) τ) := by
  unfold thetaSum
  refine continuous_finsetSum _ fun k _ => ?_
  exact unitPhase_continuous.comp (by fun_prop)

theorem quadPhase_real_continuous (α β : ℝ) :
    Continuous (fun x : ℝ => quadPhase α β (x : ℂ)) :=
  (quadPhase_differentiable α β).continuous.comp Complex.continuous_ofReal

/-- The starting state of the iteration at Phase 1 level `i`: `(a₀, α_G/2^i, b₀)`. -/
noncomputable def phase1State (a0 αG b0 : ℝ) (i : ℕ) : RecipState := (a0, αG / 2 ^ i, b0)

/-- The quadratic factor `G₀(x) = F(K; a₀ + α_G x, b₀)`. -/
noncomputable def thetaG0 (n0 : ℕ) (a0 αG b0 : ℝ) : ℝ → ℂ := fun x => thetaSum n0 (a0 + αG * x) b0

theorem phase1G_theta (n0 : ℕ) (a0 αG b0 : ℝ) (i : ℕ) (x : ℝ) :
    phase1G (thetaG0 n0 a0 αG b0) i x =
      thetaSum n0 ((phase1State a0 αG b0 i).1 + (phase1State a0 αG b0 i).2.1 * x)
        (phase1State a0 αG b0 i).2.2 := by
  unfold phase1G thetaG0 phase1State
  congr 1
  ring

/-- The accumulated boundary terms of the scheduled iteration. -/
noncomputable def schedRem (s0 : RecipState) (n0 : ℕ) (K : ℕ → ℝ → ℂ) (L : ℕ) (x : ℝ) : ℂ :=
  ∑ l ∈ range L,
    (∏ j ∈ range l, (schedLevel (schedStates s0 j)).coeff2 (schedStates s0 j) x) *
      (schedLevel (schedStates s0 l)).bd2 (K l) (schedStates s0 l) x
        (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l)

/-- **Pointwise expansion of the Phase 1 factor** by the scheduled reciprocity iteration. -/
theorem phase1_pointwise (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ) (K : ℕ → ℝ → ℂ)
    (hτ : ∀ l < L, (schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l) ≠ 0)
    (hD1 : ∀ l < L, MordellDiff1 (K l) |(schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l)|)
    (hD2 : ∀ l < L, MordellDiff2 (K l) |(schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l)|) (x : ℝ) :
    phase1G (thetaG0 n0 a0 αG b0) i x =
      (∏ l ∈ range L, (schedLevel (schedStates (phase1State a0 αG b0 i) l)).coeff2
          (schedStates (phase1State a0 αG b0 i) l) x) *
        (∑ k ∈ range (schedLens (phase1State a0 αG b0 i) n0 L),
          unitPhase (((schedStates (phase1State a0 αG b0 i) L).1 +
              (schedStates (phase1State a0 αG b0 i) L).2.1 * x) * k +
            (schedStates (phase1State a0 αG b0 i) L).2.2 * (k : ℝ) ^ 2)) +
        schedRem (phase1State a0 αG b0 i) n0 K L x := by
  rw [phase1G_theta, schedIter _ n0 K L hτ hD1 hD2 x]
  rfl

/-- **Integrated form: the Lemma 5.5 shape.**  For every `u, v, y`,
`∫_u^v G_i(x) e(xy) dx = ∑_k wt_k ∫_u^v quadPhase (α_k + y) β x dx + ∫_u^v rem(x) e(xy) dx`. -/
theorem phase1_piece_integral (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ) (K : ℕ → ℝ → ℂ)
    (hτ : ∀ l < L, (schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l) ≠ 0)
    (hD1 : ∀ l < L, MordellDiff1 (K l) |(schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l)|)
    (hD2 : ∀ l < L, MordellDiff2 (K l) |(schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l)|) (u v y : ℝ) :
    ∫ x in u..v, phase1G (thetaG0 n0 a0 αG b0) i x * unitPhase (x * y) =
      (∑ k ∈ range (schedLens (phase1State a0 αG b0 i) n0 L),
        (schedD (phase1State a0 αG b0 i) L *
            unitPhase ((schedStates (phase1State a0 αG b0 i) L).1 * k +
              (schedStates (phase1State a0 αG b0 i) L).2.2 * (k : ℝ) ^ 2)) *
          ∫ x in u..v, quadPhase (((schedStates (phase1State a0 αG b0 i) L).2.1 * k -
              schedA1 (phase1State a0 αG b0 i) L) - (-1) * y)
            (schedB (phase1State a0 αG b0 i) L) (x : ℂ)) +
        ∫ x in u..v, schedRem (phase1State a0 αG b0 i) n0 K L x * unitPhase (x * y) := by
  set s0 := phase1State a0 αG b0 i with hs0
  have hmain : ∀ x : ℝ, phase1G (thetaG0 n0 a0 αG b0) i x * unitPhase (x * y) =
      (∑ k ∈ range (schedLens s0 n0 L),
        (schedD s0 L * unitPhase ((schedStates s0 L).1 * k + (schedStates s0 L).2.2 * (k : ℝ) ^ 2)) *
          quadPhase (((schedStates s0 L).2.1 * k - schedA1 s0 L) - (-1) * y) (schedB s0 L) (x : ℂ)) +
        schedRem s0 n0 K L x * unitPhase (x * y) := by
    intro x
    rw [phase1_pointwise n0 a0 αG b0 i L K hτ hD1 hD2 x, add_mul, mul_sum, sum_mul]
    congr 1
    refine sum_congr rfl fun k _ => ?_
    have := sched_integrand_eq s0 L hτ x (-y) k
    rw [show -(x * -y) = x * y by ring] at this
    calc _ = unitPhase (x * y) * ((∏ l ∈ range L, (schedLevel (schedStates s0 l)).coeff2
          (schedStates s0 l) x) * unitPhase (((schedStates s0 L).1 + (schedStates s0 L).2.1 * x) * k +
            (schedStates s0 L).2.2 * (k : ℝ) ^ 2)) := by ring
      _ = _ := by rw [show ((-1 : ℝ) * y) = 1 * -y by ring]; exact this
  -- continuity of the pieces
  have hcG : Continuous (fun x : ℝ => phase1G (thetaG0 n0 a0 αG b0) i x) := by
    have : (fun x : ℝ => phase1G (thetaG0 n0 a0 αG b0) i x) =
        fun x => thetaSum n0 (a0 + αG / 2 ^ i * x) b0 := by
      funext x; rw [phase1G_theta]; rfl
    rw [this]; exact thetaSum_affine_continuous _ _ _ _
  have hce : Continuous (fun x : ℝ => unitPhase (x * y)) :=
    unitPhase_continuous.comp (continuous_id.mul continuous_const)
  have hq : ∀ k : ℕ, Continuous (fun x : ℝ =>
      (schedD s0 L * unitPhase ((schedStates s0 L).1 * k + (schedStates s0 L).2.2 * (k : ℝ) ^ 2)) *
        quadPhase (((schedStates s0 L).2.1 * k - schedA1 s0 L) - (-1) * y) (schedB s0 L) (x : ℂ)) :=
    fun k => continuous_const.mul (quadPhase_real_continuous _ _)
  have hsumc : Continuous (fun x : ℝ => ∑ k ∈ range (schedLens s0 n0 L),
      (schedD s0 L * unitPhase ((schedStates s0 L).1 * k + (schedStates s0 L).2.2 * (k : ℝ) ^ 2)) *
        quadPhase (((schedStates s0 L).2.1 * k - schedA1 s0 L) - (-1) * y) (schedB s0 L) (x : ℂ)) :=
    continuous_finsetSum _ fun k _ => hq k
  have hrem : Continuous (fun x : ℝ => schedRem s0 n0 K L x * unitPhase (x * y)) := by
    have : (fun x : ℝ => schedRem s0 n0 K L x * unitPhase (x * y)) = fun x =>
        phase1G (thetaG0 n0 a0 αG b0) i x * unitPhase (x * y) - ∑ k ∈ range (schedLens s0 n0 L),
          (schedD s0 L * unitPhase ((schedStates s0 L).1 * k +
            (schedStates s0 L).2.2 * (k : ℝ) ^ 2)) *
            quadPhase (((schedStates s0 L).2.1 * k - schedA1 s0 L) - (-1) * y) (schedB s0 L) (x : ℂ) := by
      funext x; rw [hmain x]; ring
    rw [this]; exact (hcG.mul hce).sub hsumc
  simp_rw [hmain]
  rw [intervalIntegral.integral_add (hsumc.intervalIntegrable _ _) (hrem.intervalIntegrable _ _),
    intervalIntegral.integral_finsetSum (fun k _ => (hq k).intervalIntegrable _ _)]
  congr 1
  refine sum_congr rfl fun k _ => ?_
  rw [intervalIntegral.integral_const_mul]

end ThreeTen
end DirichletDivisor
