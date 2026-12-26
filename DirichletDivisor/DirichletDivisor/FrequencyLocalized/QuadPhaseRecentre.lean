module

public import DirichletDivisor.FrequencyLocalized.ThetaPhase1Wrapper
public import DirichletDivisor.FrequencyLocalized.QuadOuterLin
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Lead

@[expose] public section

set_option linter.style.whitespace false

/-!
# WP1: recentring the `x`-interval of a `quadPhase` integral

`∫_u^v quadPhase α β x dx = e(αu - βu²) · ∫_0^{v-u} quadPhase (α - 2βu) β t dt`, so a piece
`[u,v]` of the Phase 1 integral becomes the `[0,w]` integral of `quadOuterTermLin`, with the extra
outer phase `e(uy)` absorbed in `η` (note `α_k - θ y` with `θ = -1`, and
`e(u(α_k + y) - βu²) = e(uα_k - βu²) · e(uy)`).
-/

namespace DirichletDivisor
namespace ThreeTen

open intervalIntegral

theorem quadPhase_real_shift (α β u t : ℝ) :
    quadPhase α β ((u + t : ℝ) : ℂ) =
      unitPhase (α * u - β * u ^ 2) * quadPhase (α - 2 * β * u) β (t : ℂ) := by
  rw [quadPhase_real, quadPhase_real, ← unitPhase_add]
  congr 1
  ring

theorem integral_quadPhase_recentre (α β u v : ℝ) :
    ∫ x in u..v, quadPhase α β (x : ℂ) =
      unitPhase (α * u - β * u ^ 2) * ∫ t in (0 : ℝ)..(v - u), quadPhase (α - 2 * β * u) β (t : ℂ) := by
  have h := intervalIntegral.integral_comp_add_left (a := 0) (b := v - u)
    (fun x : ℝ => quadPhase α β (x : ℂ)) u
  rw [add_zero, show u + (v - u) = v by ring] at h
  rw [← h, ← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_congr fun t _ => ?_
  exact quadPhase_real_shift α β u t

end ThreeTen
end DirichletDivisor

namespace DirichletDivisor
namespace ThreeTen

open intervalIntegral

theorem l53G_zero_continuous_in_y (G : ℝ → ℂ) (hG : Continuous G) (u v : ℝ) :
    Continuous fun y : ℝ => l53G G 0 y u v := by
  unfold l53G
  have hj : Continuous (Function.uncurry fun (y x : ℝ) =>
      G x * (((x : ℂ)) ^ 0 * unitPhase (y * x))) := by
    have : Continuous fun p : ℝ × ℝ => unitPhase (p.1 * p.2) :=
      unitPhase_continuous.comp (continuous_fst.mul continuous_snd)
    simp only [Function.uncurry, pow_zero, one_mul]
    exact (hG.comp continuous_snd).mul this
  exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
    (f := fun y x => G x * (((x : ℂ)) ^ 0 * unitPhase (y * x))) hj u v

end ThreeTen
end DirichletDivisor

namespace DirichletDivisor
namespace ThreeTen

open intervalIntegral Finset

/-- **The Phase 1 lead as Lemma 5.5 outer integrals plus the remainder integral.**
`∫_0^K (y/K)^j e(cy³) ∫_u^v G_i(x) e(xy) dx dy = Σ_k C_k ∫_0^K quadOuterTermLin u α'_k β (-1) c (v-u) j y dy
+ ∫_0^K (y/K)^j e(cy³) ∫_u^v rem(x) e(xy) dx dy`, with `θ = -1`, `η = u`, `w = v - u`,
`α'_k = α_k - 2βu`, `C_k = K^{-j} wt_k e(α_k u - βu²)`. -/
theorem phase1_lead_outer_decomp (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ) (K : ℕ → ℝ → ℂ)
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
          (schedD s0 L * unitPhase ((schedStates s0 L).1 * k + (schedStates s0 L).2.2 * (k : ℝ) ^ 2)) *
          unitPhase (((schedStates s0 L).2.1 * k - schedA1 s0 L) * u - schedB s0 L * u ^ 2)) *
        ∫ y in (0 : ℝ)..(Kn : ℝ), quadOuterTermLin u
          (((schedStates s0 L).2.1 * k - schedA1 s0 L) - 2 * schedB s0 L * u) (schedB s0 L) (-1) c
          (v - u) j y) +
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
          (schedD s0 L * unitPhase ((schedStates s0 L).1 * k + (schedStates s0 L).2.2 * (k : ℝ) ^ 2)) *
          unitPhase (A k * u - β * u ^ 2) with hCk
  set Q : ℕ → ℝ → ℂ := fun k => quadOuterTermLin u (A k - 2 * β * u) β (-1) c (v - u) j with hQ
  set F : ℝ → ℂ := fun y => (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
        l53G (phase1G (thetaG0 n0 a0 αG b0) i) 0 y u v with hF
  set R : ℝ → ℂ := fun y => (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
        ∫ x in u..v, schedRem s0 n0 K L x * unitPhase (x * y) with hR
  have hpt : ∀ y : ℝ, F y = (∑ k ∈ range (schedLens s0 n0 L), Ck k * Q k y) + R y := by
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
    have hrc := integral_quadPhase_recentre (A k + y) β u v
    have e1 : unitPhase ((A k + y) * u - β * u ^ 2) =
        unitPhase (A k * u - β * u ^ 2) * unitPhase (u * y) := by
      rw [← unitPhase_add]; congr 1; ring
    have e2 : (A k + y) - 2 * β * u = (A k - 2 * β * u) - (-1) * y := by ring
    have hex : Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (u : ℂ) * (y : ℂ))) =
        unitPhase (c * y ^ 3) * unitPhase (u * y) := by
      unfold unitPhase; rw [← Complex.exp_add]; congr 1; push_cast; ring
    have hin : ∫ x in u..v, quadPhase (A k - (-1) * y) β (x : ℂ) =
        unitPhase (A k * u - β * u ^ 2) * unitPhase (u * y) *
          ∫ t in (0 : ℝ)..(v - u), quadPhase ((A k - 2 * β * u) - (-1) * y) β (t : ℂ) := by
      rw [show A k - (-1) * y = A k + y by ring, hrc, e1, e2]
    rw [hin]
    simp only [hCk, hQ, quadOuterTermLin]
    rw [hy, hex]
    ring
  have hFc : Continuous F := by
    refine Continuous.mul ?_ (l53G_zero_continuous_in_y _ hcG u v)
    have : Continuous fun y : ℝ => (((y / (Kn : ℝ) : ℝ) : ℂ)) ^ j := by fun_prop
    exact this.mul (unitPhase_continuous.comp (by fun_prop))
  have hQc : ∀ k, Continuous (Q k) := fun k => quadOuterTerm_continuousLin _ _ _ _ _ _ _
  have hSc : Continuous fun y => ∑ k ∈ range (schedLens s0 n0 L), Ck k * Q k y :=
    continuous_finsetSum _ fun k _ => continuous_const.mul (hQc k)
  have hRc : Continuous R := by
    have : R = fun y => F y - ∑ k ∈ range (schedLens s0 n0 L), Ck k * Q k y := by
      funext y; rw [hpt y]; ring
    rw [this]; exact hFc.sub hSc
  have h1 : ∫ y in (0 : ℝ)..(Kn : ℝ), F y =
      (∫ y in (0 : ℝ)..(Kn : ℝ), ∑ k ∈ range (schedLens s0 n0 L), Ck k * Q k y) +
        ∫ y in (0 : ℝ)..(Kn : ℝ), R y := by
    simp_rw [hpt]
    exact intervalIntegral.integral_add (hSc.intervalIntegrable _ _) (hRc.intervalIntegrable _ _)
  have h2 : ∫ y in (0 : ℝ)..(Kn : ℝ), ∑ k ∈ range (schedLens s0 n0 L), Ck k * Q k y =
      ∑ k ∈ range (schedLens s0 n0 L), Ck k * ∫ y in (0 : ℝ)..(Kn : ℝ), Q k y := by
    have hint : ∀ k ∈ range (schedLens s0 n0 L),
        IntervalIntegrable (fun y => Ck k * Q k y) MeasureTheory.volume 0 (Kn : ℝ) :=
      fun k _ => (continuous_const.mul (hQc k)).intervalIntegrable _ _
    refine (intervalIntegral.integral_finsetSum hint).trans ?_
    refine Finset.sum_congr rfl fun k _ => ?_
    exact intervalIntegral.integral_const_mul _ _
  rw [h2] at h1
  exact h1

end ThreeTen
end DirichletDivisor
