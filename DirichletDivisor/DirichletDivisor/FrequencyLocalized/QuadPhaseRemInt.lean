module

public import DirichletDivisor.FrequencyLocalized.QuadPhaseLead55
public import DirichletDivisor.FrequencyLocalized.ThetaRemBound
public import DirichletDivisor.FrequencyLocalized.ThetaIterKernel
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Lead

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `rem` y-integral, trivial bound

`‖rem‖ ≤ 35 √(n0/n_L)` pointwise (`sched_rem_norm_le`), so the double integral of rem against the
unimodular weights is at most `35 √(n0/n_L) · (v-u) · Kn`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_rem_integral_le (s0 : RecipState) (n0 L : ℕ) (u v c : ℝ) (Kn j : ℕ)
    (huv : u ≤ v) (hL : 0 < schedLens s0 n0 L)
    (hx : ∀ x ∈ Set.Icc u v, ∀ l < L, |(schedStates s0 l).2.1 * x| ≤ 1 / 2) :
    ‖∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
        ∫ x in u..v, schedRem s0 n0 (schedKExact s0) L x * unitPhase (x * y)‖ ≤
      35 * Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ)) * (v - u) * Kn := by
  set M : ℝ := 35 * Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ)) with hM
  have hM0 : 0 ≤ M := by positivity
  have hin : ∀ y : ℝ, ‖∫ x in u..v, schedRem s0 n0 (schedKExact s0) L x * unitPhase (x * y)‖ ≤
      M * (v - u) := by
    intro y
    have hB : ∀ x ∈ Set.uIoc u v,
        ‖schedRem s0 n0 (schedKExact s0) L x * unitPhase (x * y)‖ ≤ M := by
      intro x hxm
      rw [Set.uIoc_of_le huv] at hxm
      rw [norm_mul, unitPhase_norm, mul_one]
      exact sched_rem_norm_le s0 n0 L x hL (hx x ⟨hxm.1.le, hxm.2⟩)
    have := intervalIntegral.norm_integral_le_of_norm_le_const hB
    rwa [abs_of_nonneg (sub_nonneg.2 huv)] at this
  have hout : ∀ y ∈ Set.uIoc (0 : ℝ) (Kn : ℝ),
      ‖(((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
        ∫ x in u..v, schedRem s0 n0 (schedKExact s0) L x * unitPhase (x * y)‖ ≤ M * (v - u) := by
    intro y hy
    have hK0 : (0 : ℝ) ≤ Kn := Nat.cast_nonneg _
    rw [Set.uIoc_of_le hK0] at hy
    have hq0 : 0 ≤ y / (Kn : ℝ) := div_nonneg hy.1.le hK0
    have hq1 : y / (Kn : ℝ) ≤ 1 := (div_le_one (hy.1.trans_le hy.2)).2 hy.2
    rw [norm_mul, norm_mul, unitPhase_norm, mul_one, norm_pow, Complex.norm_real,
      Real.norm_eq_abs, abs_of_nonneg hq0]
    -- (q^j ≤ 1)
    calc _ ≤ 1 * (M * (v - u)) := by
          gcongr
          · exact pow_le_one₀ hq0 hq1
          · exact hin y
      _ = _ := one_mul _
  have := intervalIntegral.norm_integral_le_of_norm_le_const hout
  rw [abs_of_nonneg (by simp)] at this
  simpa [mul_comm, mul_assoc, mul_left_comm] using this

/-- **The rem integral is below `ε` once the sum length is large enough**:
`n0 (35 (v-u) Kn)^2 ≤ ε² n_L` suffices. -/
theorem phase1_rem_integral_le_eps (s0 : RecipState) (n0 L : ℕ) (u v c ε : ℝ) (Kn j : ℕ)
    (huv : u ≤ v) (hL : 0 < schedLens s0 n0 L) (hε : 0 < ε)
    (hx : ∀ x ∈ Set.Icc u v, ∀ l < L, |(schedStates s0 l).2.1 * x| ≤ 1 / 2)
    (hn : (n0 : ℝ) * (35 * (v - u) * Kn) ^ 2 ≤ ε ^ 2 * (schedLens s0 n0 L : ℝ)) :
    ‖∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
        ∫ x in u..v, schedRem s0 n0 (schedKExact s0) L x * unitPhase (x * y)‖ ≤ ε := by
  refine (phase1_rem_integral_le s0 n0 L u v c Kn j huv hL hx).trans ?_
  have hLp : (0 : ℝ) < schedLens s0 n0 L := by exact_mod_cast hL
  have hd : 0 ≤ (v - u) * Kn := mul_nonneg (sub_nonneg.2 huv) (Nat.cast_nonneg _)
  have hsq : Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ)) * (35 * ((v - u) * Kn)) ≤ ε := by
    rw [← Real.sqrt_sq (by positivity : 0 ≤ 35 * ((v - u) * (Kn : ℝ))),
      ← Real.sqrt_mul (by positivity)]
    rw [Real.sqrt_le_left hε.le]
    rw [div_mul_eq_mul_div, div_le_iff₀ hLp]
    nlinarith [hn]
  calc _ = Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ)) * (35 * ((v - u) * Kn)) := by ring
    _ ≤ ε := hsq

/-- **Phase 1 lead value, evaluated.**  The piece `∫_u^v G(x) ∫_0^K cubicIntegrand dy dx`
(`G` the level-`i` Phase 1 function) is within `Σ_k ‖C_k‖ · lemma55LargeErrAbs + ε₀` of a computable
`w`, where `ε₀` is the rem budget.  Whether the total fits under the accuracy `δ` demanded by
`phase1_total_explicit` is a parameter statement about the (existential) cut `g`. -/
theorem phase1_lead_eval (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ)
    (hτ : ∀ l < L, (schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l) ≠ 0)
    (u v c : ℝ) (Kn j : ℕ) (ε εA ε₀ : ℝ) (huv : u ≤ v)
    (hβ : 0 < schedB (phase1State a0 αG b0 i) L) (hK : 0 < (Kn : ℝ))
    (hε : 0 < ε) (hεA : 0 < εA) (hε₀ : 0 < ε₀)
    (h4 : 4 * Real.sqrt (schedB (phase1State a0 αG b0 i) L) ≤ (Kn : ℝ) * |(-1 : ℝ)|)
    (hcond : 64 * (Kn : ℝ) ^ (2 * j + 6) ≤
      ε ^ 2 * ((Kn : ℝ) * Real.sqrt (schedB (phase1State a0 αG b0 i) L) * |(-1 : ℝ)|))
    (hL : 0 < schedLens (phase1State a0 αG b0 i) n0 L)
    (hx : ∀ x ∈ Set.Icc u v, ∀ l < L, |(schedStates (phase1State a0 αG b0 i) l).2.1 * x| ≤ 1 / 2)
    (hn : (n0 : ℝ) * (35 * (v - u) * Kn) ^ 2 ≤
      ε₀ ^ 2 * (schedLens (phase1State a0 αG b0 i) n0 L : ℝ)) :
    let s0 := phase1State a0 αG b0 i
    ∃ g : ℕ → ℝ, (∀ k ∈ Finset.range (schedLens s0 n0 L), 0 < g k) ∧
      (∀ k ∈ Finset.range (schedLens s0 n0 L),
        quadBudgetOK (schedB s0 L) (-1) (Kn : ℝ) (g k) j ε) ∧ ∃ w : ℂ,
      ‖(∫ x in u..v, phase1G (thetaG0 n0 a0 αG b0) i x *
          (∫ y in (0 : ℝ)..(Kn : ℝ), cubicIntegrand Kn j x c y)) - w‖ ≤
        (∑ k ∈ Finset.range (schedLens s0 n0 L),
          ‖(((Kn : ℂ) ^ j)⁻¹ *
            (schedD s0 L * unitPhase ((schedStates s0 L).1 * k + (schedStates s0 L).2.2 * (k : ℝ) ^ 2)) *
            unitPhase (((schedStates s0 L).2.1 * k - schedA1 s0 L) * u - schedB s0 L * u ^ 2))‖ *
          lemma55LargeErrAbs (schedB s0 L) (-1) (Kn : ℝ) (v - u) (g k) ε εA j) + ε₀ := by
  intro s0
  have hcG : Continuous (phase1G (thetaG0 n0 a0 αG b0) i) := by
    have : phase1G (thetaG0 n0 a0 αG b0) i =
        fun x => thetaSum n0 (a0 + αG / 2 ^ i * x) b0 := by
      funext x; rw [phase1G_theta]; rfl
    rw [this]; exact thetaSum_affine_continuous _ _ _ _
  obtain ⟨hD1, hD2⟩ := schedKExact_diff s0 L hτ
  obtain ⟨g, hg, hbud, w, hw⟩ := phase1_lead_family_approx n0 a0 αG b0 i L (schedKExact s0) hτ hD1 hD2
    u v c Kn j ε εA hβ hK (sub_nonneg.2 huv) hε hεA h4 hcond
  refine ⟨g, hg, hbud, w, ?_⟩
  rw [phase1_lead_swap _ hcG Kn j c u v huv hK.le]
  have hr := phase1_rem_integral_le_eps s0 n0 L u v c ε₀ Kn j huv hL hε₀ hx hn
  generalize (∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
    l53G (phase1G (thetaG0 n0 a0 αG b0) i) 0 y u v) = X at hw ⊢
  generalize (∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
    ∫ x in u..v, schedRem s0 n0 (schedKExact s0) L x * unitPhase (x * y)) = R at hw hr
  have : X - w = (X - R - w) + R := by ring
  rw [this]
  exact (norm_add_le _ _).trans (add_le_add hw hr)

end ThreeTen
end DirichletDivisor
