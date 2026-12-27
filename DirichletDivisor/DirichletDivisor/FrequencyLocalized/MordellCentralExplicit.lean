module

public import DirichletDivisor.FrequencyLocalized.MordellKernelPoly

@[expose] public section

set_option linter.style.whitespace false

/-!
# Central window of the Mordell moment with explicit parameters

`mordellMoment_central_explicit`: the polynomial approximation of `M₀(σ, u0 + βx)` on `[0,w]`
(`|u0| ≤ 1/4`, `|β| w ≤ 1/20`) with the Taylor degree `n`, the Gaussian cut `Y` and the quadrature size `Nr`
as *explicit parameters* meeting three numerical inequalities (no existential choice), and with
explicit coefficients (`mordellCentralCoeff`).
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Explicit Taylor coefficient: `(k!)⁻¹ β^k · h Σ_i (-2πθ y_i)^k g(σ,u0,y_i)`. -/
noncomputable def mordellCentralCoeff (σ Y : ℝ) (Nr : ℕ) (u0 β : ℝ) (k : ℕ) : ℂ :=
  (k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
    iteratedDeriv k (mordellRiemannSum σ Y Nr) (((u0 : ℝ)) : ℂ))

theorem mordellMoment_central_explicit (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w)
    (hu0 : |u0| ≤ 1 / 4) (hs : |β| * w ≤ 1 / 20) (hδ : 0 < δ) (n : ℕ) (Y : ℝ) (Nr : ℕ)
    (hY0 : 0 ≤ Y) (hNr0 : 0 < Nr)
    (hn : 8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * (|u0 + β * 0| + 1 / 16))) * (4 / 5 : ℝ) ^ n < δ / 15)
    (hYY : 8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * (|u0 + β * 0| + 1 / 16))) * Y) /
      (Real.pi * (Real.sqrt 2 / 2 - 2 * (|u0 + β * 0| + 1 / 16))) < δ / 15)
    (hNr' : (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * (|u0 + β * 0| + 1 / 16) +
      Real.pi * Real.sqrt 2)) * (Y - -Y) ^ 2 / (2 * Nr) < δ / 15) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range n, mordellCentralCoeff σ Y Nr u0 β k * (x : ℂ) ^ k‖ ≤ δ := by
  have hg : 0 < Real.sqrt 2 / 2 - 2 * (|u0 + β * 0| + 1 / 16) := by
    have := sqrt_two_div_two_gt
    rw [mul_zero, add_zero]; linarith
  set g : ℝ := Real.sqrt 2 / 2 - 2 * (|u0 + β * 0| + 1 / 16) with hgdef
  set C : ℝ := 8 / (Real.pi * g) with hC
  have hC0 : 0 < C := by positivity
  set q : ℝ := |β| * w / (1 / 16) with hq
  have hq0 : 0 ≤ q := by positivity
  have hq4 : q ≤ 4 / 5 := by
    rw [hq, div_le_iff₀ (by norm_num)]; linarith
  have hq1 : q < 1 := by linarith
  have h1q : 1 / 5 ≤ 1 - q := by linarith
  set ε : ℝ := δ / 15 with hε
  have hε0 : 0 < ε := by positivity
  set A : ℝ := (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * (|u0 + β * 0| + 1 / 16) +
    Real.pi * Real.sqrt 2)) * (Y - -Y) ^ 2 with hA
  intro x hx0 hxw
  have hU : 2 * (|u0 + β * 0| + 1 / 16) < Real.sqrt 2 / 2 := by
    have := sqrt_two_div_two_gt
    rw [mul_zero, add_zero]; linarith [abs_le.mp hu0]
  have hT := mordellMoment_taylor_x σ Y u0 β 0 w (1 / 16) Nr n hσ hY0 (by norm_num) hU hw
    (by linarith [mul_nonneg (abs_nonneg β) hw]) hNr0 x (by rw [sub_zero, abs_of_nonneg hx0]; exact hxw)
  have hsum : ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (((β * (x - 0) : ℝ)) : ℂ) ^ k •
        iteratedDeriv k (mordellRiemannSum σ Y Nr) (((u0 + β * 0 : ℝ)) : ℂ) =
      ∑ k ∈ range n, ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellRiemannSum σ Y Nr) (((u0 + β * 0 : ℝ)) : ℂ))) * (x : ℂ) ^ k := by
    refine Finset.sum_congr rfl (fun k _ => ?_)
    simp only [smul_eq_mul, sub_zero]
    push_cast
    ring
  rw [hsum] at hT
  unfold mordellCentralCoeff
  have e0 : (((u0 + β * 0 : ℝ)) : ℂ) = (u0 : ℂ) := by simp
  rw [e0] at hT
  refine hT.trans ?_
  rw [div_le_iff₀ (by linarith)]
  have hpow : (|β| * w / (1 / 16)) ^ n ≤ (4 / 5) ^ n := pow_le_pow_left₀ hq0 hq4 n
  have : C * q ^ n ≤ C * (4 / 5) ^ n := mul_le_mul_of_nonneg_left hpow hC0.le
  have hsub : (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * (|u0 + β * 0| + 1 / 16) +
      Real.pi * Real.sqrt 2)) * (Y - -Y) ^ 2 / (2 * Nr) < ε := by
    rw [← hA]; exact hNr'
  have hh : C * q ^ n + (8 * Real.exp (-(Real.pi * g) * Y) / (Real.pi * g) +
      A / (2 * Nr)) ≤ 3 * ε := by
    have := hn.le
    linarith [hYY]
  nlinarith [hh, h1q]



end ThreeTen
end DirichletDivisor

namespace DirichletDivisor
namespace ThreeTen

/-- Explicit parameter formulas for the central window: with `Λ = log⁺(1680/(π δ))`,
`n = ⌈5Λ⌉+1`, `Y = (14/π)(Λ+1)`, `Nr = ⌈(15/(2δ))·A⌉+1` where `A` is the Riemann constant. -/
noncomputable def centralLam (δ : ℝ) : ℝ := max 0 (Real.log (15 * (112 / Real.pi) / δ))
noncomputable def centralN (δ : ℝ) : ℕ := ⌈5 * centralLam δ⌉₊ + 1
noncomputable def centralY (δ : ℝ) : ℝ := (14 / Real.pi) * (centralLam δ + 1)
noncomputable def centralNr (σ u0 δ : ℝ) : ℕ :=
  ⌈(4 * (2 * Real.pi * σ * centralY δ + 2 * Real.pi * (|u0| + 1 / 16) + Real.pi * Real.sqrt 2)) *
    (centralY δ - -centralY δ) ^ 2 / (2 * (δ / 15))⌉₊ + 1

theorem central_g_ge (u0 : ℝ) (hu0 : |u0| ≤ 1 / 4) :
    1 / 14 ≤ Real.sqrt 2 / 2 - 2 * (|u0| + 1 / 16) := by
  have := sqrt_two_div_two_gt
  linarith

theorem centralParams_ok (σ u0 δ : ℝ) (hu0 : |u0| ≤ 1 / 4) (hδ : 0 < δ) :
    let g := Real.sqrt 2 / 2 - 2 * (|u0| + 1 / 16)
    8 / (Real.pi * g) * (4 / 5 : ℝ) ^ centralN δ < δ / 15 ∧
    8 * Real.exp (-(Real.pi * g) * centralY δ) / (Real.pi * g) < δ / 15 := by
  intro g
  have hg' := central_g_ge u0 hu0
  have hg : 1 / 14 ≤ g := hg'
  have hg0 : 0 < g := by linarith
  have hpi := Real.pi_pos
  have hC : 8 / (Real.pi * g) ≤ 112 / Real.pi := by
    rw [div_le_div_iff₀ (by positivity) hpi]; nlinarith [mul_nonneg hpi.le (sub_nonneg.2 hg)]
  have hC0 : 0 < 112 / Real.pi := by positivity
  have hlam : Real.log (15 * (112 / Real.pi) / δ) ≤ centralLam δ := le_max_right _ _
  have hlam0 : 0 ≤ centralLam δ := le_max_left _ _
  have hq : (15 * (112 / Real.pi) / δ) = Real.exp (Real.log (15 * (112 / Real.pi) / δ)) :=
    (Real.exp_log (by positivity)).symm
  constructor
  · -- (4/5)^n ≤ exp(-n/5)
    have hn : (centralN δ : ℝ) > 5 * centralLam δ := by
      unfold centralN
      push_cast
      have := Nat.le_ceil (5 * centralLam δ)
      linarith
    have h45 : (4 / 5 : ℝ) ≤ Real.exp (-(1 / 5)) := by
      have : (1 : ℝ) - 1 / 5 ≤ Real.exp (-(1 / 5)) := by
        have := Real.add_one_le_exp (-(1 / 5 : ℝ)); linarith
      linarith
    have hpow : (4 / 5 : ℝ) ^ centralN δ ≤ Real.exp (-(centralN δ : ℝ) / 5) := by
      calc (4 / 5 : ℝ) ^ centralN δ ≤ (Real.exp (-(1 / 5))) ^ centralN δ :=
            pow_le_pow_left₀ (by norm_num) h45 _
        _ = Real.exp (-(centralN δ : ℝ) / 5) := by
            rw [← Real.exp_nat_mul]; congr 1; ring
    have hexp : Real.exp (-(centralN δ : ℝ) / 5) < δ / (15 * (112 / Real.pi)) := by
      rw [lt_div_iff₀ (by positivity)]
      have h1 : Real.exp (-(centralN δ : ℝ) / 5) * Real.exp (Real.log (15 * (112 / Real.pi) / δ)) <
          1 := by
        rw [← Real.exp_add]
        calc Real.exp (-(centralN δ : ℝ) / 5 + Real.log (15 * (112 / Real.pi) / δ)) < Real.exp 0 :=
              Real.exp_lt_exp.2 (by linarith)
          _ = 1 := Real.exp_zero
      rw [← hq] at h1
      have : Real.exp (-(centralN δ : ℝ) / 5) * (15 * (112 / Real.pi)) < δ := by
        have h2 := mul_lt_mul_of_pos_right h1 hδ
        have e : Real.exp (-(centralN δ : ℝ) / 5) * (15 * (112 / Real.pi) / δ) * δ =
            Real.exp (-(centralN δ : ℝ) / 5) * (15 * (112 / Real.pi)) := by field_simp
        linarith
      linarith
    calc 8 / (Real.pi * g) * (4 / 5 : ℝ) ^ centralN δ ≤ 112 / Real.pi * Real.exp (-(centralN δ : ℝ) / 5) :=
          mul_le_mul hC hpow (by positivity) hC0.le
      _ < 112 / Real.pi * (δ / (15 * (112 / Real.pi))) := mul_lt_mul_of_pos_left hexp hC0
      _ = δ / 15 := by field_simp
  · have hexp : Real.exp (-(Real.pi * g) * centralY δ) ≤ Real.exp (-(centralLam δ + 1)) := by
      apply Real.exp_le_exp.2
      unfold centralY
      have : Real.pi * g * (14 / Real.pi * (centralLam δ + 1)) ≥ centralLam δ + 1 := by
        have : Real.pi * g * (14 / Real.pi * (centralLam δ + 1)) = 14 * g * (centralLam δ + 1) := by
          field_simp
        rw [this]; nlinarith [mul_nonneg (sub_nonneg.2 hg) (by linarith : (0:ℝ) ≤ centralLam δ + 1)]
      nlinarith
    have hE : Real.exp (-(centralLam δ + 1)) * (15 * (112 / Real.pi)) < δ := by
      have h1 : Real.exp (-(centralLam δ + 1)) * (15 * (112 / Real.pi) / δ) < 1 := by
        have : Real.exp (-(centralLam δ + 1)) * Real.exp (Real.log (15 * (112 / Real.pi) / δ)) < 1 := by
          rw [← Real.exp_add]
          calc Real.exp (-(centralLam δ + 1) + Real.log (15 * (112 / Real.pi) / δ)) < Real.exp 0 :=
                Real.exp_lt_exp.2 (by linarith)
            _ = 1 := Real.exp_zero
        rwa [← hq] at this
      have h2 := mul_lt_mul_of_pos_right h1 hδ
      have e : Real.exp (-(centralLam δ + 1)) * (15 * (112 / Real.pi) / δ) * δ =
          Real.exp (-(centralLam δ + 1)) * (15 * (112 / Real.pi)) := by field_simp
      linarith
    calc 8 * Real.exp (-(Real.pi * g) * centralY δ) / (Real.pi * g)
        = 8 / (Real.pi * g) * Real.exp (-(Real.pi * g) * centralY δ) := by ring
      _ ≤ 112 / Real.pi * Real.exp (-(centralLam δ + 1)) :=
          mul_le_mul hC hexp (Real.exp_pos _).le hC0.le
      _ < δ / 15 := by nlinarith [hE]

/-- **Central window, fully explicit.**  Degree `centralN δ`, cut `centralY δ`, quadrature
`centralNr σ u0 δ`, coefficients `mordellCentralCoeff`. -/
theorem mordellMoment_central_fixed (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w)
    (hu0 : |u0| ≤ 1 / 4) (hs : |β| * w ≤ 1 / 20) (hδ : 0 < δ) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range (centralN δ),
          mordellCentralCoeff σ (centralY δ) (centralNr σ u0 δ) u0 β k * (x : ℂ) ^ k‖ ≤ δ := by
  obtain ⟨h1, h2⟩ := centralParams_ok σ u0 δ hu0 hδ
  have hY0 : 0 ≤ centralY δ := by
    unfold centralY
    have : 0 ≤ centralLam δ := le_max_left _ _
    positivity
  have hNr0 : 0 < centralNr σ u0 δ := by unfold centralNr; omega
  refine mordellMoment_central_explicit σ u0 β w δ hσ hw hu0 hs hδ (centralN δ) (centralY δ)
    (centralNr σ u0 δ) hY0 hNr0 (by simpa using h1) (by simpa using h2) ?_
  have hε : 0 < δ / 15 := by positivity
  have hNp : (0 : ℝ) < centralNr σ u0 δ := by exact_mod_cast hNr0
  set A : ℝ := (4 * (2 * Real.pi * σ * centralY δ + 2 * Real.pi * (|u0| + 1 / 16) +
    Real.pi * Real.sqrt 2)) * (centralY δ - -centralY δ) ^ 2 with hA
  have hN : A / (2 * (δ / 15)) < (centralNr σ u0 δ : ℝ) := by
    unfold centralNr
    push_cast
    have := Nat.le_ceil (A / (2 * (δ / 15)))
    linarith
  rw [div_lt_iff₀ (by positivity)] at hN
  simp only [mul_zero, add_zero]
  rw [← hA, div_lt_iff₀ (by positivity)]
  nlinarith [hN]

end ThreeTen
end DirichletDivisor
