module

public import DirichletDivisor.FrequencyLocalized.QuadKWindowValueP
public import DirichletDivisor.FrequencyLocalized.QuadKWindowValueZ

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Mordell-kernel window value for every sign of `q₂ + b₂`
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

noncomputable def kwinValAll (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m b : ℕ) : ℂ :=
  if q2 + b2 < 0 then kwinValD τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η j R m b
  else if 0 < q2 + b2 then kwinValP τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η j R m b
  else kwinValZ τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η j R m b

noncomputable def kwinErrAll (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η B : ℝ)
    (j R m b : ℕ) : ℝ :=
  if q2 + b2 < 0 then kwinErrD τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η j R m b
  else if 0 < q2 + b2 then kwinErrP τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η j R m b
  else kwinErrZ τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η B j R m b

theorem kterm_window_value_all (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η B : ℝ)
    (j R m b : ℕ) (hτ : 0 < τ) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η) (hs : |β| * (xb - xa) ≤ 1 / 20)
    (hsegA : ∀ t : ℝ, 0 ≤ t → t ≤ xb - xa → |((u0 + β * xa) - b) + β * t| ≤ 1 / 2)
    (hsegB : ∀ t : ℝ, 0 ≤ t → t ≤ xb - xa → |((u0 + β * xb) - b) + (-β) * t| ≤ 1 / 2)
    (hcellA : EdgeCell (2 * τ) ((u0 + β * xa) - b) β (xb - xa))
    (hcellB : EdgeCell (2 * τ) ((u0 + β * xb) - b) (-β) (xb - xa))
    (hB : ∀ x : ℝ, xa ≤ x → x ≤ xb → ‖∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
      mordellKCoeff τ ((u0 + β * xa) - b) β δ k * ((x - xa : ℝ) : ℂ) ^ k‖ ≤ B) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        mordellK τ (u0 + β * x)) -
      kwinValAll τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η j R m b‖ ≤
      kwinErrAll τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η B j R m b := by
  unfold kwinValAll kwinErrAll
  by_cases h1 : q2 + b2 < 0
  · simp only [if_pos h1]
    exact kterm_window_value_negD τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η j R m b hτ h1 hK
      hxab hε hεA hδ hη hs hsegA hcellA
  · by_cases h2 : 0 < q2 + b2
    · simp only [if_neg h1, if_pos h2]
      exact kterm_window_value_pos τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η j R m b hτ h2 hK
        hxab hε hεA hδ hη (by rwa [abs_neg]) hsegB hcellB
    · simp only [if_neg h1, if_neg h2]
      exact kterm_window_value_zero τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η j R m b hτ
        (le_antisymm (not_lt.1 h2) (not_lt.1 h1)) B hB hK hxab hε hεA hδ hη hs hsegA hcellA

end ThreeTen
end DirichletDivisor
