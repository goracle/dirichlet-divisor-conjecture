module

public import DirichletDivisor.FrequencyLocalized.MordellEdgeFixed
public import DirichletDivisor.FrequencyLocalized.MordellKernelPoly

@[expose] public section

set_option linter.style.whitespace false

/-!
# Mordell moment on a whole window `|u| ≤ 1/2`, fully explicit
Dispatch: central (`|u0| ≤ 1/4`), left edge (`u0 < -1/4`), right edge by evenness.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Degree of the explicit polynomial for the window starting at `u0`. -/
noncomputable def mordellAllN (σ u0 δ : ℝ) : ℕ :=
  if |u0| ≤ 1 / 4 then centralN δ else edgeN σ δ

/-- Explicit coefficients (the right edge uses the mirrored data `(-u0, -β)`). -/
noncomputable def mordellAllCoeff (σ u0 β δ : ℝ) (k : ℕ) : ℂ :=
  if |u0| ≤ 1 / 4 then
    mordellCentralCoeff σ (centralY δ) (centralNr σ u0 δ) u0 β k
  else if u0 < 0 then
    mordellEdgeCoeff σ u0 β (edgeYp δ) (edgeY σ δ) (edgeNp σ δ) (edgeNE σ δ) k
  else
    mordellEdgeCoeff σ (-u0) (-β) (edgeYp δ) (edgeY σ δ) (edgeNp σ δ) (edgeNE σ δ) k

theorem mordellMoment_all_fixed (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w)
    (hs : |β| * w ≤ 1 / 20) (hseg : ∀ x : ℝ, 0 ≤ x → x ≤ w → |u0 + β * x| ≤ 1 / 2) (hδ : 0 < δ) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range (mordellAllN σ u0 δ), mordellAllCoeff σ u0 β δ k * (x : ℂ) ^ k‖ ≤ δ := by
  have h0 := abs_le.mp (hseg 0 le_rfl hw)
  simp only [mul_zero, add_zero] at h0
  have hs' : |β| * w < 1 / 16 := by linarith
  by_cases hc : |u0| ≤ 1 / 4
  · simp only [mordellAllN, mordellAllCoeff, if_pos hc]
    exact mordellMoment_central_fixed σ u0 β w δ hσ hw hc hs hδ
  have hc' : 1 / 4 < |u0| := not_le.mp hc
  by_cases hn : u0 < 0
  · have hlt : u0 < -1 / 4 := by
      rcases abs_cases u0 with ⟨h, _⟩ | ⟨h, _⟩ <;> linarith
    simp only [mordellAllN, mordellAllCoeff, if_neg hc, if_pos hn]
    exact mordellMoment_edge_fixed σ u0 β w δ hσ hw hδ
      (by rw [abs_le]; constructor <;> linarith) (by linarith)
      (fun x hx0 hxw => by have := abs_le.mp (hseg x hx0 hxw); linarith) hs
  · have hgt : 1 / 4 < u0 := by
      rcases abs_cases u0 with ⟨h, _⟩ | ⟨h, _⟩ <;> linarith
    simp only [mordellAllN, mordellAllCoeff, if_neg hc, if_neg hn]
    intro x hx0 hxw
    have := mordellMoment_edge_fixed σ (-u0) (-β) w δ hσ hw hδ
      (by rw [abs_le]; constructor <;> linarith) (by linarith)
      (fun x hx0 hxw => by have := abs_le.mp (hseg x hx0 hxw); linarith)
      (by rwa [abs_neg]) x hx0 hxw
    rwa [show (((-u0 + -β * x : ℝ)) : ℂ) = -(((u0 + β * x : ℝ)) : ℂ) by push_cast; ring,
      mordellMomentC_neg] at this

end ThreeTen
end DirichletDivisor
