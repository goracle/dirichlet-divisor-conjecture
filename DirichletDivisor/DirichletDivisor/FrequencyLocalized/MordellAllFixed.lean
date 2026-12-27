module

public import DirichletDivisor.FrequencyLocalized.MordellEdgeFixed
public import DirichletDivisor.FrequencyLocalized.MordellKernelPoly
public import DirichletDivisor.FrequencyLocalized.MordellKernelIntegerShift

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

/-- Explicit kernel coefficients: `mordellK τ = conj (θ · M₀(2τ, ·))`. -/
noncomputable def mordellKCoeff (τ u0 β δ : ℝ) (k : ℕ) : ℂ :=
  (starRingEnd ℂ) (mordellTheta * mordellAllCoeff (2 * τ) u0 β δ k)

theorem mordellK_all_fixed (τ u0 β w δ : ℝ) (hτ : 0 < τ) (hw : 0 ≤ w)
    (hs : |β| * w ≤ 1 / 20) (hseg : ∀ x : ℝ, 0 ≤ x → x ≤ w → |u0 + β * x| ≤ 1 / 2) (hδ : 0 < δ) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellK τ (u0 + β * x) -
        ∑ k ∈ range (mordellAllN (2 * τ) u0 δ), mordellKCoeff τ u0 β δ k * (x : ℂ) ^ k‖ ≤ δ := by
  intro x hx0 hxw
  have h1 := mordellMoment_all_fixed (2 * τ) u0 β w δ (by linarith) hw hs hseg hδ x hx0 hxw
  have hM := mordellMomentC_eq_conj_K τ (u0 + β * x)
  have hK : mordellK τ (u0 + β * x) = (starRingEnd ℂ) (mordellTheta *
      mordellMomentC (2 * τ) (((u0 + β * x : ℝ)) : ℂ)) := by
    have h2 : mordellTheta * mordellMomentC (2 * τ) (((u0 + β * x : ℝ)) : ℂ) =
        (starRingEnd ℂ) (mordellK τ (u0 + β * x)) := by
      have : mordellTheta * (starRingEnd ℂ) mordellTheta = 1 := by
        rw [Complex.mul_conj, Complex.normSq_eq_norm_sq, norm_mordellTheta_one]; simp
      rw [hM, ← mul_assoc, this, one_mul]
    rw [h2, Complex.conj_conj]
  rw [hK]
  have hsum : ∑ k ∈ range (mordellAllN (2 * τ) u0 δ), mordellKCoeff τ u0 β δ k * (x : ℂ) ^ k =
      (starRingEnd ℂ) (mordellTheta * ∑ k ∈ range (mordellAllN (2 * τ) u0 δ),
        mordellAllCoeff (2 * τ) u0 β δ k * (x : ℂ) ^ k) := by
    rw [Finset.mul_sum, map_sum]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    simp only [mordellKCoeff, map_mul, map_pow, Complex.conj_ofReal]
    ring
  rw [hsum, ← map_sub, Complex.norm_conj, ← mul_sub, norm_mul, norm_mordellTheta_one, one_mul]
  exact h1

/-- The unit-step Gaussian term as an explicit quadratic phase in `x`:
`mordellKShiftGaussian τ (v + β x) = γ · e^{2πi(a0 + a1 x + a2 x²)}` (as `unitPhase`). -/
theorem mordellKShiftGaussian_qphase (τ v β x : ℝ) :
    mordellKShiftGaussian τ (v + β * x) =
      2 / (Real.sqrt (2 * τ) : ℂ) * unitPhase ((-1 / 8 - (v + 1 / 2) ^ 2 / (4 * τ)) +
        (-(2 * β * (v + 1 / 2)) / (4 * τ)) * x + (-(β ^ 2) / (4 * τ)) * x ^ 2) := by
  unfold mordellKShiftGaussian
  congr 2
  ring

/-- **Window cutting with explicit data.** For `u0 + β x` within `1/2` of the integer `b`
(`x ∈ [0,w]`), the kernel equals `(-1)^b · P(x) + Σ_{j<b} ± (explicit quadratic phase)` up to `δ`,
where `P` is the explicit polynomial of `mordellK_all_fixed` at `u0 - b`. -/
theorem mordellK_window_explicit (τ u0 β w δ : ℝ) (b : ℕ) (hτ : 0 < τ) (hw : 0 ≤ w)
    (hs : |β| * w ≤ 1 / 20)
    (hseg : ∀ x : ℝ, 0 ≤ x → x ≤ w → |(u0 - b) + β * x| ≤ 1 / 2) (hδ : 0 < δ) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellK τ (u0 + β * x) -
        ((-1 : ℂ) ^ b * ∑ k ∈ range (mordellAllN (2 * τ) (u0 - b) δ),
            mordellKCoeff τ (u0 - b) β δ k * (x : ℂ) ^ k +
          ∑ j ∈ range b, (-1 : ℂ) ^ (b - 1 - j) *
            (2 / (Real.sqrt (2 * τ) : ℂ) * unitPhase ((-1 / 8 - ((u0 - b + j) + 1 / 2) ^ 2 / (4 * τ)) +
              (-(2 * β * ((u0 - b + j) + 1 / 2)) / (4 * τ)) * x + (-(β ^ 2) / (4 * τ)) * x ^ 2)))‖
        ≤ δ := by
  intro x hx0 hxw
  have h1 := mordellK_all_fixed τ (u0 - b) β w δ hτ hw hs hseg hδ x hx0 hxw
  have h2 := mordellK_integerShift τ ((u0 - b) + β * x) hτ b
  have e : u0 + β * x = (u0 - b) + β * x + (b : ℝ) := by ring
  rw [e, h2]
  have hg : ∀ j : ℕ, mordellKShiftGaussian τ ((u0 - b) + β * x + j) =
      2 / (Real.sqrt (2 * τ) : ℂ) * unitPhase ((-1 / 8 - ((u0 - b + j) + 1 / 2) ^ 2 / (4 * τ)) +
        (-(2 * β * ((u0 - b + j) + 1 / 2)) / (4 * τ)) * x + (-(β ^ 2) / (4 * τ)) * x ^ 2) := by
    intro j
    rw [show (u0 - b) + β * x + (j : ℝ) = (u0 - b + j) + β * x by ring]
    exact mordellKShiftGaussian_qphase τ _ β x
  simp only [hg]
  rw [show ∀ A B C : ℂ, (-1 : ℂ) ^ b * A + C - ((-1 : ℂ) ^ b * B + C) = (-1 : ℂ) ^ b * (A - B) by
    intros; ring, norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
  exact h1

end ThreeTen
end DirichletDivisor
