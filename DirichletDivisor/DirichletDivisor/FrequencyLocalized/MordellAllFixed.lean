module

public import DirichletDivisor.FrequencyLocalized.MordellEdgeFixed
public import DirichletDivisor.FrequencyLocalized.MordellCentralCheb
public import DirichletDivisor.FrequencyLocalized.MordellEdgeDyadicFixed
public import DirichletDivisor.FrequencyLocalized.MordellEdgeCuts
public import DirichletDivisor.FrequencyLocalized.EdgeSelCheb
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

/-- The window `(u0, β, w)` lies in the central cell or in one pole/dyadic cell at its edge. -/
def EdgeCell (σ u0 β w : ℝ) : Prop := EdgeCellL σ u0 (|β| * w)

/-- Degree on the left edge (`s0 = u0 + 1/2`). -/
noncomputable def edgeSelN (σ u0 δ : ℝ) : ℕ :=
  if σ ≤ 1 / 2 then
    (if u0 + 1 / 2 ≤ edgeA σ then poleSelN σ δ else edgeCn (u0 + 1 / 2) δ)
  else if u0 + 1 / 2 ≤ edgeA σ then 2 * poleM σ δ else edgeNDy (u0 + 1 / 2) δ

/-- Coefficients on the left edge: pole-cell polynomial near the pole, dyadic one otherwise. -/
noncomputable def edgeSelCoeff (σ u0 β δ : ℝ) (k : ℕ) : ℂ :=
  if σ ≤ 1 / 2 then
    (if u0 + 1 / 2 ≤ edgeA σ then poleSelCoeff σ u0 β δ k else dyadSelCoeff σ u0 β δ k)
  else if u0 + 1 / 2 ≤ edgeA σ then
    mordellEdgeCoeffD σ u0 β (edgeYp δ) 0 (edgeNp σ δ) (2 * poleM σ δ) k
  else
    mordellEdgeCoeffD σ u0 β (edgeYp δ) (u0 + 1 / 2) (edgeNp σ δ) (edgeNDy (u0 + 1 / 2) δ) k

/-- Central degree: the polylog Chebyshev window for `σ ≤ 1/2`, the Riemann-sum window otherwise. -/
noncomputable def centralSelN (σ δ : ℝ) : ℕ := if σ ≤ 1 / 2 then chebN δ else centralN δ

/-- Degree of the explicit polynomial for the window starting at `u0`. -/
noncomputable def mordellAllN (σ u0 δ : ℝ) : ℕ :=
  if |u0| ≤ 1 / 4 then centralSelN σ δ else if u0 < 0 then edgeSelN σ u0 δ else edgeSelN σ (-u0) δ

/-- Explicit coefficients (the right edge uses the mirrored data `(-u0, -β)`). -/
noncomputable def mordellAllCoeff (σ u0 β δ : ℝ) (k : ℕ) : ℂ :=
  if |u0| ≤ 1 / 4 then
    (if σ ≤ 1 / 2 then chebCentralAll (σ / 2) u0 β δ k
      else mordellCentralCoeff σ (centralY δ) (centralNr σ u0 δ) u0 β k)
  else if u0 < 0 then
    edgeSelCoeff σ u0 β δ k
  else
    edgeSelCoeff σ (-u0) (-β) δ k

theorem edgeSel_fixed (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w) (hδ : 0 < δ)
    (hu1 : |u0 + 1 / 2| ≤ 1 / 4) (hu0 : 0 ≤ 2 * u0 + 1) (hs : |β| * w ≤ 1 / 20)
    (hcell : CellL σ (u0 + 1 / 2) (|β| * w)) (hseg : -(1 / 2) ≤ u0 + β * w) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range (edgeSelN σ u0 δ), edgeSelCoeff σ u0 β δ k * (x : ℂ) ^ k‖ ≤ δ := by
  have hA : 0 < edgeA σ := by unfold edgeA; have := Real.sqrt_pos.2 hσ; positivity
  have hs0 : 0 ≤ u0 + 1 / 2 := by linarith
  unfold edgeSelN edgeSelCoeff
  by_cases hσ2 : σ ≤ 1 / 2
  · simp only [if_pos hσ2]
    by_cases hp : u0 + 1 / 2 ≤ edgeA σ
    · simp only [if_pos hp]
      have hℓ : u0 + 1 / 2 + |β| * w ≤ poleT σ := by
        rcases hcell with ⟨_, h2⟩ | ⟨h1, _⟩
        · exact h2
        · exact absurd hp (not_le.2 h1)
      exact poleSel_fixed σ u0 β w δ hσ hσ2 hδ hw hs0 (by linarith) hℓ
    · simp only [if_neg hp]
      have hc : 0 < u0 + 1 / 2 := by linarith [not_le.1 hp]
      have hcc : |β| * w ≤ (u0 + 1 / 2) / 4 := by
        rcases hcell with ⟨h1, _⟩ | ⟨_, h2⟩
        · exact absurd h1 hp
        · exact h2
      have hσc : σ ≤ 256 * (u0 + 1 / 2) ^ 2 := by
        have h1 := not_le.1 hp
        unfold edgeA at h1
        have h2 := Real.sq_sqrt hσ.le
        nlinarith [Real.sqrt_nonneg σ]
      exact dyadSel_fixed σ u0 β w δ hσ hσ2 hδ hw hc (by linarith [(abs_le.1 hu1).2]) hs hcc hσc
  simp only [if_neg hσ2]
  by_cases hp : u0 + 1 / 2 ≤ edgeA σ
  · simp only [if_pos hp]
    have hc : |u0 + 1 / 2| + |β| * w ≤ Real.sqrt σ / 8 := by
      rw [abs_of_nonneg hs0]
      rcases hcell with ⟨_, h2⟩ | ⟨h1, _⟩
      · unfold edgeA at h2; linarith
      · linarith
    exact mordellMoment_edge_pole_fixed σ u0 β w δ hσ hw hδ hu1 hs hc
  · simp only [if_neg hp]
    have hc : 0 < u0 + 1 / 2 := by linarith [not_le.1 hp]
    have hcc : |β| * w ≤ (u0 + 1 / 2) / 4 := by
      rcases hcell with ⟨h1, _⟩ | ⟨_, h2⟩
      · exact absurd h1 hp
      · exact h2
    exact mordellMoment_edge_dyadic_fixed σ u0 β w δ hσ hw hδ hu1 hc hs hcc

theorem mordellMoment_all_fixed (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w)
    (hs : |β| * w ≤ 1 / 20) (hseg : ∀ x : ℝ, 0 ≤ x → x ≤ w → |u0 + β * x| ≤ 1 / 2) (hδ : 0 < δ)
    (hcell : EdgeCell σ u0 β w) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range (mordellAllN σ u0 δ), mordellAllCoeff σ u0 β δ k * (x : ℂ) ^ k‖ ≤ δ := by
  have h0 := abs_le.mp (hseg 0 le_rfl hw)
  simp only [mul_zero, add_zero] at h0
  have hs' : |β| * w < 1 / 16 := by linarith
  by_cases hc : |u0| ≤ 1 / 4
  · simp only [mordellAllN, mordellAllCoeff, if_pos hc, centralSelN]
    by_cases hs2 : σ ≤ 1 / 2
    · simp only [if_pos hs2]
      have := mordellMoment_chebCentralAll (σ / 2) u0 β w δ hδ (by linarith) (by linarith) hc hw hs
      rwa [show 2 * (σ / 2) = σ by ring] at this
    · simp only [if_neg hs2]
      exact mordellMoment_central_fixed σ u0 β w δ hσ hw hc hs hδ
  have hc' : 1 / 4 < |u0| := not_le.mp hc
  unfold EdgeCell at hcell
  by_cases hn : u0 < 0
  · have hlt : u0 < -1 / 4 := by
      rcases abs_cases u0 with ⟨h, _⟩ | ⟨h, _⟩ <;> linarith
    simp only [mordellAllN, mordellAllCoeff, if_neg hc, if_pos hn]
    have hcl : CellL σ (u0 + 1 / 2) (|β| * w) := by
      rcases hcell with h | ⟨_, h⟩ | ⟨h1, _⟩
      · exact absurd h hc
      · exact h
      · linarith
    exact edgeSel_fixed σ u0 β w δ hσ hw hδ (by rw [abs_le]; constructor <;> linarith) (by linarith) hs hcl
      (by have := (abs_le.1 (hseg w hw le_rfl)).1; linarith)
  · have hgt : 1 / 4 < u0 := by
      rcases abs_cases u0 with ⟨h, _⟩ | ⟨h, _⟩ <;> linarith
    simp only [mordellAllN, mordellAllCoeff, if_neg hc, if_neg hn]
    have hcl : CellL σ (-u0 + 1 / 2) (|-β| * w) := by
      rw [abs_neg]
      rcases hcell with h | ⟨h1, _⟩ | ⟨_, h⟩
      · exact absurd h hc
      · linarith
      · exact h
    intro x hx0 hxw
    have := edgeSel_fixed σ (-u0) (-β) w δ hσ hw hδ (by rw [abs_le]; constructor <;> linarith)
      (by linarith) (by rwa [abs_neg]) hcl
      (by have := (abs_le.1 (hseg w hw le_rfl)).2; linarith) x hx0 hxw
    rwa [show (((-u0 + -β * x : ℝ)) : ℂ) = -(((u0 + β * x : ℝ)) : ℂ) by push_cast; ring,
      mordellMomentC_neg] at this

/-- Explicit kernel coefficients: `mordellK τ = conj (θ · M₀(2τ, ·))`. -/
noncomputable def mordellKCoeff (τ u0 β δ : ℝ) (k : ℕ) : ℂ :=
  (starRingEnd ℂ) (mordellTheta * mordellAllCoeff (2 * τ) u0 β δ k)

theorem mordellK_all_fixed (τ u0 β w δ : ℝ) (hτ : 0 < τ) (hw : 0 ≤ w)
    (hs : |β| * w ≤ 1 / 20) (hseg : ∀ x : ℝ, 0 ≤ x → x ≤ w → |u0 + β * x| ≤ 1 / 2) (hδ : 0 < δ)
    (hcell : EdgeCell (2 * τ) u0 β w) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellK τ (u0 + β * x) -
        ∑ k ∈ range (mordellAllN (2 * τ) u0 δ), mordellKCoeff τ u0 β δ k * (x : ℂ) ^ k‖ ≤ δ := by
  intro x hx0 hxw
  have h1 := mordellMoment_all_fixed (2 * τ) u0 β w δ (by linarith) hw hs hseg hδ hcell x hx0 hxw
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
    (hseg : ∀ x : ℝ, 0 ≤ x → x ≤ w → |(u0 - b) + β * x| ≤ 1 / 2) (hδ : 0 < δ)
    (hcell : EdgeCell (2 * τ) (u0 - b) β w) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellK τ (u0 + β * x) -
        ((-1 : ℂ) ^ b * ∑ k ∈ range (mordellAllN (2 * τ) (u0 - b) δ),
            mordellKCoeff τ (u0 - b) β δ k * (x : ℂ) ^ k +
          ∑ j ∈ range b, (-1 : ℂ) ^ (b - 1 - j) *
            (2 / (Real.sqrt (2 * τ) : ℂ) * unitPhase ((-1 / 8 - ((u0 - b + j) + 1 / 2) ^ 2 / (4 * τ)) +
              (-(2 * β * ((u0 - b + j) + 1 / 2)) / (4 * τ)) * x + (-(β ^ 2) / (4 * τ)) * x ^ 2)))‖
        ≤ δ := by
  intro x hx0 hxw
  have h1 := mordellK_all_fixed τ (u0 - b) β w δ hτ hw hs hseg hδ hcell x hx0 hxw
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
