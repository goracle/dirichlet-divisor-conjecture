module

public import DirichletDivisor.FrequencyLocalized.QuadKLevelAuto
public import DirichletDivisor.FrequencyLocalized.QuadRemSched

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit data of the scheduled remainder `schedRem`
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Explicit data `(λ, a0, a1, a2)` of one coefficient factor `λ · e(a0 + a1 x + a2 x²)`. -/
noncomputable def coeffQ (d : RecipLevel) (s : RecipState) : ℝ × ℝ × ℝ × ℝ :=
  if 0 < d.τ' s then
    (1 / Real.sqrt (2 * d.τ' s), 1 / 8 - d.z' s ^ 2 / (4 * d.τ' s),
      -(2 * d.z' s * s.2.1) / (4 * d.τ' s), -(s.2.1 ^ 2) / (4 * d.τ' s))
  else
    (1 / Real.sqrt (2 * -d.τ' s), -(1 / 8) - d.z' s ^ 2 / (4 * d.τ' s),
      -(2 * d.z' s * s.2.1) / (4 * d.τ' s), -(s.2.1 ^ 2) / (4 * d.τ' s))

theorem coeff2_explicit (d : RecipLevel) (s : RecipState) (x : ℝ) :
    d.coeff2 s x = ((coeffQ d s).1 : ℂ) * unitPhase ((coeffQ d s).2.1 + (coeffQ d s).2.2.1 * x +
      (coeffQ d s).2.2.2 * x ^ 2) := by
  unfold RecipLevel.coeff2 coeffQ
  by_cases hp : 0 < d.τ' s
  · simp only [if_pos hp]
    have hne : d.τ' s ≠ 0 := hp.ne'
    unfold thetaPrefactor
    rw [show 1 / 8 - (d.z' s + s.2.1 * x) ^ 2 / (4 * d.τ' s) =
      1 / 8 - d.z' s ^ 2 / (4 * d.τ' s) + -(2 * d.z' s * s.2.1) / (4 * d.τ' s) * x +
        -(s.2.1 ^ 2) / (4 * d.τ' s) * x ^ 2 by field_simp; ring]
    push_cast
    ring
  · simp only [if_neg hp]
    have hne : d.τ' s ≠ 0 ∨ d.τ' s = 0 := by tauto
    unfold thetaPrefactor
    rw [map_div₀, ← unitPhase_neg_eq_conj, Complex.conj_ofReal]
    rcases hne with hne | h0
    · rw [show -(1 / 8 - (-(d.z' s + s.2.1 * x)) ^ 2 / (4 * -d.τ' s)) =
        -(1 / 8) - d.z' s ^ 2 / (4 * d.τ' s) + -(2 * d.z' s * s.2.1) / (4 * d.τ' s) * x +
          -(s.2.1 ^ 2) / (4 * d.τ' s) * x ^ 2 by field_simp; ring]
      push_cast
      ring
    · simp [h0, unitPhase]


/-- Explicit kernel-term data: `γ · e(b0 + b1 x + b2 x²) · K(u0 + βx)` (or the conjugate kernel). -/
structure KTd where
  cj : Bool
  γ : ℂ
  b0 : ℝ
  b1 : ℝ
  b2 : ℝ
  u0 : ℝ
  β : ℝ

noncomputable def KTd.eval (τ : ℝ) (t : KTd) (x : ℝ) : ℂ :=
  t.γ * unitPhase (t.b0 + t.b1 * x + t.b2 * x ^ 2) *
    (if t.cj then (starRingEnd ℂ) (mordellK τ (t.u0 + t.β * x)) else mordellK τ (t.u0 + t.β * x))

def KTd.scale (c : ℂ) (t : KTd) : KTd := { t with γ := c * t.γ }

/-- Multiply by a quadratic amplitude `lam · e(a0 + a1 x + a2 x²)`. -/
def KTd.mulPhase (lam : ℂ) (a0 a1 a2 : ℝ) (t : KTd) : KTd :=
  { t with γ := lam * t.γ, b0 := a0 + t.b0, b1 := a1 + t.b1, b2 := a2 + t.b2 }

theorem KTd.eval_scale (τ : ℝ) (c : ℂ) (t : KTd) (x : ℝ) :
    (t.scale c).eval τ x = c * t.eval τ x := by
  unfold KTd.scale KTd.eval
  simp only
  ring

theorem KTd.eval_mulPhase (τ : ℝ) (lam : ℂ) (a0 a1 a2 : ℝ) (t : KTd) (x : ℝ) :
    (t.mulPhase lam a0 a1 a2).eval τ x =
      lam * unitPhase (a0 + a1 * x + a2 * x ^ 2) * t.eval τ x := by
  unfold KTd.mulPhase KTd.eval
  simp only
  rw [show a0 + t.b0 + (a1 + t.b1) * x + (a2 + t.b2) * x ^ 2 =
    (a0 + a1 * x + a2 * x ^ 2) + (t.b0 + t.b1 * x + t.b2 * x ^ 2) by ring, unitPhase_add]
  ring

/-- The boundary term `B(m,n)` at `z + αx`, as explicit kernel data (`τ > 0` branch). -/
noncomputable def btPos (z α τ m n : ℝ) : KTd :=
  ⟨false, Complex.I / 2, m / 2 + (n - 1 / 2) * (z + τ * (n - 1 / 2)), (n - 1 / 2) * α, 0,
    z + (2 * n - 1) * τ - m + 1 / 2, α⟩

/-- Its conjugate form (`τ < 0` branch, arguments already negated). -/
noncomputable def btNeg (z α τ m n : ℝ) : KTd :=
  ⟨true, (starRingEnd ℂ) (Complex.I / 2), -(m / 2 + (n - 1 / 2) * (z + τ * (n - 1 / 2))),
    -((n - 1 / 2) * α), 0, z + (2 * n - 1) * τ - m + 1 / 2, α⟩

theorem btPos_eval (τ0 z α τ m n x : ℝ) :
    (btPos z α τ m n).eval τ0 x = thetaBoundaryR (mordellK τ0) (z + α * x) τ m n := by
  unfold btPos KTd.eval thetaBoundaryR
  simp only [Bool.false_eq_true, if_false]
  rw [show m / 2 + (n - 1 / 2) * (z + τ * (n - 1 / 2)) + (n - 1 / 2) * α * x + 0 * x ^ 2 =
      m / 2 + (n - 1 / 2) * (z + α * x + τ * (n - 1 / 2)) by ring,
    show z + (2 * n - 1) * τ - m + 1 / 2 + α * x = z + α * x + (2 * n - 1) * τ - m + 1 / 2 by ring]

theorem btNeg_eval (τ0 z α τ m n x : ℝ) :
    (btNeg z α τ m n).eval τ0 x =
      (starRingEnd ℂ) (thetaBoundaryR (mordellK τ0) (z + α * x) τ m n) := by
  unfold btNeg KTd.eval thetaBoundaryR
  simp only [if_true]
  rw [map_mul, map_mul, ← unitPhase_neg_eq_conj]
  rw [show -(m / 2 + (n - 1 / 2) * (z + τ * (n - 1 / 2))) + -((n - 1 / 2) * α) * x + 0 * x ^ 2 =
      -(m / 2 + (n - 1 / 2) * (z + α * x + τ * (n - 1 / 2))) by ring,
    show z + (2 * n - 1) * τ - m + 1 / 2 + α * x = z + α * x + (2 * n - 1) * τ - m + 1 / 2 by ring]

/-- The first boundary term of level `d` at state `s`. -/
noncomputable def lvKT1 (d : RecipLevel) (s : RecipState) (m n : ℕ) : KTd :=
  if 0 < d.τ' s then btPos (d.z' s) s.2.1 (d.τ' s) m n
  else btNeg (-d.z' s) (-s.2.1) (-d.τ' s) m n

/-- The second (subtracted) boundary term. -/
noncomputable def lvKT2 (d : RecipLevel) (s : RecipState) : KTd :=
  KTd.scale (-1) (lvKT1 d s 0 0)

theorem bd2_explicit (d : RecipLevel) (s : RecipState) (m n : ℕ) (x : ℝ) :
    d.bd2 (mordellK |d.τ' s|) s x m n =
      (lvKT1 d s m n).eval |d.τ' s| x + (lvKT2 d s).eval |d.τ' s| x := by
  unfold lvKT2
  rw [KTd.eval_scale]
  unfold lvKT1 RecipLevel.bd2
  by_cases hp : 0 < d.τ' s
  · simp only [if_pos hp, btPos_eval, thetaBoundary]
    rw [abs_of_pos hp]
    simp [sub_eq_add_neg]
  · simp only [if_neg hp, btNeg_eval, thetaBoundary]
    have hz : -(d.z' s + s.2.1 * x) = -d.z' s + -s.2.1 * x := by ring
    rw [hz]
    by_cases h0 : d.τ' s = 0
    · simp [h0, sub_eq_add_neg]
    · have hn : d.τ' s < 0 := lt_of_le_of_ne (not_lt.1 hp) h0
      rw [abs_of_neg hn, map_sub]
      simp [sub_eq_add_neg]

end ThreeTen
end DirichletDivisor
