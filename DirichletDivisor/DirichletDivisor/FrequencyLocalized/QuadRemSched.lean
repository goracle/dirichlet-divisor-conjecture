module

public import DirichletDivisor.FrequencyLocalized.QuadRemKTerm
public import DirichletDivisor.FrequencyLocalized.ThetaPhase1Wrapper

@[expose] public section

set_option linter.style.whitespace false

/-!
# The shape of `schedRem` (WP4 assembly)

* `coeff2` is a real amplitude times a quadratic unit phase in `x`; so is any finite product.
* `bd2` (with the exact kernel `mordellK |τ'|`) is a sum of two kernel terms with *linear* phases.
Hence every summand of `schedRem` is a finite sum of `KTerm`s.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- A real amplitude times a quadratic unit phase. -/
def QAmp (f : ℝ → ℂ) : Prop := ∃ (lam a0 a1 a2 : ℝ), ∀ x, f x = (lam : ℂ) * unitPhase (a0 + a1 * x + a2 * x ^ 2)

theorem QAmp.one : QAmp (fun _ => 1) := ⟨1, 0, 0, 0, fun x => by simp [unitPhase]⟩

theorem QAmp.mul {f g : ℝ → ℂ} (hf : QAmp f) (hg : QAmp g) : QAmp (fun x => f x * g x) := by
  obtain ⟨l1, a0, a1, a2, h1⟩ := hf
  obtain ⟨l2, b0, b1, b2, h2⟩ := hg
  refine ⟨l1 * l2, a0 + b0, a1 + b1, a2 + b2, fun x => ?_⟩
  beta_reduce
  rw [h1 x, h2 x, show a0 + b0 + (a1 + b1) * x + (a2 + b2) * x ^ 2 =
    (a0 + a1 * x + a2 * x ^ 2) + (b0 + b1 * x + b2 * x ^ 2) by ring,
    unitPhase_add (a0 + a1 * x + a2 * x ^ 2) (b0 + b1 * x + b2 * x ^ 2)]
  push_cast; ring

theorem coeff2_qamp (d : RecipLevel) (s : RecipState) : QAmp (fun x => d.coeff2 s x) := by
  unfold RecipLevel.coeff2
  by_cases hp : 0 < d.τ' s
  · simp only [if_pos hp]
    have hne : d.τ' s ≠ 0 := hp.ne'
    refine ⟨1 / Real.sqrt (2 * d.τ' s), 1 / 8 - d.z' s ^ 2 / (4 * d.τ' s),
      -(2 * d.z' s * s.2.1) / (4 * d.τ' s), -(s.2.1 ^ 2) / (4 * d.τ' s), fun x => ?_⟩
    beta_reduce
    unfold thetaPrefactor
    rw [show 1 / 8 - (d.z' s + s.2.1 * x) ^ 2 / (4 * d.τ' s) =
      1 / 8 - d.z' s ^ 2 / (4 * d.τ' s) + -(2 * d.z' s * s.2.1) / (4 * d.τ' s) * x +
        -(s.2.1 ^ 2) / (4 * d.τ' s) * x ^ 2 by field_simp; ring]
    push_cast
    ring
  · simp only [if_neg hp]
    have hne : d.τ' s ≠ 0 ∨ d.τ' s = 0 := by tauto
    refine ⟨1 / Real.sqrt (2 * -d.τ' s), -(1 / 8) - d.z' s ^ 2 / (4 * d.τ' s),
      -(2 * d.z' s * s.2.1) / (4 * d.τ' s), -(s.2.1 ^ 2) / (4 * d.τ' s), fun x => ?_⟩
    beta_reduce
    unfold thetaPrefactor
    rw [map_div₀, ← unitPhase_neg_eq_conj, Complex.conj_ofReal]
    rcases hne with hne | h0
    · rw [show -(1 / 8 - (-(d.z' s + s.2.1 * x)) ^ 2 / (4 * -d.τ' s)) =
        -(1 / 8) - d.z' s ^ 2 / (4 * d.τ' s) + -(2 * d.z' s * s.2.1) / (4 * d.τ' s) * x +
          -(s.2.1 ^ 2) / (4 * d.τ' s) * x ^ 2 by field_simp; ring]
      push_cast
      ring
    · simp [h0, unitPhase]

theorem qamp_prod (d : ℕ → RecipLevel) (s : ℕ → RecipState) (l : ℕ) :
    QAmp (fun x => ∏ j ∈ range l, (d j).coeff2 (s j) x) := by
  induction l with
  | zero => simpa using QAmp.one
  | succ l ih =>
    have := ih.mul (coeff2_qamp (d l) (s l))
    simpa [Finset.prod_range_succ] using this

theorem thetaBoundaryR_kterm (τ0 z0 α τ m n : ℝ) :
    KTerm τ0 (fun x => thetaBoundaryR (mordellK τ0) (z0 + α * x) τ m n) := by
  refine ⟨Complex.I / 2, m / 2 + (n - 1 / 2) * (z0 + τ * (n - 1 / 2)), (n - 1 / 2) * α, 0,
    z0 + (2 * n - 1) * τ - m + 1 / 2, α, Or.inl fun x => ?_⟩
  beta_reduce
  unfold thetaBoundaryR
  rw [show m / 2 + (n - 1 / 2) * (z0 + α * x + τ * (n - 1 / 2)) =
      m / 2 + (n - 1 / 2) * (z0 + τ * (n - 1 / 2)) + (n - 1 / 2) * α * x + 0 * x ^ 2 by ring,
    show z0 + α * x + (2 * n - 1) * τ - m + 1 / 2 = z0 + (2 * n - 1) * τ - m + 1 / 2 + α * x by ring]

theorem thetaBoundaryR_conj_kterm (τ0 z0 α τ m n : ℝ) :
    KTerm τ0 (fun x => (starRingEnd ℂ) (thetaBoundaryR (mordellK τ0) (z0 + α * x) τ m n)) := by
  refine ⟨(starRingEnd ℂ) (Complex.I / 2), -(m / 2 + (n - 1 / 2) * (z0 + τ * (n - 1 / 2))),
    -((n - 1 / 2) * α), 0, z0 + (2 * n - 1) * τ - m + 1 / 2, α, Or.inr fun x => ?_⟩
  beta_reduce
  unfold thetaBoundaryR
  rw [map_mul, map_mul, ← unitPhase_neg_eq_conj]
  rw [show -(m / 2 + (n - 1 / 2) * (z0 + α * x + τ * (n - 1 / 2))) =
      -(m / 2 + (n - 1 / 2) * (z0 + τ * (n - 1 / 2))) + -((n - 1 / 2) * α) * x + 0 * x ^ 2 by ring,
    show z0 + α * x + (2 * n - 1) * τ - m + 1 / 2 = z0 + (2 * n - 1) * τ - m + 1 / 2 + α * x by ring]

theorem bd2_kterms (d : RecipLevel) (s : RecipState) (m n : ℕ) (hτ : d.τ' s ≠ 0) :
    ∃ f1 f2 : ℝ → ℂ, KTerm |d.τ' s| f1 ∧ KTerm |d.τ' s| f2 ∧
      ∀ x, d.bd2 (mordellK |d.τ' s|) s x m n = f1 x + f2 x := by
  by_cases hp : 0 < d.τ' s
  · rw [abs_of_pos hp]
    refine ⟨_, _, thetaBoundaryR_kterm (d.τ' s) (d.z' s) s.2.1 (d.τ' s) m n,
      (thetaBoundaryR_kterm (d.τ' s) (d.z' s) s.2.1 (d.τ' s) 0 0).neg, fun x => ?_⟩
    unfold RecipLevel.bd2 thetaBoundary
    rw [if_pos hp]
    simp [sub_eq_add_neg]
  · have hn : d.τ' s < 0 := lt_of_le_of_ne (not_lt.1 hp) hτ
    rw [abs_of_neg hn]
    refine ⟨_, _, thetaBoundaryR_conj_kterm (-d.τ' s) (-d.z' s) (-s.2.1) (-d.τ' s) m n,
      (thetaBoundaryR_conj_kterm (-d.τ' s) (-d.z' s) (-s.2.1) (-d.τ' s) 0 0).neg, fun x => ?_⟩
    unfold RecipLevel.bd2 thetaBoundary
    rw [if_neg hp, map_sub, sub_eq_add_neg]
    have hz : -(d.z' s + s.2.1 * x) = -d.z' s + -s.2.1 * x := by ring
    rw [hz]
    simp

end ThreeTen
end DirichletDivisor
