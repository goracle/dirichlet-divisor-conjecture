module

public import DirichletDivisor.FrequencyLocalized.QuadSumFTheta
public import DirichletDivisor.FrequencyLocalized.ThetaNormalize

@[expose] public section

set_option linter.style.whitespace false

/-!
# WP1 (middle modes): bookkeeping for the iterated reciprocity step (4.13)-(4.16)

* `iter_telescope`: if `S l = c l * S (l+1) + r l` for `l < L`, then
  `S 0 = (∏_{l<L} c l) * S L + ∑_{l<L} (∏_{j<l} c j) * r l`.  With `c l` the Gaussian prefactors
  `D_l e(-α_{1,l}x - α_{2,l}x²)` and `r l` the boundary terms, this is the iteration (4.13)-(4.16).
* `thetaSum_reduction_neg`: the exact reduction step for `τ < 0` (by conjugation), so the
  iteration can alternate signs after normalisation.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- Telescoping of an iterated linear recursion `S l = c l * S (l+1) + r l`. -/
theorem iter_telescope (S c r : ℕ → ℂ) (L : ℕ) (h : ∀ l < L, S l = c l * S (l + 1) + r l) :
    S 0 = (∏ l ∈ range L, c l) * S L + ∑ l ∈ range L, (∏ j ∈ range l, c j) * r l := by
  induction L with
  | zero => simp
  | succ L ih =>
    have ih' := ih (fun l hl => h l (Nat.lt_succ_of_lt hl))
    rw [ih', h L (Nat.lt_succ_self L), prod_range_succ, sum_range_succ]
    ring

theorem thetaSum_conj (m : ℕ) (w t : ℝ) :
    (starRingEnd ℂ) (thetaSum m w t) = thetaSum m (-w) (-t) := (thetaSum_neg m w t).symm

/-- **Exact reduction for `τ < 0`.**  `K` is a Mordell kernel for the positive parameter `-τ`. -/
theorem thetaSum_reduction_neg (K : ℝ → ℂ) (τ : ℝ) (hτ : τ < 0)
    (hD1 : MordellDiff1 K (-τ)) (hD2 : MordellDiff2 K (-τ)) (z : ℝ) (m n : ℕ) :
    thetaSum n z τ =
      (starRingEnd ℂ) (thetaPrefactor (-z) (-τ)) * thetaSum m (-z / (2 * τ)) (-1 / (4 * τ)) +
        (starRingEnd ℂ) (thetaBoundary K (-z) (-τ) m n - thetaBoundary K (-z) (-τ) 0 0) := by
  have h := thetaSum_reduction K (-τ) (by linarith) hD1 hD2 (-z) m n
  have e : thetaSum n z τ = (starRingEnd ℂ) (thetaSum n (-z) (-τ)) := by
    rw [thetaSum_neg, Complex.conj_conj]
  rw [e, h, map_add, map_mul, thetaSum_conj]
  congr 2
  · congr 1
    · congr 1
      field_simp
    · congr 1
      field_simp

/-- Shift of `τ` by `A/2` and of `z` by an integer `J`: the exact normalisation, affine in `x`. -/
theorem thetaSum_affine_shift (n : ℕ) (z0 α τ x : ℝ) (A J : ℤ) :
    thetaSum n (z0 + α * x) τ =
      thetaSum n ((z0 + (A : ℝ) / 2 + (J : ℝ)) + α * x) (τ - (A : ℝ) / 2) := by
  have h1 := thetaSum_add_half_int n (z0 + α * x) (τ - (A : ℝ) / 2) A
  rw [show τ - (A : ℝ) / 2 + (A : ℝ) / 2 = τ by ring] at h1
  have h2 := thetaSum_add_int_left n (z0 + α * x + (A : ℝ) / 2) (τ - (A : ℝ) / 2) J
  rw [h1, ← h2]
  congr 1
  ring

/-- **One level of the iteration (4.13)-(4.14), with `x` symbolic, on a fixed normalisation branch.**
With `τ' = τ - A/2 > 0` and `z0' = z0 + A/2 + J`:
`thetaSum n (z0 + αx) τ = D e(-α₁x) e(-α₂x²) thetaSum m (z1 + α₁'x) τ1 + boundary`,
where `D = e(1/8 - z0'²/(4τ'))/√(2τ')`, `α₁ = z0'α/(2τ')`, `α₂ = α²/(4τ')`,
`z1 = z0'/(2τ')`, slope `α/(2τ')`, `τ1 = -1/(4τ')`. -/
theorem recipLevel (K : ℝ → ℂ) (τ : ℝ) (A J : ℤ) (hτ : 0 < τ - (A : ℝ) / 2)
    (hD1 : MordellDiff1 K (τ - (A : ℝ) / 2)) (hD2 : MordellDiff2 K (τ - (A : ℝ) / 2))
    (z0 α x : ℝ) (m n : ℕ) :
    thetaSum n (z0 + α * x) τ =
      (unitPhase (1 / 8 - (z0 + (A : ℝ) / 2 + (J : ℝ)) ^ 2 / (4 * (τ - (A : ℝ) / 2))) *
          unitPhase (-((z0 + (A : ℝ) / 2 + (J : ℝ)) * α / (2 * (τ - (A : ℝ) / 2))) * x) *
          unitPhase (-(α ^ 2 / (4 * (τ - (A : ℝ) / 2))) * x ^ 2) /
          (Real.sqrt (2 * (τ - (A : ℝ) / 2)) : ℂ)) *
        thetaSum m ((z0 + (A : ℝ) / 2 + (J : ℝ)) / (2 * (τ - (A : ℝ) / 2)) +
            (α / (2 * (τ - (A : ℝ) / 2))) * x) (-1 / (4 * (τ - (A : ℝ) / 2))) +
      (thetaBoundary K ((z0 + (A : ℝ) / 2 + (J : ℝ)) + α * x) (τ - (A : ℝ) / 2) m n -
        thetaBoundary K ((z0 + (A : ℝ) / 2 + (J : ℝ)) + α * x) (τ - (A : ℝ) / 2) 0 0) := by
  rw [thetaSum_affine_shift n z0 α τ x A J,
    thetaSum_affine_reduction K _ hτ hD1 hD2 _ α x m n,
    thetaPrefactor_affine _ α x _ hτ.ne']
  congr 3
  field_simp

/-! ### The iteration -/

/-- Normalisation data of one level: shift `τ` by `A/2`, shift `z` by the integer `J`. -/
structure RecipLevel where
  A : ℤ
  J : ℤ

/-- State `(z, α, τ)` of the sum `thetaSum n (z + α x) τ`. -/
abbrev RecipState := ℝ × ℝ × ℝ

/-- Normalised `z' = z + A/2 + J` and `τ' = τ - A/2`. -/
noncomputable def RecipLevel.z' (d : RecipLevel) (s : RecipState) : ℝ := s.1 + (d.A : ℝ) / 2 + (d.J : ℝ)
noncomputable def RecipLevel.τ' (d : RecipLevel) (s : RecipState) : ℝ := s.2.2 - (d.A : ℝ) / 2

/-- The state after one reciprocity step. -/
noncomputable def RecipLevel.next (d : RecipLevel) (s : RecipState) : RecipState :=
  (d.z' s / (2 * d.τ' s), s.2.1 / (2 * d.τ' s), -1 / (4 * d.τ' s))

/-- The `x`-dependent Gaussian prefactor `D e(-α₁x) e(-α₂x²)` of one level. -/
noncomputable def RecipLevel.coeff (d : RecipLevel) (s : RecipState) (x : ℝ) : ℂ :=
  unitPhase (1 / 8 - d.z' s ^ 2 / (4 * d.τ' s)) *
    unitPhase (-(d.z' s * s.2.1 / (2 * d.τ' s)) * x) *
    unitPhase (-(s.2.1 ^ 2 / (4 * d.τ' s)) * x ^ 2) / (Real.sqrt (2 * d.τ' s) : ℂ)

/-- States along a sequence of levels. -/
noncomputable def recipStates (s0 : RecipState) (d : ℕ → RecipLevel) : ℕ → RecipState
  | 0 => s0
  | l + 1 => (d l).next (recipStates s0 d l)

/-- The sum at level `l`: `thetaSum (n l) (z_l + α_l x) τ_l`. -/
noncomputable def recipSum (s0 : RecipState) (d : ℕ → RecipLevel) (n : ℕ → ℕ) (x : ℝ) (l : ℕ) : ℂ :=
  thetaSum (n l) ((recipStates s0 d l).1 + (recipStates s0 d l).2.1 * x) (recipStates s0 d l).2.2

/-- **Iterated reciprocity (4.13)-(4.16), `x` symbolic.**  With kernels `K l` for the positive
normalised parameters `τ'_l`, the top sum equals a product of Gaussian prefactors times the last
sum plus the boundary terms accumulated with the partial products (the `D_l`, `R_l` bookkeeping). -/
theorem recipIter (s0 : RecipState) (d : ℕ → RecipLevel) (n : ℕ → ℕ) (K : ℕ → ℝ → ℂ) (L : ℕ)
    (hτ : ∀ l < L, 0 < (d l).τ' (recipStates s0 d l))
    (hD1 : ∀ l < L, MordellDiff1 (K l) ((d l).τ' (recipStates s0 d l)))
    (hD2 : ∀ l < L, MordellDiff2 (K l) ((d l).τ' (recipStates s0 d l))) (x : ℝ) :
    thetaSum (n 0) (s0.1 + s0.2.1 * x) s0.2.2 =
      (∏ l ∈ range L, (d l).coeff (recipStates s0 d l) x) * recipSum s0 d n x L +
        ∑ l ∈ range L, (∏ j ∈ range l, (d j).coeff (recipStates s0 d j) x) *
          (thetaBoundary (K l) ((d l).z' (recipStates s0 d l) + (recipStates s0 d l).2.1 * x)
              ((d l).τ' (recipStates s0 d l)) (n (l + 1)) (n l) -
            thetaBoundary (K l) ((d l).z' (recipStates s0 d l) + (recipStates s0 d l).2.1 * x)
              ((d l).τ' (recipStates s0 d l)) 0 0) := by
  have h := iter_telescope (recipSum s0 d n x) (fun l => (d l).coeff (recipStates s0 d l) x)
    (fun l => thetaBoundary (K l) ((d l).z' (recipStates s0 d l) + (recipStates s0 d l).2.1 * x)
              ((d l).τ' (recipStates s0 d l)) (n (l + 1)) (n l) -
            thetaBoundary (K l) ((d l).z' (recipStates s0 d l) + (recipStates s0 d l).2.1 * x)
              ((d l).τ' (recipStates s0 d l)) 0 0) L ?_
  · simpa [recipSum, recipStates] using h
  · intro l hl
    have := recipLevel (K l) (recipStates s0 d l).2.2 (d l).A (d l).J (hτ l hl) (hD1 l hl) (hD2 l hl)
      (recipStates s0 d l).1 (recipStates s0 d l).2.1 x (n (l + 1)) (n l)
    simpa [recipSum, recipStates, RecipLevel.next, RecipLevel.coeff, RecipLevel.z', RecipLevel.τ',
      add_assoc] using this

end ThreeTen
end DirichletDivisor
