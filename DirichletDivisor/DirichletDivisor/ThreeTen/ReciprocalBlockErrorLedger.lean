module

public import Mathlib
public import DirichletDivisor.ThreeTen.ReciprocalMomentTable
public import DirichletDivisor.ThreeTen.ReciprocalBlockParameters
public import DirichletDivisor.ThreeTen.ReciprocalShellApproximation
public import DirichletDivisor.ThreeTen.ReciprocalTaylorTail

set_option linter.style.whitespace false

@[expose] public section

/-!
# Aggregate block-error ledger for the reciprocal Taylor/table approximation

This module turns the pointwise estimate
`reciprocalBalancedShell_weightedTaylor_error_J7` into

1. a per-sample estimate for the exact summand `(B+k) e(hN/(B+k))`
   against the Taylor/table summand,
2. a block estimate, including a partial final block of length `r ≤ K_X`,
3. a prefix-moment identity (partial block in moment-table form),
4. an aggregate estimate over harmonics `1 ≤ h ≤ H_N` and an arbitrary
   finite family of block samples `(X,B,k)` whose columns `B+k` are
   distinct, and
5. the explicit conclusions `≤ 2(4π+2)Y²/N²` and `≤ 1/N`.

Not proved here: existence of the dyadic shell partition (an admissible
family), the cost of evaluating the moments, and the `h > H_N` tail.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ### Samples -/

/-- The exact reciprocal summand `(B+k) e(hN/(B+k))`. -/
noncomputable def reciprocalExactSample (h N B k : ℕ) : ℂ :=
  (((B : ℝ) + (k : ℝ) : ℝ) : ℂ) *
    unitPhase ((h : ℝ) * (N : ℝ) / ((B : ℝ) + (k : ℝ)))

/-- The Taylor/table summand
`e(hN/B) · P_{h,N,X,B}(k/K_X) · quadraticBlockPhase K_X k q₁ q₂`. -/
noncomputable def reciprocalShellTaylorSample (N X h B k : ℕ) : ℂ :=
  unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
    (reciprocalShellWeightedTaylorPolynomial
      7 (reciprocalShellTaylorOrder N) N X h B).eval
        ((k : ℂ) / (reciprocalBlockLength N X : ℂ)) *
      quadraticBlockPhase (reciprocalBlockLength N X) k
        (reciprocalShellLinearKey h N X B)
        (reciprocalShellQuadraticKey h N X B)

/-- Exact block of the first `r` columns starting at `B`. -/
noncomputable def reciprocalShellExactBlock (N h B r : ℕ) : ℂ :=
  ∑ k ∈ Finset.range r, reciprocalExactSample h N B k

/-- Taylor/table block of the first `r` columns starting at `B`. -/
noncomputable def reciprocalShellTaylorBlock (N X h B r : ℕ) : ℂ :=
  ∑ k ∈ Finset.range r, reciprocalShellTaylorSample N X h B k

/-- Anchor positivity: on the shell range, `1 ≤ B`. -/
theorem reciprocalShellAnchor_one_le (N X B : ℕ) (hN : 1 ≤ N)
    (hXlower :
      (reciprocalHarmonicCutoff N : ℝ) *
        reciprocalQuarterScale N ≤ (X : ℝ))
    (hXB : X ≤ B) :
    (1 : ℝ) ≤ (B : ℝ) := by
  have hH : (1 : ℝ) ≤ (reciprocalHarmonicCutoff N : ℝ) := by
    have h1 : 1 ≤ reciprocalHarmonicCutoff N := by
      unfold reciprocalHarmonicCutoff
      omega
    exact_mod_cast h1
  have hR := reciprocalQuarterScale_ge_one N hN
  have hXB' : (X : ℝ) ≤ (B : ℝ) := by exact_mod_cast hXB
  nlinarith [mul_nonneg (sub_nonneg.2 hH) (sub_nonneg.2 hR)]

/-- Pointwise transfer: the exact sample minus the Taylor/table sample has
norm at most `(4π+2)/N² · (B+k)`. -/
theorem reciprocalShellSample_error_le (N X h B k : ℕ)
    (hN : 2 ^ 36 ≤ N)
    (hXlower :
      (reciprocalHarmonicCutoff N : ℝ) *
        reciprocalQuarterScale N ≤ (X : ℝ))
    (hXB : X ≤ B)
    (hh : h ≤ reciprocalHarmonicCutoff N)
    (hk : k < reciprocalBlockLength N X) :
    ‖reciprocalExactSample h N B k -
        reciprocalShellTaylorSample N X h B k‖ ≤
      ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ((B : ℝ) + (k : ℝ)) := by
  have hNpos : 0 < N := lt_of_lt_of_le (by norm_num) hN
  have hKpos : 0 < reciprocalBlockLength N X :=
    lt_of_le_of_lt (Nat.zero_le k) hk
  have hKreal : (0 : ℝ) < (reciprocalBlockLength N X : ℝ) := by
    exact_mod_cast hKpos
  have hK0 : (reciprocalBlockLength N X : ℝ) ≠ 0 := hKreal.ne'
  have hB1 := reciprocalShellAnchor_one_le N X B hNpos hXlower hXB
  have hB0 : (B : ℝ) ≠ 0 := by linarith
  have hkR : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
  have hden : 0 < (B : ℝ) + (k : ℝ) := by linarith
  have ht : (B : ℝ) + (reciprocalBlockLength N X : ℝ) *
        ((k : ℝ) / (reciprocalBlockLength N X : ℝ)) =
      (B : ℝ) + (k : ℝ) := by
    field_simp [hK0]
  have hBK : (B : ℝ) + (reciprocalBlockLength N X : ℝ) *
        ((k : ℝ) / (reciprocalBlockLength N X : ℝ)) ≠ 0 := by
    rw [ht]
    exact hden.ne'
  have ht₀ : 0 ≤ (k : ℝ) / (reciprocalBlockLength N X : ℝ) :=
    div_nonneg hkR hKreal.le
  have ht₁ : (k : ℝ) / (reciprocalBlockLength N X : ℝ) ≤ 1 := by
    rw [div_le_one hKreal]
    exact_mod_cast hk.le
  -- exact factorization of the sample
  have hfac := reciprocalSample_factorization_on_block
    (h : ℝ) (N : ℝ) (B : ℝ) (reciprocalBlockLength N X : ℝ)
    ((k : ℝ) / (reciprocalBlockLength N X : ℝ))
    (reciprocalShellLinearKey h N X B)
    (reciprocalShellQuadraticKey h N X B) hB0 hBK
  rw [ht] at hfac
  have hq : quadraticPointPhase ((k : ℝ) / (reciprocalBlockLength N X : ℝ))
        (reciprocalShellLinearKey h N X B)
        (reciprocalShellQuadraticKey h N X B) =
      quadraticBlockPhase (reciprocalBlockLength N X) k
        (reciprocalShellLinearKey h N X B)
        (reciprocalShellQuadraticKey h N X B) := rfl
  rw [hq] at hfac
  have hcast : ((((k : ℝ) / (reciprocalBlockLength N X : ℝ) : ℝ)) : ℂ) =
      (k : ℂ) / (reciprocalBlockLength N X : ℂ) := by
    simp
  -- the residual is the shell residual model
  have e1 : (-(h : ℝ) * (N : ℝ) * (reciprocalBlockLength N X : ℝ) / (B : ℝ) ^ 2
        - (reciprocalShellLinearKey h N X B : ℝ)) =
      reciprocalShellDeltaOne h N X B := by
    unfold reciprocalShellDeltaOne
    ring
  have e2 : ((h : ℝ) * (N : ℝ) * (reciprocalBlockLength N X : ℝ) ^ 2 /
        (B : ℝ) ^ 3 - (reciprocalShellQuadraticKey h N X B : ℝ)) =
      reciprocalShellDeltaTwo h N X B := by
    unfold reciprocalShellDeltaTwo
    ring
  have e3 : (reciprocalBlockLength N X : ℝ) / (B : ℝ) =
      reciprocalShellLambda N X B := by
    unfold reciprocalShellLambda
    ring
  have e4 : (h : ℝ) * (N : ℝ) * (reciprocalBlockLength N X : ℝ) ^ 3 /
        (B : ℝ) ^ 4 = reciprocalShellBeta h N X B := by
    unfold reciprocalShellBeta
    ring
  have hres : reciprocalPhaseResidual (h : ℝ) (N : ℝ) (B : ℝ)
        (reciprocalBlockLength N X : ℝ)
        ((k : ℝ) / (reciprocalBlockLength N X : ℝ))
        (reciprocalShellLinearKey h N X B)
        (reciprocalShellQuadraticKey h N X B) =
      reciprocalShellResidualModel h N X B
        ((k : ℝ) / (reciprocalBlockLength N X : ℝ)) := by
    unfold reciprocalShellResidualModel
    rw [reciprocalPhaseResidual_eq_reciprocalResidualModel
      (h : ℝ) (N : ℝ) (B : ℝ) (reciprocalBlockLength N X : ℝ)
      ((k : ℝ) / (reciprocalBlockLength N X : ℝ))
      (reciprocalShellLinearKey h N X B)
      (reciprocalShellQuadraticKey h N X B) hB0 hBK, e1, e2, e3, e4]
  have henv : reciprocalResidualEnvelope (h : ℝ) (N : ℝ) (B : ℝ)
        (reciprocalBlockLength N X : ℝ)
        (reciprocalShellLinearKey h N X B)
        (reciprocalShellQuadraticKey h N X B)
        ((k : ℝ) / (reciprocalBlockLength N X : ℝ)) =
      (((B : ℝ) + (reciprocalBlockLength N X : ℝ) *
          ((k : ℝ) / (reciprocalBlockLength N X : ℝ)) : ℝ) : ℂ) *
        unitPhase (reciprocalShellResidualModel h N X B
          ((k : ℝ) / (reciprocalBlockLength N X : ℝ))) := by
    unfold reciprocalResidualEnvelope
    rw [hres]
  -- difference = phase * (envelope - polynomial) * quadratic phase
  have hdiff : reciprocalExactSample h N B k -
        reciprocalShellTaylorSample N X h B k =
      unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
        (reciprocalResidualEnvelope (h : ℝ) (N : ℝ) (B : ℝ)
            (reciprocalBlockLength N X : ℝ)
            (reciprocalShellLinearKey h N X B)
            (reciprocalShellQuadraticKey h N X B)
            ((k : ℝ) / (reciprocalBlockLength N X : ℝ)) -
          (reciprocalShellWeightedTaylorPolynomial
            7 (reciprocalShellTaylorOrder N) N X h B).eval
              ((k : ℂ) / (reciprocalBlockLength N X : ℂ))) *
        quadraticBlockPhase (reciprocalBlockLength N X) k
          (reciprocalShellLinearKey h N X B)
          (reciprocalShellQuadraticKey h N X B) := by
    unfold reciprocalExactSample reciprocalShellTaylorSample
    linear_combination hfac
  have hqnorm : ‖quadraticBlockPhase (reciprocalBlockLength N X) k
        (reciprocalShellLinearKey h N X B)
        (reciprocalShellQuadraticKey h N X B)‖ = 1 := by
    unfold quadraticBlockPhase
    exact unitPhase_norm _
  have hJ7 := reciprocalBalancedShell_weightedTaylor_error_J7
    N X h B ((k : ℝ) / (reciprocalBlockLength N X : ℝ))
    hN hXlower hXB hh ht₀ ht₁
  rw [hdiff, norm_mul, norm_mul, unitPhase_norm, hqnorm, one_mul, mul_one,
    henv, ← hcast]
  calc
    _ ≤ ((B : ℝ) + (reciprocalBlockLength N X : ℝ) *
          ((k : ℝ) / (reciprocalBlockLength N X : ℝ))) *
        ((4 * Real.pi + 2) / (N : ℝ) ^ 2) := hJ7
    _ = ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ((B : ℝ) + (k : ℝ)) := by
      rw [ht]
      ring

/-! ### Blocks, including a partial final block -/

/-- Block estimate for a block (or prefix of a block) of length `r ≤ K_X`. -/
theorem reciprocalShellBlock_error_le (N X h B r : ℕ)
    (hN : 2 ^ 36 ≤ N)
    (hXlower :
      (reciprocalHarmonicCutoff N : ℝ) *
        reciprocalQuarterScale N ≤ (X : ℝ))
    (hXB : X ≤ B)
    (hh : h ≤ reciprocalHarmonicCutoff N)
    (hr : r ≤ reciprocalBlockLength N X) :
    ‖reciprocalShellExactBlock N h B r -
        reciprocalShellTaylorBlock N X h B r‖ ≤
      ((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
        ∑ k ∈ Finset.range r, ((B : ℝ) + (k : ℝ)) := by
  unfold reciprocalShellExactBlock reciprocalShellTaylorBlock
  rw [← Finset.sum_sub_distrib]
  calc
    ‖∑ k ∈ Finset.range r,
        (reciprocalExactSample h N B k -
          reciprocalShellTaylorSample N X h B k)‖
        ≤ ∑ k ∈ Finset.range r,
          ‖reciprocalExactSample h N B k -
            reciprocalShellTaylorSample N X h B k‖ := norm_sum_le _ _
    _ ≤ ∑ k ∈ Finset.range r,
          ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ((B : ℝ) + (k : ℝ)) := by
      apply Finset.sum_le_sum
      intro k hk
      exact reciprocalShellSample_error_le N X h B k hN hXlower hXB hh
        (lt_of_lt_of_le (Finset.mem_range.1 hk) hr)
    _ = ((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
        ∑ k ∈ Finset.range r, ((B : ℝ) + (k : ℝ)) := by
      rw [Finset.mul_sum]

/-- The full-block case `r = K_X`, matching the boxed estimate. -/
theorem reciprocalShellFullBlock_error_le (N X h B : ℕ)
    (hN : 2 ^ 36 ≤ N)
    (hXlower :
      (reciprocalHarmonicCutoff N : ℝ) *
        reciprocalQuarterScale N ≤ (X : ℝ))
    (hXB : X ≤ B)
    (hh : h ≤ reciprocalHarmonicCutoff N) :
    ‖reciprocalShellExactBlock N h B (reciprocalBlockLength N X) -
        reciprocalShellTaylorBlock N X h B (reciprocalBlockLength N X)‖ ≤
      ((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
        ∑ k ∈ Finset.range (reciprocalBlockLength N X),
          ((B : ℝ) + (k : ℝ)) :=
  reciprocalShellBlock_error_le N X h B _ hN hXlower hXB hh le_rfl

/-! ### Moment-table form (full and prefix) -/

/-- The prefix moment `∑_{k<r} (k/K)^n e(q₁ k/K + q₂ (k/K)²)`.  For
`r = K` this is `quadraticMoment K n q₁ q₂`. -/
noncomputable def quadraticPrefixMoment (K r n : ℕ) (q₁ q₂ : ℤ) : ℂ :=
  ∑ k ∈ Finset.range r,
    (((k : ℂ) / (K : ℂ)) ^ n) * quadraticBlockPhase K k q₁ q₂

theorem quadraticPrefixMoment_full (K n : ℕ) (q₁ q₂ : ℤ) :
    quadraticPrefixMoment K K n q₁ q₂ = quadraticMoment K n q₁ q₂ := rfl

/-- Full block: reuses `reciprocalWeightedEnvelopeTaylorBlock_eq_tableMomentBlock`. -/
theorem reciprocalShellTaylorBlock_full_eq_table (N X h B : ℕ) :
    reciprocalShellTaylorBlock N X h B (reciprocalBlockLength N X) =
      unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
        tableMomentBlock (reciprocalBlockLength N X)
          (1 + reciprocalShellTaylorOrder N * (7 + 3))
          (reciprocalShellLinearKey h N X B)
          (reciprocalShellQuadraticKey h N X B)
          (reciprocalShellWeightedTaylorPolynomial
            7 (reciprocalShellTaylorOrder N) N X h B).coeff := by
  have hP :
      (∑ k ∈ Finset.range (reciprocalBlockLength N X),
        (reciprocalShellWeightedTaylorPolynomial
          7 (reciprocalShellTaylorOrder N) N X h B).eval
            ((k : ℂ) / (reciprocalBlockLength N X : ℂ)) *
          quadraticBlockPhase (reciprocalBlockLength N X) k
            (reciprocalShellLinearKey h N X B)
            (reciprocalShellQuadraticKey h N X B)) =
        tableMomentBlock (reciprocalBlockLength N X)
          (1 + reciprocalShellTaylorOrder N * (7 + 3))
          (reciprocalShellLinearKey h N X B)
          (reciprocalShellQuadraticKey h N X B)
          (reciprocalShellWeightedTaylorPolynomial
            7 (reciprocalShellTaylorOrder N) N X h B).coeff :=
    reciprocalWeightedEnvelopeTaylorBlock_eq_tableMomentBlock
    7 (reciprocalShellTaylorOrder N) (reciprocalBlockLength N X)
    (B : ℝ) (reciprocalBlockLength N X : ℝ)
    (reciprocalShellDeltaOne h N X B) (reciprocalShellDeltaTwo h N X B)
    (reciprocalShellLambda N X B) (reciprocalShellBeta h N X B)
    (reciprocalShellLinearKey h N X B) (reciprocalShellQuadraticKey h N X B)
  unfold reciprocalShellTaylorBlock reciprocalShellTaylorSample
  calc
    (∑ k ∈ Finset.range (reciprocalBlockLength N X),
        unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
          (reciprocalShellWeightedTaylorPolynomial
            7 (reciprocalShellTaylorOrder N) N X h B).eval
              ((k : ℂ) / (reciprocalBlockLength N X : ℂ)) *
            quadraticBlockPhase (reciprocalBlockLength N X) k
              (reciprocalShellLinearKey h N X B)
              (reciprocalShellQuadraticKey h N X B))
        = unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
          ∑ k ∈ Finset.range (reciprocalBlockLength N X),
            (reciprocalShellWeightedTaylorPolynomial
              7 (reciprocalShellTaylorOrder N) N X h B).eval
                ((k : ℂ) / (reciprocalBlockLength N X : ℂ)) *
              quadraticBlockPhase (reciprocalBlockLength N X) k
                (reciprocalShellLinearKey h N X B)
                (reciprocalShellQuadraticKey h N X B) := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl (fun k _ => by ring)
    _ = _ := by
      rw [hP]

/-- Partial block in prefix-moment form (same algebra as the full-block
identity, with the sample range cut at `r`). -/
theorem reciprocalShellTaylorBlock_eq_prefixMoments (N X h B r : ℕ) :
    reciprocalShellTaylorBlock N X h B r =
      unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
        ∑ n ∈ Finset.range (1 + reciprocalShellTaylorOrder N * (7 + 3) + 1),
          (reciprocalShellWeightedTaylorPolynomial
            7 (reciprocalShellTaylorOrder N) N X h B).coeff n *
            quadraticPrefixMoment (reciprocalBlockLength N X) r n
              (reciprocalShellLinearKey h N X B)
              (reciprocalShellQuadraticKey h N X B) := by
  have hdeg :
      (reciprocalShellWeightedTaylorPolynomial
        7 (reciprocalShellTaylorOrder N) N X h B).natDegree ≤
        1 + reciprocalShellTaylorOrder N * (7 + 3) :=
    reciprocalWeightedEnvelopeTaylorPolynomial_natDegree_le
      7 (reciprocalShellTaylorOrder N) (B : ℝ)
      (reciprocalBlockLength N X : ℝ)
      (reciprocalShellDeltaOne h N X B) (reciprocalShellDeltaTwo h N X B)
      (reciprocalShellLambda N X B) (reciprocalShellBeta h N X B)
  unfold reciprocalShellTaylorBlock reciprocalShellTaylorSample
    quadraticPrefixMoment
  rw [show
      (∑ k ∈ Finset.range r,
        unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
          (reciprocalShellWeightedTaylorPolynomial
            7 (reciprocalShellTaylorOrder N) N X h B).eval
              ((k : ℂ) / (reciprocalBlockLength N X : ℂ)) *
            quadraticBlockPhase (reciprocalBlockLength N X) k
              (reciprocalShellLinearKey h N X B)
              (reciprocalShellQuadraticKey h N X B)) =
        unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
          ∑ k ∈ Finset.range r,
            (reciprocalShellWeightedTaylorPolynomial
              7 (reciprocalShellTaylorOrder N) N X h B).eval
                ((k : ℂ) / (reciprocalBlockLength N X : ℂ)) *
              quadraticBlockPhase (reciprocalBlockLength N X) k
                (reciprocalShellLinearKey h N X B)
                (reciprocalShellQuadraticKey h N X B) from by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun k _ => by ring)]
  congr 1
  calc
    (∑ k ∈ Finset.range r,
        (reciprocalShellWeightedTaylorPolynomial
          7 (reciprocalShellTaylorOrder N) N X h B).eval
            ((k : ℂ) / (reciprocalBlockLength N X : ℂ)) *
          quadraticBlockPhase (reciprocalBlockLength N X) k
            (reciprocalShellLinearKey h N X B)
            (reciprocalShellQuadraticKey h N X B))
      = ∑ k ∈ Finset.range r,
          momentPolynomial (1 + reciprocalShellTaylorOrder N * (7 + 3))
            (reciprocalShellWeightedTaylorPolynomial
              7 (reciprocalShellTaylorOrder N) N X h B).coeff
            ((k : ℂ) / (reciprocalBlockLength N X : ℂ)) *
          quadraticBlockPhase (reciprocalBlockLength N X) k
            (reciprocalShellLinearKey h N X B)
            (reciprocalShellQuadraticKey h N X B) := by
        apply Finset.sum_congr rfl
        intro k _
        rw [polynomial_eval_eq_momentPolynomial_of_natDegree_le _ _ hdeg]
    _ = _ := by
        unfold momentPolynomial
        calc
          (∑ k ∈ Finset.range r,
              (∑ n ∈ Finset.range (1 + reciprocalShellTaylorOrder N * (7 + 3) + 1),
                (reciprocalShellWeightedTaylorPolynomial
                  7 (reciprocalShellTaylorOrder N) N X h B).coeff n *
                  ((k : ℂ) / (reciprocalBlockLength N X : ℂ)) ^ n) *
                quadraticBlockPhase (reciprocalBlockLength N X) k
                  (reciprocalShellLinearKey h N X B)
                  (reciprocalShellQuadraticKey h N X B))
            = ∑ k ∈ Finset.range r,
                ∑ n ∈ Finset.range
                    (1 + reciprocalShellTaylorOrder N * (7 + 3) + 1),
                  ((reciprocalShellWeightedTaylorPolynomial
                    7 (reciprocalShellTaylorOrder N) N X h B).coeff n *
                    ((k : ℂ) / (reciprocalBlockLength N X : ℂ)) ^ n) *
                  quadraticBlockPhase (reciprocalBlockLength N X) k
                    (reciprocalShellLinearKey h N X B)
                    (reciprocalShellQuadraticKey h N X B) := by
              apply Finset.sum_congr rfl
              intro k _
              rw [Finset.sum_mul]
          _ = ∑ n ∈ Finset.range
                  (1 + reciprocalShellTaylorOrder N * (7 + 3) + 1),
                ∑ k ∈ Finset.range r,
                  ((reciprocalShellWeightedTaylorPolynomial
                    7 (reciprocalShellTaylorOrder N) N X h B).coeff n *
                    ((k : ℂ) / (reciprocalBlockLength N X : ℂ)) ^ n) *
                  quadraticBlockPhase (reciprocalBlockLength N X) k
                    (reciprocalShellLinearKey h N X B)
                    (reciprocalShellQuadraticKey h N X B) :=
              Finset.sum_comm
          _ = _ := by
              apply Finset.sum_congr rfl
              intro n _
              rw [Finset.mul_sum]
              apply Finset.sum_congr rfl
              intro k _
              ring

/-! ### Elementary sums -/

theorem sum_Icc_inv_sq_le_two_sub (n : ℕ) (hn : 1 ≤ n) :
    ∑ h ∈ Finset.Icc 1 n, (1 : ℝ) / (h : ℝ) ^ 2 ≤ 2 - 1 / (n : ℝ) := by
  induction n, hn using Nat.le_induction with
  | base => norm_num
  | succ n hn ih =>
    have hn0 : (0 : ℝ) < (n : ℝ) := by
      exact_mod_cast (show 0 < n by omega)
    have hne : (n : ℝ) ≠ 0 := hn0.ne'
    have hne1 : (n : ℝ) + 1 ≠ 0 := by positivity
    rw [Finset.sum_Icc_succ_top (by omega : 1 ≤ n + 1)]
    have h1 : 1 / ((n : ℝ) + 1) ^ 2 ≤ 1 / ((n : ℝ) * ((n : ℝ) + 1)) :=
      one_div_le_one_div_of_le (mul_pos hn0 (by linarith)) (by nlinarith)
    have h2 : 1 / ((n : ℝ) * ((n : ℝ) + 1)) =
        1 / (n : ℝ) - 1 / ((n : ℝ) + 1) := by
      field_simp <;> ring
    push_cast
    linarith

theorem sum_Icc_inv_sq_le_two (n : ℕ) :
    ∑ h ∈ Finset.Icc 1 n, (1 : ℝ) / (h : ℝ) ^ 2 ≤ 2 := by
  rcases Nat.eq_zero_or_pos n with h0 | hpos
  · subst h0
    simp
  · have h := sum_Icc_inv_sq_le_two_sub n hpos
    have hnn : (0 : ℝ) ≤ 1 / (n : ℝ) := by positivity
    linarith

theorem sum_Icc_nat_le_sq (Y : ℕ) :
    ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) ≤ (Y : ℝ) * (Y : ℝ) := by
  calc
    ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) ≤ ∑ _a ∈ Finset.Icc 1 Y, (Y : ℝ) :=
      Finset.sum_le_sum (fun a ha => by
        exact_mod_cast (Finset.mem_Icc.1 ha).2)
    _ = (Y : ℝ) * (Y : ℝ) := by
      simp [Finset.sum_const, Nat.card_Icc]

/-! ### Aggregate over harmonics and disjoint block samples -/

/-- Admissibility of a block sample `(X, B, k)` at height `Y`. -/
abbrev ReciprocalAdmissibleSample (N Y : ℕ) (s : ℕ × ℕ × ℕ) : Prop :=
  (reciprocalHarmonicCutoff N : ℝ) * reciprocalQuarterScale N ≤ (s.1 : ℝ) ∧
    s.1 ≤ s.2.1 ∧ s.2.2 < reciprocalBlockLength N s.1 ∧ s.2.1 + s.2.2 ≤ Y

/-- The sum of the original column weights over a family with injective
column map is at most `∑_{a ≤ Y} a`. -/
theorem reciprocalSamples_column_sum_le (N Y : ℕ) (hN : 1 ≤ N)
    (S : Finset (ℕ × ℕ × ℕ))
    (hS : ∀ s ∈ S, ReciprocalAdmissibleSample N Y s)
    (hinj : Set.InjOn (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2)
      (S : Set (ℕ × ℕ × ℕ))) :
    ∑ s ∈ S, ((s.2.1 : ℝ) + (s.2.2 : ℝ)) ≤
      ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) := by
  have hcol : ∑ s ∈ S, ((s.2.1 : ℝ) + (s.2.2 : ℝ)) =
      ∑ a ∈ S.image (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2), (a : ℝ) := by
    rw [Finset.sum_image hinj]
    apply Finset.sum_congr rfl
    intro s _
    simp
  rw [hcol]
  apply Finset.sum_le_sum_of_subset_of_nonneg
  · intro a ha
    obtain ⟨s, hs, rfl⟩ := Finset.mem_image.1 ha
    obtain ⟨h1, h2, _, h4⟩ := hS s hs
    have hB1 := reciprocalShellAnchor_one_le N s.1 s.2.1 hN h1 h2
    have hB1' : 1 ≤ s.2.1 := by exact_mod_cast hB1
    refine Finset.mem_Icc.2 ⟨?_, h4⟩
    show 1 ≤ s.2.1 + s.2.2
    omega
  · intro a _ _
    exact Nat.cast_nonneg a

/-- Aggregate error ledger over harmonics `1 ≤ h ≤ H_N` and a finite family
of block samples with injective columns. -/
theorem reciprocalBlockSamples_weighted_error_le (N Y : ℕ)
    (hN : 2 ^ 36 ≤ N)
    (S : Finset (ℕ × ℕ × ℕ))
    (hS : ∀ s ∈ S, ReciprocalAdmissibleSample N Y s)
    (hinj : Set.InjOn (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2)
      (S : Set (ℕ × ℕ × ℕ))) :
    ∑ h ∈ Finset.Icc 1 (reciprocalHarmonicCutoff N),
        (1 / (h : ℝ) ^ 2) *
          ∑ s ∈ S,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              reciprocalShellTaylorSample N s.1 h s.2.1 s.2.2‖ ≤
      ((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
        (∑ h ∈ Finset.Icc 1 (reciprocalHarmonicCutoff N),
          (1 : ℝ) / (h : ℝ) ^ 2) *
        ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) := by
  have hNpos : 1 ≤ N := le_trans (by norm_num) hN
  have hc : 0 ≤ (4 * Real.pi + 2) / (N : ℝ) ^ 2 := by positivity
  have hcol := reciprocalSamples_column_sum_le N Y hNpos S hS hinj
  have hper : ∀ h ∈ Finset.Icc 1 (reciprocalHarmonicCutoff N),
      ∑ s ∈ S,
          ‖reciprocalExactSample h N s.2.1 s.2.2 -
            reciprocalShellTaylorSample N s.1 h s.2.1 s.2.2‖ ≤
        ((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
          ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) := by
    intro h hh
    have hhH := (Finset.mem_Icc.1 hh).2
    calc
      ∑ s ∈ S,
          ‖reciprocalExactSample h N s.2.1 s.2.2 -
            reciprocalShellTaylorSample N s.1 h s.2.1 s.2.2‖
          ≤ ∑ s ∈ S, ((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
              ((s.2.1 : ℝ) + (s.2.2 : ℝ)) := by
        apply Finset.sum_le_sum
        intro s hs
        obtain ⟨h1, h2, h3, _⟩ := hS s hs
        exact reciprocalShellSample_error_le N s.1 h s.2.1 s.2.2
          hN h1 h2 hhH h3
      _ = ((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
            ∑ s ∈ S, ((s.2.1 : ℝ) + (s.2.2 : ℝ)) := by
        rw [Finset.mul_sum]
      _ ≤ ((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
            ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) :=
        mul_le_mul_of_nonneg_left hcol hc
  calc
    ∑ h ∈ Finset.Icc 1 (reciprocalHarmonicCutoff N),
        (1 / (h : ℝ) ^ 2) *
          ∑ s ∈ S,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              reciprocalShellTaylorSample N s.1 h s.2.1 s.2.2‖
        ≤ ∑ h ∈ Finset.Icc 1 (reciprocalHarmonicCutoff N),
            (1 / (h : ℝ) ^ 2) *
              (((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
                ∑ a ∈ Finset.Icc 1 Y, (a : ℝ)) := by
      apply Finset.sum_le_sum
      intro h hh
      exact mul_le_mul_of_nonneg_left (hper h hh) (by positivity)
    _ = ((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
        (∑ h ∈ Finset.Icc 1 (reciprocalHarmonicCutoff N),
          (1 : ℝ) / (h : ℝ) ^ 2) *
        ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) := by
      rw [← Finset.sum_mul]
      ring

/-- Aggregate bound `2(4π+2) Y²/N²`. -/
theorem reciprocalBlockSamples_weighted_error_le_two (N Y : ℕ)
    (hN : 2 ^ 36 ≤ N)
    (S : Finset (ℕ × ℕ × ℕ))
    (hS : ∀ s ∈ S, ReciprocalAdmissibleSample N Y s)
    (hinj : Set.InjOn (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2)
      (S : Set (ℕ × ℕ × ℕ))) :
    ∑ h ∈ Finset.Icc 1 (reciprocalHarmonicCutoff N),
        (1 / (h : ℝ) ^ 2) *
          ∑ s ∈ S,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              reciprocalShellTaylorSample N s.1 h s.2.1 s.2.2‖ ≤
      2 * (4 * Real.pi + 2) * (Y : ℝ) ^ 2 / (N : ℝ) ^ 2 := by
  have hmain := reciprocalBlockSamples_weighted_error_le N Y hN S hS hinj
  have hc : 0 ≤ (4 * Real.pi + 2) / (N : ℝ) ^ 2 := by positivity
  have hS2 := sum_Icc_inv_sq_le_two (reciprocalHarmonicCutoff N)
  have hS2nn : 0 ≤ ∑ h ∈ Finset.Icc 1 (reciprocalHarmonicCutoff N),
      (1 : ℝ) / (h : ℝ) ^ 2 :=
    Finset.sum_nonneg (fun h _ => by positivity)
  have hA := sum_Icc_nat_le_sq Y
  have hAnn : 0 ≤ ∑ a ∈ Finset.Icc 1 Y, (a : ℝ) :=
    Finset.sum_nonneg (fun a _ => Nat.cast_nonneg a)
  calc
    _ ≤ _ := hmain
    _ ≤ ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * 2 * ((Y : ℝ) * (Y : ℝ)) := by
      apply mul_le_mul
      · exact mul_le_mul_of_nonneg_left hS2 hc
      · exact hA
      · exact hAnn
      · positivity
    _ = 2 * (4 * Real.pi + 2) * (Y : ℝ) ^ 2 / (N : ℝ) ^ 2 := by ring

/-- Arithmetic: `Y^36 ≤ N^13` and `N ≥ 2^36` give `36 Y² ≤ N`. -/
theorem reciprocal_thirtySix_mul_sq_le (N Y : ℕ) (hN : 2 ^ 36 ≤ N)
    (hY : Y ^ 36 ≤ N ^ 13) : 36 * Y ^ 2 ≤ N := by
  by_contra hcon
  push Not at hcon
  have h1 : N ^ 18 < (36 * Y ^ 2) ^ 18 :=
    Nat.pow_lt_pow_left hcon (by norm_num)
  have h2 : (36 * Y ^ 2) ^ 18 = 36 ^ 18 * Y ^ 36 := by ring
  have h3 : 36 ^ 18 * Y ^ 36 ≤ 36 ^ 18 * N ^ 13 :=
    Nat.mul_le_mul_left _ hY
  have h5 : 36 ^ 18 ≤ N ^ 5 :=
    calc
      36 ^ 18 ≤ (2 ^ 36) ^ 5 := by norm_num
      _ ≤ N ^ 5 := Nat.pow_le_pow_left hN 5
  have h6 : 36 ^ 18 * N ^ 13 ≤ N ^ 5 * N ^ 13 :=
    Nat.mul_le_mul_right _ h5
  have h4 : N ^ 5 * N ^ 13 = N ^ 18 := by ring
  have hlt : N ^ 18 < N ^ 18 :=
    calc
      N ^ 18 < (36 * Y ^ 2) ^ 18 := h1
      _ = 36 ^ 18 * Y ^ 36 := h2
      _ ≤ 36 ^ 18 * N ^ 13 := h3
      _ ≤ N ^ 5 * N ^ 13 := h6
      _ = N ^ 18 := h4
  exact lt_irrefl _ hlt

/-- For `N ≥ 2^36` and `Y^36 ≤ N^13` (i.e. `Y ≤ N^{13/36}`), the aggregate
block error is at most `1/N`. -/
theorem reciprocalBlockSamples_weighted_error_le_inv (N Y : ℕ)
    (hN : 2 ^ 36 ≤ N) (hY : Y ^ 36 ≤ N ^ 13)
    (S : Finset (ℕ × ℕ × ℕ))
    (hS : ∀ s ∈ S, ReciprocalAdmissibleSample N Y s)
    (hinj : Set.InjOn (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2)
      (S : Set (ℕ × ℕ × ℕ))) :
    ∑ h ∈ Finset.Icc 1 (reciprocalHarmonicCutoff N),
        (1 / (h : ℝ) ^ 2) *
          ∑ s ∈ S,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              reciprocalShellTaylorSample N s.1 h s.2.1 s.2.2‖ ≤
      1 / (N : ℝ) := by
  have hmain := reciprocalBlockSamples_weighted_error_le_two N Y hN S hS hinj
  have hNpos : (0 : ℝ) < (N : ℝ) := by
    exact_mod_cast lt_of_lt_of_le (by norm_num : 0 < 2 ^ 36) hN
  have hN0 : (N : ℝ) ≠ 0 := hNpos.ne'
  have h36 : (36 : ℝ) * (Y : ℝ) ^ 2 ≤ (N : ℝ) := by
    exact_mod_cast reciprocal_thirtySix_mul_sq_le N Y hN hY
  have hpi := Real.pi_lt_four
  have hnum : 2 * (4 * Real.pi + 2) * (Y : ℝ) ^ 2 ≤ 36 * (Y : ℝ) ^ 2 :=
    mul_le_mul_of_nonneg_right (by linarith) (by positivity)
  refine hmain.trans ?_
  rw [div_le_iff₀ (by positivity)]
  have hid : 1 / (N : ℝ) * (N : ℝ) ^ 2 = (N : ℝ) := by
    field_simp <;> ring
  rw [hid]
  exact hnum.trans h36

end ThreeTen
end DirichletDivisor
