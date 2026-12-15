module

public import DirichletDivisor.ThreeTen.ReciprocalBlockErrorLedger
public import DirichletDivisor.FrequencyLocalized.CubicTaylorTail

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-! # Cubic shell keys, samples, and the per-sample / per-block error ledger

Cubic analogue of `ReciprocalBlockErrorLedger` (part one).  Keys are nearest-integer roundings of
`hNK/B²` (negated), `hNK²/B³`, `hNK³/B⁴` (negated), with `K = ⌊X / N^(7/30)⌋`.
Shells satisfy `X ≥ N^(3/10)`, harmonics satisfy `h ≤ ⌊N^(1/15)⌋ + 1`. -/

/-- Nearest-integer rounding error. -/
theorem cubic_round_err (c : ℝ) (hc : 0 ≤ c) :
    |((Nat.floor (c + 1 / 2) : ℕ) : ℝ) - c| ≤ 1 / 2 := by
  have hfloor : ((Nat.floor (c + 1 / 2) : ℕ) : ℝ) ≤ c + 1 / 2 :=
    Nat.floor_le (by linarith)
  have hlt : c + 1 / 2 < ((Nat.floor (c + 1 / 2) : ℕ) : ℝ) + 1 :=
    Nat.lt_floor_add_one (c + 1 / 2)
  rw [abs_le]
  constructor <;> linarith

/-- The three real coefficients `hNK/B²`, `hNK²/B³`, `hNK³/B⁴`. -/
noncomputable def cubicC1 (h N X B : ℕ) : ℝ :=
  (h : ℝ) * (N : ℝ) * (cubicBlockLength N X : ℝ) / (B : ℝ) ^ 2

noncomputable def cubicC2 (h N X B : ℕ) : ℝ :=
  (h : ℝ) * (N : ℝ) * (cubicBlockLength N X : ℝ) ^ 2 / (B : ℝ) ^ 3

noncomputable def cubicC3 (h N X B : ℕ) : ℝ :=
  (h : ℝ) * (N : ℝ) * (cubicBlockLength N X : ℝ) ^ 3 / (B : ℝ) ^ 4

theorem cubicC1_nonneg (h N X B : ℕ) : 0 ≤ cubicC1 h N X B := by
  unfold cubicC1; positivity

theorem cubicC2_nonneg (h N X B : ℕ) : 0 ≤ cubicC2 h N X B := by
  unfold cubicC2; positivity

theorem cubicC3_nonneg (h N X B : ℕ) : 0 ≤ cubicC3 h N X B := by
  unfold cubicC3; positivity

/-- Signed integer keys. -/
noncomputable def cubicShellKey1 (h N X B : ℕ) : ℤ :=
  -((Nat.floor (cubicC1 h N X B + 1 / 2) : ℕ) : ℤ)

noncomputable def cubicShellKey2 (h N X B : ℕ) : ℤ :=
  ((Nat.floor (cubicC2 h N X B + 1 / 2) : ℕ) : ℤ)

noncomputable def cubicShellKey3 (h N X B : ℕ) : ℤ :=
  -((Nat.floor (cubicC3 h N X B + 1 / 2) : ℕ) : ℤ)

/-- Normalized rounding errors, `lam = K/B`, `β = hNK⁴/B⁵`. -/
noncomputable def cubicShellDelta1 (h N X B : ℕ) : ℝ :=
  -(cubicC1 h N X B) - (cubicShellKey1 h N X B : ℝ)

noncomputable def cubicShellDelta2 (h N X B : ℕ) : ℝ :=
  cubicC2 h N X B - (cubicShellKey2 h N X B : ℝ)

noncomputable def cubicShellDelta3 (h N X B : ℕ) : ℝ :=
  -(cubicC3 h N X B) - (cubicShellKey3 h N X B : ℝ)

noncomputable def cubicShellLambda (N X B : ℕ) : ℝ :=
  (cubicBlockLength N X : ℝ) / (B : ℝ)

noncomputable def cubicShellBeta (h N X B : ℕ) : ℝ :=
  (h : ℝ) * (N : ℝ) * (cubicBlockLength N X : ℝ) ^ 4 / (B : ℝ) ^ 5

noncomputable def cubicShellResidualModel (h N X B : ℕ) (t : ℝ) : ℝ :=
  cubicResidualModel (cubicShellDelta1 h N X B) (cubicShellDelta2 h N X B)
    (cubicShellDelta3 h N X B) (cubicShellLambda N X B) (cubicShellBeta h N X B) t

noncomputable def cubicShellWeightedTaylorPolynomial (N X h B : ℕ) : Polynomial ℂ :=
  weightedTaylorPolynomial
    (cubicResidualGeometricPolynomial 8 (cubicShellDelta1 h N X B) (cubicShellDelta2 h N X B)
      (cubicShellDelta3 h N X B) (cubicShellLambda N X B) (cubicShellBeta h N X B))
    (cubicTaylorOrder N) (B : ℝ) (cubicBlockLength N X : ℝ)

theorem cubicShellDelta1_abs_le (h N X B : ℕ) : |cubicShellDelta1 h N X B| ≤ 1 / 2 := by
  have hcast : (cubicShellKey1 h N X B : ℝ) =
      -((Nat.floor (cubicC1 h N X B + 1 / 2) : ℕ) : ℝ) := by
    unfold cubicShellKey1
    push_cast
    ring
  have key : cubicShellDelta1 h N X B =
      ((Nat.floor (cubicC1 h N X B + 1 / 2) : ℕ) : ℝ) - cubicC1 h N X B := by
    unfold cubicShellDelta1
    rw [hcast]
    ring
  rw [key]
  exact cubic_round_err _ (cubicC1_nonneg h N X B)

theorem cubicShellDelta2_abs_le (h N X B : ℕ) : |cubicShellDelta2 h N X B| ≤ 1 / 2 := by
  have hcast : (cubicShellKey2 h N X B : ℝ) =
      ((Nat.floor (cubicC2 h N X B + 1 / 2) : ℕ) : ℝ) := by
    unfold cubicShellKey2
    push_cast
    ring
  have key : cubicShellDelta2 h N X B =
      -(((Nat.floor (cubicC2 h N X B + 1 / 2) : ℕ) : ℝ) - cubicC2 h N X B) := by
    unfold cubicShellDelta2
    rw [hcast]
    ring
  rw [key, abs_neg]
  exact cubic_round_err _ (cubicC2_nonneg h N X B)

theorem cubicShellDelta3_abs_le (h N X B : ℕ) : |cubicShellDelta3 h N X B| ≤ 1 / 2 := by
  have hcast : (cubicShellKey3 h N X B : ℝ) =
      -((Nat.floor (cubicC3 h N X B + 1 / 2) : ℕ) : ℝ) := by
    unfold cubicShellKey3
    push_cast
    ring
  have key : cubicShellDelta3 h N X B =
      ((Nat.floor (cubicC3 h N X B + 1 / 2) : ℕ) : ℝ) - cubicC3 h N X B := by
    unfold cubicShellDelta3
    rw [hcast]
    ring
  rw [key]
  exact cubic_round_err _ (cubicC3_nonneg h N X B)

/-! ### Samples and blocks -/

/-- The Taylor/table summand `e(hN/B) · P(k/K) · cubicBlockPhase K k q₁ q₂ q₃`. -/
noncomputable def cubicShellTaylorSample (N X h B k : ℕ) : ℂ :=
  unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
    (cubicShellWeightedTaylorPolynomial N X h B).eval
      ((k : ℂ) / (cubicBlockLength N X : ℂ)) *
    cubicBlockPhase (cubicBlockLength N X) k
      (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B)

noncomputable def cubicShellTaylorBlock (N X h B r : ℕ) : ℂ :=
  ∑ k ∈ Finset.range r, cubicShellTaylorSample N X h B k

/-- Pointwise transfer: exact minus cubic Taylor/table sample has norm `≤ (4π+2)/N² · (B+k)`. -/
theorem cubicShellSample_error_le (N X h B k : ℕ)
    (hN : 2 ^ 36 ≤ N)
    (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ (X : ℝ))
    (hXB : X ≤ B)
    (hh : h ≤ cubicCutoff N)
    (hk : k < cubicBlockLength N X) :
    ‖reciprocalExactSample h N B k - cubicShellTaylorSample N X h B k‖ ≤
      ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ((B : ℝ) + (k : ℝ)) := by
  have hNpos : 0 < N := lt_of_lt_of_le (by norm_num) hN
  have hNr : (0 : ℝ) < N := by exact_mod_cast hNpos
  have hKpos : 0 < cubicBlockLength N X := lt_of_le_of_lt (Nat.zero_le k) hk
  have hKreal : (0 : ℝ) < (cubicBlockLength N X : ℝ) := by exact_mod_cast hKpos
  have hK0 : (cubicBlockLength N X : ℝ) ≠ 0 := hKreal.ne'
  have hXpos : (0 : ℝ) < X := lt_of_lt_of_le (Real.rpow_pos_of_pos hNr _) hXlow
  have hXBr : (X : ℝ) ≤ (B : ℝ) := by exact_mod_cast hXB
  have hBpos : (0 : ℝ) < (B : ℝ) := lt_of_lt_of_le hXpos hXBr
  have hB0 : (B : ℝ) ≠ 0 := hBpos.ne'
  have hkR : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
  have hden : 0 < (B : ℝ) + (k : ℝ) := by linarith
  have ht : (B : ℝ) + (cubicBlockLength N X : ℝ) * ((k : ℝ) / (cubicBlockLength N X : ℝ)) =
      (B : ℝ) + (k : ℝ) := by
    field_simp [hK0]
  have hBK : (B : ℝ) + (cubicBlockLength N X : ℝ) *
      ((k : ℝ) / (cubicBlockLength N X : ℝ)) ≠ 0 := by
    rw [ht]
    exact hden.ne'
  have ht₀ : 0 ≤ (k : ℝ) / (cubicBlockLength N X : ℝ) := div_nonneg hkR hKreal.le
  have ht₁ : (k : ℝ) / (cubicBlockLength N X : ℝ) ≤ 1 := by
    rw [div_le_one hKreal]
    exact_mod_cast hk.le
  have hfac := reciprocalSample_cubic_factorization (h : ℝ) (N : ℝ) (B : ℝ)
    (cubicBlockLength N X : ℝ) ((k : ℝ) / (cubicBlockLength N X : ℝ))
    (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B) hB0 hBK
  rw [ht] at hfac
  have hq : cubicPointPhase ((k : ℝ) / (cubicBlockLength N X : ℝ))
        (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B) =
      cubicBlockPhase (cubicBlockLength N X) k
        (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B) := rfl
  rw [hq] at hfac
  have hcast : ((((k : ℝ) / (cubicBlockLength N X : ℝ) : ℝ)) : ℂ) =
      (k : ℂ) / (cubicBlockLength N X : ℂ) := by
    simp
  have hres : cubicPhaseResidual (h : ℝ) (N : ℝ) (B : ℝ) (cubicBlockLength N X : ℝ)
        ((k : ℝ) / (cubicBlockLength N X : ℝ))
        (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B) =
      cubicShellResidualModel h N X B ((k : ℝ) / (cubicBlockLength N X : ℝ)) := by
    rw [cubicPhaseResidual_eq_cubicResidualModel (h : ℝ) (N : ℝ) (B : ℝ)
      (cubicBlockLength N X : ℝ) ((k : ℝ) / (cubicBlockLength N X : ℝ))
      (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B) hB0 hBK]
    unfold cubicShellResidualModel cubicResidualModel cubicShellDelta1 cubicShellDelta2
      cubicShellDelta3 cubicShellLambda cubicShellBeta cubicC1 cubicC2 cubicC3
    ring
  have henv : cubicResidualEnvelope (h : ℝ) (N : ℝ) (B : ℝ) (cubicBlockLength N X : ℝ)
        (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B)
        ((k : ℝ) / (cubicBlockLength N X : ℝ)) =
      (((B : ℝ) + (cubicBlockLength N X : ℝ) * ((k : ℝ) / (cubicBlockLength N X : ℝ)) : ℝ) : ℂ) *
        unitPhase (cubicShellResidualModel h N X B ((k : ℝ) / (cubicBlockLength N X : ℝ))) := by
    unfold cubicResidualEnvelope
    rw [hres]
  have hdiff : reciprocalExactSample h N B k - cubicShellTaylorSample N X h B k =
      unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
        (cubicResidualEnvelope (h : ℝ) (N : ℝ) (B : ℝ) (cubicBlockLength N X : ℝ)
            (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B)
            ((k : ℝ) / (cubicBlockLength N X : ℝ)) -
          (cubicShellWeightedTaylorPolynomial N X h B).eval
            ((k : ℂ) / (cubicBlockLength N X : ℂ))) *
        cubicBlockPhase (cubicBlockLength N X) k
          (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B) := by
    unfold reciprocalExactSample cubicShellTaylorSample
    linear_combination hfac
  have hqnorm : ‖cubicBlockPhase (cubicBlockLength N X) k
        (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B)‖ = 1 := by
    unfold cubicBlockPhase
    exact unitPhase_norm _
  -- parameter bounds
  have hhH : (h : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ) :=
    (by exact_mod_cast hh : (h : ℝ) ≤ (cubicCutoff N : ℝ)).trans (cubicCutoff_le N hNpos)
  have hKle := cubicBlockLength_le N X hNpos
  obtain ⟨hβ, hlam0, hlam1⟩ := cubic_shell_beta_lam N hN (h : ℝ) (cubicBlockLength N X : ℝ)
    (B : ℝ) (X : ℝ) (Nat.cast_nonneg h) hhH (Nat.cast_nonneg _) hKle hXlow hXBr
  have hRpos := cubicScale_pos N hNpos
  have hlamR : cubicShellLambda N X B ≤ 1 / cubicScale N := by
    unfold cubicShellLambda
    apply (div_le_iff₀ hBpos).2
    calc (cubicBlockLength N X : ℝ) ≤ (X : ℝ) / cubicScale N := hKle
      _ ≤ (B : ℝ) / cubicScale N := div_le_div_of_nonneg_right hXBr hRpos.le
      _ = 1 / cubicScale N * (B : ℝ) := by field_simp
  have hJ8 := cubicShell_weightedTaylor_error_J8 N (B : ℝ) (cubicBlockLength N X : ℝ)
    (cubicShellDelta1 h N X B) (cubicShellDelta2 h N X B) (cubicShellDelta3 h N X B)
    (cubicShellLambda N X B) (cubicShellBeta h N X B)
    ((k : ℝ) / (cubicBlockLength N X : ℝ)) hN (Nat.cast_nonneg B) (Nat.cast_nonneg _)
    (cubicShellDelta1_abs_le h N X B) (cubicShellDelta2_abs_le h N X B)
    (cubicShellDelta3_abs_le h N X B) hlam0 hlamR hβ ht₀ ht₁
  rw [hdiff, norm_mul, norm_mul, unitPhase_norm, hqnorm, one_mul, mul_one, henv, ← hcast]
  calc _ ≤ ((B : ℝ) + (cubicBlockLength N X : ℝ) *
          ((k : ℝ) / (cubicBlockLength N X : ℝ))) * ((4 * Real.pi + 2) / (N : ℝ) ^ 2) := hJ8
    _ = ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ((B : ℝ) + (k : ℝ)) := by
      rw [ht]
      ring

/-- Block estimate for a prefix of length `r ≤ K_X`. -/
theorem cubicShellBlock_error_le (N X h B r : ℕ)
    (hN : 2 ^ 36 ≤ N) (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ (X : ℝ)) (hXB : X ≤ B)
    (hh : h ≤ cubicCutoff N) (hr : r ≤ cubicBlockLength N X) :
    ‖reciprocalShellExactBlock N h B r - cubicShellTaylorBlock N X h B r‖ ≤
      ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ∑ k ∈ Finset.range r, ((B : ℝ) + (k : ℝ)) := by
  unfold reciprocalShellExactBlock cubicShellTaylorBlock
  rw [← Finset.sum_sub_distrib]
  calc ‖∑ k ∈ Finset.range r,
        (reciprocalExactSample h N B k - cubicShellTaylorSample N X h B k)‖
      ≤ ∑ k ∈ Finset.range r,
          ‖reciprocalExactSample h N B k - cubicShellTaylorSample N X h B k‖ := norm_sum_le _ _
    _ ≤ ∑ k ∈ Finset.range r, ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ((B : ℝ) + (k : ℝ)) := by
      apply Finset.sum_le_sum
      intro k hk
      exact cubicShellSample_error_le N X h B k hN hXlow hXB hh
        (lt_of_lt_of_le (Finset.mem_range.1 hk) hr)
    _ = ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ∑ k ∈ Finset.range r, ((B : ℝ) + (k : ℝ)) := by
      rw [Finset.mul_sum]

theorem cubicShellFullBlock_error_le (N X h B : ℕ)
    (hN : 2 ^ 36 ≤ N) (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ (X : ℝ)) (hXB : X ≤ B)
    (hh : h ≤ cubicCutoff N) :
    ‖reciprocalShellExactBlock N h B (cubicBlockLength N X) -
        cubicShellTaylorBlock N X h B (cubicBlockLength N X)‖ ≤
      ((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
        ∑ k ∈ Finset.range (cubicBlockLength N X), ((B : ℝ) + (k : ℝ)) :=
  cubicShellBlock_error_le N X h B _ hN hXlow hXB hh le_rfl

end ThreeTen
end DirichletDivisor
