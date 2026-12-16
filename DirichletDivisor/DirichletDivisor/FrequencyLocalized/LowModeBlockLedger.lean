module

public import DirichletDivisor.FrequencyLocalized.CubicBlockLedger
public import DirichletDivisor.FrequencyLocalized.LowModeEnvelope

@[expose] public section

set_option linter.style.whitespace false

/-!
# Low-mode block ledger: `h ≤ L`, no cubic key, no external evaluator

Roadmap queue item 4 (`notes/3-10_roadmap.md` §2.A, §3 "Active Formalization Queue" item 4).
This is the low-band analogue of `CubicBlockLedger`: it turns the pointwise bound
`cubicShell_weightedTaylor_error_J8_low` into the same per-sample / per-block transfer theorem
as the middle band, with two differences.

1. **No table lookup for the cubic term.**  The middle band rounds `hNK³/B⁴` to the nearest
   integer `q₃` and bounds the residual `|δ₃| ≤ 1/2`.  The low band instead takes `q₃ = 0`
   outright: the residual is the *raw* coefficient `δ₃ = -(hNK³/B⁴)`, bounded by `|δ₃| ≤ L`
   (`low_cubic_phase_le`) rather than `1/2`.  So `cubicBlockPhase` here is always evaluated at
   `q₃ = 0`, i.e. the low band needs no cubic phase table at all — only the ordinary linear and
   quadratic keys shared with the quadratic reciprocal table.
2. **No external cubic-sum primitive.**  Because `q₃ = 0`, the Taylor polynomial
   `lowShellWeightedTaylorPolynomial` is an explicit, self-contained degree-`lowEnvOrder N L`
   polynomial — no Hiary-style certified evaluator (roadmap §2.B step 3) is invoked or assumed.
   Evaluating it costs `O(L + log N)` arithmetic operations per sample.

The conclusion, `cubicShellSample_error_le_low`, is the *same* bound
`(4π + 2) / N² · (B + k)` as the middle band's `cubicShellSample_error_le`, now valid for every
`h ≤ L` with no assumption on an external evaluator.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## The `q₃ = 0` residual model and its Taylor polynomial -/

/-- The low-band residual model: `δ₁`, `δ₂` are the usual rounded-key errors, `δ₃` is the *raw*
cubic coefficient (`q₃ = 0`, no rounding). -/
noncomputable def lowShellResidualModel (h N X B : ℕ) (t : ℝ) : ℝ :=
  cubicResidualModel (cubicShellDelta1 h N X B) (cubicShellDelta2 h N X B)
    (-(cubicC3 h N X B)) (cubicShellLambda N X B) (cubicShellBeta h N X B) t

/-- **Raw cubic coefficient bound.**  For `h ≤ L` on a shell block, `|δ₃| ≤ L`. -/
theorem lowShellDelta3_abs_le (N X h L B : ℕ) (hN : 0 < N) (hhL : h ≤ L)
    (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ (X : ℝ)) (hXB : X ≤ B) :
    |(-(cubicC3 h N X B))| ≤ (L : ℝ) := by
  have hKle := cubicBlockLength_le N X hN
  have hhLr : (h : ℝ) ≤ (L : ℝ) := by exact_mod_cast hhL
  have hXBr : (X : ℝ) ≤ (B : ℝ) := by exact_mod_cast hXB
  have hbound := low_cubic_phase_le N hN (L : ℝ) (h : ℝ) (cubicBlockLength N X : ℝ) (B : ℝ)
    (X : ℝ) (Nat.cast_nonneg h) hhLr (Nat.cast_nonneg _) hKle hXlow hXBr
  have heq : cubicC3 h N X B = (h : ℝ) * (N : ℝ) * (cubicBlockLength N X : ℝ) ^ 3 / (B : ℝ) ^ 4 :=
    rfl
  rw [abs_neg, heq]
  exact hbound

/-- The low-band Taylor polynomial: same shape as `cubicShellWeightedTaylorPolynomial`, but at
`q₃ = 0` (raw cubic residual) and the enlarged low-band Taylor order `lowEnvOrder N L`. -/
noncomputable def lowShellWeightedTaylorPolynomial (N X h L B : ℕ) : Polynomial ℂ :=
  weightedTaylorPolynomial
    (cubicResidualGeometricPolynomial 8 (cubicShellDelta1 h N X B) (cubicShellDelta2 h N X B)
      (-(cubicC3 h N X B)) (cubicShellLambda N X B) (cubicShellBeta h N X B))
    (lowEnvOrder N L) (B : ℝ) (cubicBlockLength N X : ℝ)

/-- The low-band sample: identical to `cubicShellTaylorSample` with the cubic key fixed at `0`,
so it needs no cubic phase table. -/
noncomputable def lowShellTaylorSample (N X h L B k : ℕ) : ℂ :=
  unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
    (lowShellWeightedTaylorPolynomial N X h L B).eval
      ((k : ℂ) / (cubicBlockLength N X : ℂ)) *
    cubicBlockPhase (cubicBlockLength N X) k
      (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) 0

noncomputable def lowShellTaylorBlock (N X h L B r : ℕ) : ℂ :=
  ∑ k ∈ Finset.range r, lowShellTaylorSample N X h L B k

/-! ## Per-sample and per-block transfer -/

/-- **Low-band pointwise transfer.**  Same conclusion as `cubicShellSample_error_le`,
`(4π+2)/N² · (B+k)`, now for `h ≤ L` with no cubic rounding and no external cubic-sum
primitive. -/
theorem lowShellSample_error_le (N X h L B k : ℕ)
    (hN : 2 ^ 36 ≤ N)
    (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ (X : ℝ))
    (hXB : X ≤ B)
    (hhL : h ≤ L)
    (hLH : (L : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ))
    (hk : k < cubicBlockLength N X) :
    ‖reciprocalExactSample h N B k - lowShellTaylorSample N X h L B k‖ ≤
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
    (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (0 : ℤ) hB0 hBK
  rw [ht] at hfac
  have hq : cubicPointPhase ((k : ℝ) / (cubicBlockLength N X : ℝ))
        (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (0 : ℤ) =
      cubicBlockPhase (cubicBlockLength N X) k
        (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) 0 := rfl
  rw [hq] at hfac
  have hcast : ((((k : ℝ) / (cubicBlockLength N X : ℝ) : ℝ)) : ℂ) =
      (k : ℂ) / (cubicBlockLength N X : ℂ) := by
    simp
  have hres : cubicPhaseResidual (h : ℝ) (N : ℝ) (B : ℝ) (cubicBlockLength N X : ℝ)
        ((k : ℝ) / (cubicBlockLength N X : ℝ))
        (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (0 : ℤ) =
      lowShellResidualModel h N X B ((k : ℝ) / (cubicBlockLength N X : ℝ)) := by
    rw [cubicPhaseResidual_eq_cubicResidualModel (h : ℝ) (N : ℝ) (B : ℝ)
      (cubicBlockLength N X : ℝ) ((k : ℝ) / (cubicBlockLength N X : ℝ))
      (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (0 : ℤ) hB0 hBK]
    unfold lowShellResidualModel cubicResidualModel cubicShellDelta1 cubicShellDelta2
      cubicShellLambda cubicShellBeta cubicC1 cubicC2 cubicC3
    push_cast
    ring
  have henv : cubicResidualEnvelope (h : ℝ) (N : ℝ) (B : ℝ) (cubicBlockLength N X : ℝ)
        (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (0 : ℤ)
        ((k : ℝ) / (cubicBlockLength N X : ℝ)) =
      (((B : ℝ) + (cubicBlockLength N X : ℝ) * ((k : ℝ) / (cubicBlockLength N X : ℝ)) : ℝ) : ℂ) *
        unitPhase (lowShellResidualModel h N X B ((k : ℝ) / (cubicBlockLength N X : ℝ))) := by
    unfold cubicResidualEnvelope
    rw [hres]
  have hdiff : reciprocalExactSample h N B k - lowShellTaylorSample N X h L B k =
      unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
        (cubicResidualEnvelope (h : ℝ) (N : ℝ) (B : ℝ) (cubicBlockLength N X : ℝ)
            (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (0 : ℤ)
            ((k : ℝ) / (cubicBlockLength N X : ℝ)) -
          (lowShellWeightedTaylorPolynomial N X h L B).eval
            ((k : ℂ) / (cubicBlockLength N X : ℂ))) *
        cubicBlockPhase (cubicBlockLength N X) k
          (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) 0 := by
    unfold reciprocalExactSample lowShellTaylorSample
    linear_combination hfac
  have hqnorm : ‖cubicBlockPhase (cubicBlockLength N X) k
        (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) 0‖ = 1 := by
    unfold cubicBlockPhase
    exact unitPhase_norm _
  -- parameter bounds
  have hhH : (h : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ) := by
    have hhLr : (h : ℝ) ≤ (L : ℝ) := by exact_mod_cast hhL
    exact hhLr.trans hLH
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
  have hδ3 : |(-(cubicC3 h N X B))| ≤ (L : ℝ) :=
    lowShellDelta3_abs_le N X h L B hNpos hhL hXlow hXB
  have hJ8 := cubicShell_weightedTaylor_error_J8_low N L (B : ℝ) (cubicBlockLength N X : ℝ)
    (cubicShellDelta1 h N X B) (cubicShellDelta2 h N X B) (-(cubicC3 h N X B))
    (cubicShellLambda N X B) (cubicShellBeta h N X B)
    ((k : ℝ) / (cubicBlockLength N X : ℝ)) hN (Nat.cast_nonneg B) (Nat.cast_nonneg _)
    (cubicShellDelta1_abs_le h N X B) (cubicShellDelta2_abs_le h N X B)
    hδ3 hlam0 hlamR hβ ht₀ ht₁
  rw [hdiff, norm_mul, norm_mul, unitPhase_norm, hqnorm, one_mul, mul_one, henv, ← hcast]
  calc _ ≤ ((B : ℝ) + (cubicBlockLength N X : ℝ) *
          ((k : ℝ) / (cubicBlockLength N X : ℝ))) * ((4 * Real.pi + 2) / (N : ℝ) ^ 2) := hJ8
    _ = ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ((B : ℝ) + (k : ℝ)) := by
      rw [ht]
      ring

/-- **Low-band block estimate**, prefix of length `r ≤ K_X`: same shape as
`cubicShellBlock_error_le`. -/
theorem lowShellBlock_error_le (N X h L B r : ℕ)
    (hN : 2 ^ 36 ≤ N) (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ (X : ℝ)) (hXB : X ≤ B)
    (hhL : h ≤ L) (hLH : (L : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ))
    (hr : r ≤ cubicBlockLength N X) :
    ‖reciprocalShellExactBlock N h B r - lowShellTaylorBlock N X h L B r‖ ≤
      ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ∑ k ∈ Finset.range r, ((B : ℝ) + (k : ℝ)) := by
  unfold reciprocalShellExactBlock lowShellTaylorBlock
  rw [← Finset.sum_sub_distrib]
  calc ‖∑ k ∈ Finset.range r,
        (reciprocalExactSample h N B k - lowShellTaylorSample N X h L B k)‖
      ≤ ∑ k ∈ Finset.range r,
          ‖reciprocalExactSample h N B k - lowShellTaylorSample N X h L B k‖ := norm_sum_le _ _
    _ ≤ ∑ k ∈ Finset.range r, ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ((B : ℝ) + (k : ℝ)) := by
      apply Finset.sum_le_sum
      intro k hk
      exact lowShellSample_error_le N X h L B k hN hXlow hXB hhL hLH
        (lt_of_lt_of_le (Finset.mem_range.1 hk) hr)
    _ = ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ∑ k ∈ Finset.range r, ((B : ℝ) + (k : ℝ)) := by
      rw [Finset.mul_sum]

theorem lowShellFullBlock_error_le (N X h L B : ℕ)
    (hN : 2 ^ 36 ≤ N) (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ (X : ℝ)) (hXB : X ≤ B)
    (hhL : h ≤ L) (hLH : (L : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ)) :
    ‖reciprocalShellExactBlock N h B (cubicBlockLength N X) -
        lowShellTaylorBlock N X h L B (cubicBlockLength N X)‖ ≤
      ((4 * Real.pi + 2) / (N : ℝ) ^ 2) *
        ∑ k ∈ Finset.range (cubicBlockLength N X), ((B : ℝ) + (k : ℝ)) :=
  lowShellBlock_error_le N X h L B _ hN hXlow hXB hhL hLH le_rfl

end ThreeTen
end DirichletDivisor
