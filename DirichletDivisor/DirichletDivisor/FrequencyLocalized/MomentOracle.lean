module

public import DirichletDivisor.FrequencyLocalized.CubicDyadic

@[expose] public section

set_option linter.style.whitespace false

/-!
# Prefix moments and the oracle-accuracy transfer (shared by the low and middle bands)

The low-band (`LowModeBlockLedger`) and middle-band (`CubicBlockLedger`) ledgers bound the
*Taylor* error of a block.  The algorithm does not evaluate the Taylor polynomial sample by
sample: it expands the polynomial amplitude in monomials and asks an evaluator for the
(possibly incomplete) moments

  `μ_m = ∑_{k<s} (k/K)^m · e(q₁ k/K + q₂ (k/K)² + q₃ (k/K)³)`,   `0 ≤ m ≤ D`.

This file provides the band-independent pieces:

* `cubicPrefixMoment`: the moment over a prefix `k < s` of the block (`s = K` is `cubicMoment`).
* `polynomial_prefixBlock_eq_momentSum`: exact finite algebra, a degree-`D` polynomial amplitude
  over a prefix is the coefficient-weighted sum of the `D+1` prefix moments.
* `sum_coeff_mul_sub_norm_le`: if every moment is returned within `ε`, the coefficient-weighted
  sum is within `ε · ∑ ‖c_m‖`.
* `weighted_block_sum_le`: the `1/h²`-weighted aggregation over harmonics and blocks, giving
  `2 · #blocks · δ` (harmonic weights sum to at most `2`).
* `oracle_precision_sufficient`: the precision budget `δ · 6 (log₂ Y + 1) R ≤ 1/N` suffices
  for `2 · #blocks · δ ≤ 1/N` on the dyadic block family.

Nothing here assumes an evaluator exists; the accuracy contract is always an explicit hypothesis.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The `m`-th normalized moment of the cubic phase over the prefix `k < s` of a length-`K`
block.  For `s = K` this is `cubicMoment`. -/
noncomputable def cubicPrefixMoment (K s m : ℕ) (q₁ q₂ q₃ : ℤ) : ℂ :=
  ∑ k ∈ Finset.range s, (((k : ℂ) / (K : ℂ)) ^ m) * cubicBlockPhase K k q₁ q₂ q₃

theorem cubicPrefixMoment_self (K m : ℕ) (q₁ q₂ q₃ : ℤ) :
    cubicPrefixMoment K K m q₁ q₂ q₃ = cubicMoment K m q₁ q₂ q₃ := rfl

/-- **Exact prefix table identity.**  A polynomial amplitude of degree `≤ D`, summed against the
cubic block phase over a prefix, is the coefficient-weighted sum of the `D+1` prefix moments.
Pure finite algebra. -/
theorem polynomial_prefixBlock_eq_momentSum (P : Polynomial ℂ) (D K s : ℕ)
    (hdeg : P.natDegree ≤ D) (q₁ q₂ q₃ : ℤ) :
    ∑ k ∈ Finset.range s, P.eval ((k : ℂ) / (K : ℂ)) * cubicBlockPhase K k q₁ q₂ q₃ =
      ∑ m ∈ Finset.range (D + 1), P.coeff m * cubicPrefixMoment K s m q₁ q₂ q₃ := by
  unfold cubicPrefixMoment
  calc ∑ k ∈ Finset.range s, P.eval ((k : ℂ) / (K : ℂ)) * cubicBlockPhase K k q₁ q₂ q₃
      = ∑ k ∈ Finset.range s, ∑ m ∈ Finset.range (D + 1),
          (P.coeff m * ((k : ℂ) / (K : ℂ)) ^ m) * cubicBlockPhase K k q₁ q₂ q₃ := by
        apply Finset.sum_congr rfl
        intro k _
        rw [polynomial_eval_eq_momentPolynomial_of_natDegree_le P D hdeg]
        unfold momentPolynomial
        rw [Finset.sum_mul]
    _ = ∑ m ∈ Finset.range (D + 1), ∑ k ∈ Finset.range s,
          (P.coeff m * ((k : ℂ) / (K : ℂ)) ^ m) * cubicBlockPhase K k q₁ q₂ q₃ :=
        Finset.sum_comm
    _ = ∑ m ∈ Finset.range (D + 1), P.coeff m *
          ∑ k ∈ Finset.range s, ((k : ℂ) / (K : ℂ)) ^ m * cubicBlockPhase K k q₁ q₂ q₃ := by
        apply Finset.sum_congr rfl
        intro m _
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro k _
        ring

/-- If every moment `e m` is within `ε` of the exact moment `μ m`, the coefficient-weighted sums
differ by at most `ε · ∑ ‖c_m‖`. -/
theorem sum_coeff_mul_sub_norm_le (D : ℕ) (c e μ : ℕ → ℂ) (ε : ℝ)
    (h : ∀ m ∈ Finset.range (D + 1), ‖e m - μ m‖ ≤ ε) :
    ‖∑ m ∈ Finset.range (D + 1), c m * e m - ∑ m ∈ Finset.range (D + 1), c m * μ m‖ ≤
      ε * ∑ m ∈ Finset.range (D + 1), ‖c m‖ := by
  rw [← Finset.sum_sub_distrib]
  calc ‖∑ m ∈ Finset.range (D + 1), (c m * e m - c m * μ m)‖
      ≤ ∑ m ∈ Finset.range (D + 1), ‖c m * e m - c m * μ m‖ := norm_sum_le _ _
    _ ≤ ∑ m ∈ Finset.range (D + 1), ε * ‖c m‖ := by
        apply Finset.sum_le_sum
        intro m hm
        rw [← mul_sub, norm_mul]
        nlinarith [mul_le_mul_of_nonneg_left (h m hm) (norm_nonneg (c m))]
    _ = ε * ∑ m ∈ Finset.range (D + 1), ‖c m‖ := by
        rw [Finset.mul_sum]

/-- Harmonic weights over any subset of `[1, M]` sum to at most `2`. -/
theorem harmonic_weight_sum_le_two (Hs : Finset ℕ) (M : ℕ) (hsub : Hs ⊆ Finset.Icc 1 M) :
    ∑ h ∈ Hs, (1 : ℝ) / (h : ℝ) ^ 2 ≤ 2 :=
  (Finset.sum_le_sum_of_subset_of_nonneg hsub (fun i _ _ => by positivity)).trans
    (sum_Icc_inv_sq_le_two M)

/-- **Weighted aggregation over harmonics and blocks.**  A uniform per-block bound `δ` gives
`∑_h h⁻² ∑_{p ∈ T} f h p ≤ 2 · #T · δ`. -/
theorem weighted_block_sum_le (Hs : Finset ℕ) (M : ℕ) (hsub : Hs ⊆ Finset.Icc 1 M)
    (T : Finset (ℕ × ℕ)) (f : ℕ → ℕ × ℕ → ℝ) (δ : ℝ) (hδ : 0 ≤ δ)
    (hf : ∀ h ∈ Hs, ∀ p ∈ T, f h p ≤ δ) :
    ∑ h ∈ Hs, (1 / (h : ℝ) ^ 2) * ∑ p ∈ T, f h p ≤ 2 * (T.card : ℝ) * δ := by
  have hper : ∀ h ∈ Hs, ∑ p ∈ T, f h p ≤ (T.card : ℝ) * δ := by
    intro h hh
    calc ∑ p ∈ T, f h p ≤ ∑ p ∈ T, δ := Finset.sum_le_sum (fun p hp => hf h hh p hp)
      _ = (T.card : ℝ) * δ := by rw [Finset.sum_const, nsmul_eq_mul]
  have h2 := harmonic_weight_sum_le_two Hs M hsub
  have hnn : 0 ≤ (T.card : ℝ) * δ := mul_nonneg (Nat.cast_nonneg _) hδ
  calc ∑ h ∈ Hs, (1 / (h : ℝ) ^ 2) * ∑ p ∈ T, f h p
      ≤ ∑ h ∈ Hs, (1 / (h : ℝ) ^ 2) * ((T.card : ℝ) * δ) :=
        Finset.sum_le_sum (fun h hh => mul_le_mul_of_nonneg_left (hper h hh) (by positivity))
    _ = (∑ h ∈ Hs, (1 / (h : ℝ) ^ 2)) * ((T.card : ℝ) * δ) := by
        rw [Finset.sum_mul]
    _ ≤ 2 * ((T.card : ℝ) * δ) := mul_le_mul_of_nonneg_right h2 hnn
    _ = 2 * (T.card : ℝ) * δ := by ring

/-- **Precision budget.**  On the dyadic block family, a per-block effective error
`δ = ε · ∑‖c_m‖` with `δ · 6 (log₂ Y + 1) R ≤ 1/N` makes the aggregate `2 · #blocks · δ ≤ 1/N`.
Since `δ` is allowed to be `N^{-O(1)}`, the evaluator needs only `O(log N + log ‖c‖₁)` bits. -/
theorem oracle_precision_sufficient (N Y : ℕ) (hN : 2 ^ 36 ≤ N) (δ : ℝ) (hδ : 0 ≤ δ)
    (hprec : δ * (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) ≤ 1 / (N : ℝ)) :
    2 * ((cubicDyadicBlocks N Y).card : ℝ) * δ ≤ 1 / (N : ℝ) := by
  have hc := cubicDyadicBlocks_card_le N Y hN
  calc 2 * ((cubicDyadicBlocks N Y).card : ℝ) * δ
      ≤ 2 * (((Nat.log 2 Y : ℝ) + 1) * (3 * cubicScale N)) * δ := by
        refine mul_le_mul_of_nonneg_right ?_ hδ
        linarith
    _ = δ * (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) := by ring
    _ ≤ 1 / (N : ℝ) := hprec

end ThreeTen
end DirichletDivisor
