module

public import DirichletDivisor.FrequencyLocalized.LowModeBlockLedger
public import DirichletDivisor.FrequencyLocalized.MomentOracle

@[expose] public section

set_option linter.style.whitespace false

/-!
# Low modes: the Taylor block is a short combination of quadratic prefix moments

Roadmap queue item 4 (`notes/3-10_roadmap.md`, §2.A).  `LowModeBlockLedger` bounds the Taylor
error of each sample; this file closes the remaining low-band gap between that statement and what
the algorithm actually evaluates.

* `lowShellTaylorBlock_eq_momentSum` (exact): for every prefix `s`,
  `lowShellTaylorBlock N X h L B s
     = e(hN/B) · ∑_{m ≤ D} c_m · μ_m(K, s; q₁, q₂, 0)`,
  with `D = lowShellMomentDegree N L = 1 + 12 · lowEnvOrder N L = O(L + log N)`.
  So a low-band block costs `D + 1 = 672 L + 24 log₂ N + 6734` moment queries, and **only the
  quadratic key `(q₁, q₂)` occurs** (`q₃ = 0`).
* `lowShellOracleBlock` / `lowShellOracleBlock_error_le`: replacing each exact moment by an
  evaluator value within `ε` costs at most `ε · ∑ ‖c_m‖` on top of the Taylor error.
* `lowShellOracle_weighted_error_le`: the `1/h²`-weighted total over `h ≤ L` and a block set `T`
  is `≤ 2 · #T · ε · Cc`, where `Cc` bounds `∑ ‖c_m‖`.

**What this does not discharge.**  The evaluator `eval` is a hypothesis.  The low band needs no
*cubic* primitive, but it still needs a polylog-time evaluator for incomplete *quadratic* moment
sums with polynomial weights (the `q₃ = 0` case of the middle-band contract), and it needs the
bound `∑ ‖c_m‖ ≤ Cc` with `log Cc = O(L + log N)`; neither is proved here.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Degree bound of the low-band Taylor polynomial: `1 + lowEnvOrder · (8 + 4)`. -/
def lowShellMomentDegree (N L : ℕ) : ℕ := 1 + lowEnvOrder N L * (8 + 4)

/-- The number of moments per block query is `O(L + log N)`: exactly
`672 L + 24 log₂ N + 6734`. -/
theorem lowShellMomentDegree_succ (N L : ℕ) :
    lowShellMomentDegree N L + 1 = 672 * L + 24 * Nat.log 2 N + 6734 := by
  unfold lowShellMomentDegree lowEnvOrder lowTaylorOrder
  omega

theorem lowShellWeightedTaylorPolynomial_natDegree_le (N X h L B : ℕ) :
    (lowShellWeightedTaylorPolynomial N X h L B).natDegree ≤ lowShellMomentDegree N L := by
  unfold lowShellWeightedTaylorPolynomial lowShellMomentDegree
  exact weightedTaylorPolynomial_natDegree_le _ (8 + 4) (lowEnvOrder N L)
    (cubicResidualGeometricPolynomial_natDegree_le 8 (cubicShellDelta1 h N X B)
      (cubicShellDelta2 h N X B) (-(cubicC3 h N X B)) (cubicShellLambda N X B)
      (cubicShellBeta h N X B))
    (B : ℝ) (cubicBlockLength N X : ℝ)

/-- **Exact moment expansion of the low-band Taylor block**, for every prefix length `s`. -/
theorem lowShellTaylorBlock_eq_momentSum (N X h L B s : ℕ) :
    lowShellTaylorBlock N X h L B s =
      unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
        ∑ m ∈ Finset.range (lowShellMomentDegree N L + 1),
          (lowShellWeightedTaylorPolynomial N X h L B).coeff m *
            cubicPrefixMoment (cubicBlockLength N X) s m
              (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) 0 := by
  have hid := polynomial_prefixBlock_eq_momentSum
    (lowShellWeightedTaylorPolynomial N X h L B) (lowShellMomentDegree N L)
    (cubicBlockLength N X) s (lowShellWeightedTaylorPolynomial_natDegree_le N X h L B)
    (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) 0
  unfold lowShellTaylorBlock lowShellTaylorSample
  rw [← hid, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k _
  ring

/-- The block value computed from an evaluator `eval K s m q₁ q₂` of the quadratic prefix moments
(`q₃ = 0`). -/
noncomputable def lowShellOracleBlock (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℂ) (N X h L B s : ℕ) : ℂ :=
  unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
    ∑ m ∈ Finset.range (lowShellMomentDegree N L + 1),
      (lowShellWeightedTaylorPolynomial N X h L B).coeff m *
        eval (cubicBlockLength N X) s m (cubicShellKey1 h N X B) (cubicShellKey2 h N X B)

/-- Oracle-versus-Taylor error: `ε · ∑ ‖c_m‖`, given moment accuracy `ε` for `m ≤ D`. -/
theorem lowShellOracleBlock_sub_taylor_le (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℂ) (ε : ℝ)
    (N X h L B s : ℕ)
    (horacle : ∀ m ≤ lowShellMomentDegree N L,
      ‖eval (cubicBlockLength N X) s m (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) -
        cubicPrefixMoment (cubicBlockLength N X) s m
          (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) 0‖ ≤ ε) :
    ‖lowShellOracleBlock eval N X h L B s - lowShellTaylorBlock N X h L B s‖ ≤
      ε * ∑ m ∈ Finset.range (lowShellMomentDegree N L + 1),
        ‖(lowShellWeightedTaylorPolynomial N X h L B).coeff m‖ := by
  rw [lowShellTaylorBlock_eq_momentSum N X h L B s]
  unfold lowShellOracleBlock
  rw [← mul_sub, norm_mul, unitPhase_norm, one_mul]
  exact sum_coeff_mul_sub_norm_le (lowShellMomentDegree N L)
    (fun m => (lowShellWeightedTaylorPolynomial N X h L B).coeff m)
    (fun m => eval (cubicBlockLength N X) s m (cubicShellKey1 h N X B) (cubicShellKey2 h N X B))
    (fun m => cubicPrefixMoment (cubicBlockLength N X) s m
      (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) 0) ε
    (fun m hm => horacle m (by have := Finset.mem_range.mp hm; omega))

/-- **Exact block versus oracle block**: Taylor error plus oracle error. -/
theorem lowShellOracleBlock_error_le (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℂ) (ε : ℝ)
    (N X h L B s : ℕ)
    (hN : 2 ^ 36 ≤ N) (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ (X : ℝ)) (hXB : X ≤ B)
    (hhL : h ≤ L) (hLH : (L : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ))
    (hs : s ≤ cubicBlockLength N X)
    (horacle : ∀ m ≤ lowShellMomentDegree N L,
      ‖eval (cubicBlockLength N X) s m (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) -
        cubicPrefixMoment (cubicBlockLength N X) s m
          (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) 0‖ ≤ ε) :
    ‖reciprocalShellExactBlock N h B s - lowShellOracleBlock eval N X h L B s‖ ≤
      ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ∑ k ∈ Finset.range s, ((B : ℝ) + (k : ℝ)) +
        ε * ∑ m ∈ Finset.range (lowShellMomentDegree N L + 1),
          ‖(lowShellWeightedTaylorPolynomial N X h L B).coeff m‖ := by
  have h1 := lowShellBlock_error_le N X h L B s hN hXlow hXB hhL hLH hs
  have h2 := lowShellOracleBlock_sub_taylor_le eval ε N X h L B s horacle
  have h3 := norm_add_le
    (reciprocalShellExactBlock N h B s - lowShellTaylorBlock N X h L B s)
    (lowShellTaylorBlock N X h L B s - lowShellOracleBlock eval N X h L B s)
  rw [sub_add_sub_cancel] at h3
  rw [norm_sub_rev (lowShellTaylorBlock N X h L B s)] at h3
  linarith

/-- **Aggregate oracle error of the low band**, weighted by `1/h²` over `1 ≤ h ≤ L` and summed
over a block set `T` (pairs `(X, B)`), full blocks `s = K_X`.  With per-moment accuracy `ε` and
coefficient mass `Cc`, the total is `≤ 2 · #T · (ε · Cc)`. -/
theorem lowShellOracle_weighted_error_le (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℂ) (ε Cc : ℝ)
    (N L : ℕ) (T : Finset (ℕ × ℕ)) (hε : 0 ≤ ε) (hCc0 : 0 ≤ Cc)
    (horacle : ∀ h ∈ Finset.Icc 1 L, ∀ p ∈ T, ∀ m ≤ lowShellMomentDegree N L,
      ‖eval (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2) -
        cubicPrefixMoment (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2) 0‖ ≤ ε)
    (hCc : ∀ h ∈ Finset.Icc 1 L, ∀ p ∈ T,
      ∑ m ∈ Finset.range (lowShellMomentDegree N L + 1),
        ‖(lowShellWeightedTaylorPolynomial N p.1 h L p.2).coeff m‖ ≤ Cc) :
    ∑ h ∈ Finset.Icc 1 L, (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ T, ‖lowShellOracleBlock eval N p.1 h L p.2 (cubicBlockLength N p.1) -
          lowShellTaylorBlock N p.1 h L p.2 (cubicBlockLength N p.1)‖ ≤
      2 * (T.card : ℝ) * (ε * Cc) := by
  refine weighted_block_sum_le (Finset.Icc 1 L) L (Finset.Subset.refl _) T
    (fun h p => ‖lowShellOracleBlock eval N p.1 h L p.2 (cubicBlockLength N p.1) -
      lowShellTaylorBlock N p.1 h L p.2 (cubicBlockLength N p.1)‖)
    (ε * Cc) (mul_nonneg hε hCc0) ?_
  intro h hh p hp
  exact (lowShellOracleBlock_sub_taylor_le eval ε N p.1 h L p.2 (cubicBlockLength N p.1)
    (horacle h hh p hp)).trans (mul_le_mul_of_nonneg_left (hCc h hh p hp) hε)

/-- **Low-band oracle ledger, `≤ 1/N` form** on the dyadic block family: if the effective
per-block error `ε · Cc` meets the precision budget, the aggregate oracle error is `≤ 1/N`. -/
theorem lowShellOracle_weighted_error_le_inv (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℂ) (ε Cc : ℝ)
    (N Y L : ℕ) (hN : 2 ^ 36 ≤ N) (hε : 0 ≤ ε) (hCc0 : 0 ≤ Cc)
    (horacle : ∀ h ∈ Finset.Icc 1 L, ∀ p ∈ cubicDyadicBlocks N Y, ∀ m ≤ lowShellMomentDegree N L,
      ‖eval (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2) -
        cubicPrefixMoment (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2) 0‖ ≤ ε)
    (hCc : ∀ h ∈ Finset.Icc 1 L, ∀ p ∈ cubicDyadicBlocks N Y,
      ∑ m ∈ Finset.range (lowShellMomentDegree N L + 1),
        ‖(lowShellWeightedTaylorPolynomial N p.1 h L p.2).coeff m‖ ≤ Cc)
    (hprec : (ε * Cc) * (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) ≤ 1 / (N : ℝ)) :
    ∑ h ∈ Finset.Icc 1 L, (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖lowShellOracleBlock eval N p.1 h L p.2 (cubicBlockLength N p.1) -
            lowShellTaylorBlock N p.1 h L p.2 (cubicBlockLength N p.1)‖ ≤
      1 / (N : ℝ) :=
  (lowShellOracle_weighted_error_le eval ε Cc N L (cubicDyadicBlocks N Y) hε hCc0 horacle hCc).trans
    (oracle_precision_sufficient N Y hN (ε * Cc) (mul_nonneg hε hCc0) hprec)

end ThreeTen
end DirichletDivisor
