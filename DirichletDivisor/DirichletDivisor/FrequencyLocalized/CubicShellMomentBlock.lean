module

public import DirichletDivisor.FrequencyLocalized.CubicBlockLedger
public import DirichletDivisor.FrequencyLocalized.CubicTaylorTail
public import DirichletDivisor.FrequencyLocalized.MomentOracle

@[expose] public section

set_option linter.style.whitespace false

/-!
# Middle modes: the cubic Taylor block as a combination of cubic prefix moments

Roadmap queue item 3/4 (`notes/3-10_roadmap.md`, §2.B and §3 item 4, "middle mode").
`CubicBlockLedger` proves the pointwise and block Taylor error for the middle band; this file
supplies the interface to the external cubic exponential-sum evaluator (Hiary-type), mirroring
`LowModeMomentBlock` with the rounded cubic key `q₃ = cubicShellKey3`.

* `cubicShellTaylorBlock_eq_momentSum` (exact finite algebra): for every prefix `s`,
  `cubicShellTaylorBlock N X h B s
     = e(hN/B) · ∑_{m ≤ D} c_m · μ_m(K, s; q₁, q₂, q₃)`
  with `D = cubicShellMomentDegree N = 1 + 12 · cubicTaylorOrder N`, i.e. exactly
  `24 log₂ N + 7694` moments per block query, independent of `h`, `X`, `B`.
* `cubicShellOracleBlock` / `cubicShellOracleBlock_error_le`: an evaluator `eval K s m q₁ q₂ q₃`
  of the prefix moments, accurate to `ε`, adds at most `ε · ∑ ‖c_m‖` to the Taylor error.
* `cubicShellOracle_weighted_error_le`: the `1/h²`-weighted total over any harmonic set
  `Hs ⊆ [1, H]` (the middle band `(L, H]` in particular) and block set `T` is
  `≤ 2 · #T · ε · Cc`.

**What this does not discharge.**  `eval` is a hypothesis: the accuracy contract
`‖eval K s m q₁ q₂ q₃ - μ_m‖ ≤ ε` for `m ≤ D` on the queried keys is exactly what the cited
cubic-sum theorem must deliver (for `|q₃| ≲ K`, polylog time per query, precision `O(log N)`
bits beyond `log Cc`).  Likewise the coefficient mass bound `∑ ‖c_m‖ ≤ Cc`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Degree bound of the middle-band Taylor polynomial: `1 + cubicTaylorOrder N · (8 + 4)`. -/
def cubicShellMomentDegree (N : ℕ) : ℕ := 1 + cubicTaylorOrder N * (8 + 4)

/-- Exactly `24 log₂ N + 7694` moments per block query. -/
theorem cubicShellMomentDegree_succ (N : ℕ) :
    cubicShellMomentDegree N + 1 = 24 * Nat.log 2 N + 7694 := by
  unfold cubicShellMomentDegree cubicTaylorOrder
  omega

theorem cubicShellWeightedTaylorPolynomial_natDegree_le (N X h B : ℕ) :
    (cubicShellWeightedTaylorPolynomial N X h B).natDegree ≤ cubicShellMomentDegree N := by
  unfold cubicShellWeightedTaylorPolynomial cubicShellMomentDegree
  exact weightedTaylorPolynomial_natDegree_le _ (8 + 4) (cubicTaylorOrder N)
    (cubicResidualGeometricPolynomial_natDegree_le 8 (cubicShellDelta1 h N X B)
      (cubicShellDelta2 h N X B) (cubicShellDelta3 h N X B) (cubicShellLambda N X B)
      (cubicShellBeta h N X B))
    (B : ℝ) (cubicBlockLength N X : ℝ)

/-- **Exact moment expansion of the middle-band Taylor block**, for every prefix length `s`. -/
theorem cubicShellTaylorBlock_eq_momentSum (N X h B s : ℕ) :
    cubicShellTaylorBlock N X h B s =
      unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
        ∑ m ∈ Finset.range (cubicShellMomentDegree N + 1),
          (cubicShellWeightedTaylorPolynomial N X h B).coeff m *
            cubicPrefixMoment (cubicBlockLength N X) s m
              (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B) := by
  have hid := polynomial_prefixBlock_eq_momentSum
    (cubicShellWeightedTaylorPolynomial N X h B) (cubicShellMomentDegree N)
    (cubicBlockLength N X) s (cubicShellWeightedTaylorPolynomial_natDegree_le N X h B)
    (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B)
  unfold cubicShellTaylorBlock cubicShellTaylorSample
  rw [← hid, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k _
  ring

/-- The block value computed from an evaluator `eval K s m q₁ q₂ q₃` of the cubic prefix
moments. -/
noncomputable def cubicShellOracleBlock (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ) (N X h B s : ℕ) : ℂ :=
  unitPhase ((h : ℝ) * (N : ℝ) / (B : ℝ)) *
    ∑ m ∈ Finset.range (cubicShellMomentDegree N + 1),
      (cubicShellWeightedTaylorPolynomial N X h B).coeff m *
        eval (cubicBlockLength N X) s m
          (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B)

/-- Oracle-versus-Taylor error: `ε · ∑ ‖c_m‖`, given moment accuracy `ε` for `m ≤ D`. -/
theorem cubicShellOracleBlock_sub_taylor_le (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ) (ε : ℝ)
    (N X h B s : ℕ)
    (horacle : ∀ m ≤ cubicShellMomentDegree N,
      ‖eval (cubicBlockLength N X) s m
          (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B) -
        cubicPrefixMoment (cubicBlockLength N X) s m
          (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B)‖ ≤ ε) :
    ‖cubicShellOracleBlock eval N X h B s - cubicShellTaylorBlock N X h B s‖ ≤
      ε * ∑ m ∈ Finset.range (cubicShellMomentDegree N + 1),
        ‖(cubicShellWeightedTaylorPolynomial N X h B).coeff m‖ := by
  rw [cubicShellTaylorBlock_eq_momentSum N X h B s]
  unfold cubicShellOracleBlock
  rw [← mul_sub, norm_mul, unitPhase_norm, one_mul]
  exact sum_coeff_mul_sub_norm_le (cubicShellMomentDegree N)
    (fun m => (cubicShellWeightedTaylorPolynomial N X h B).coeff m)
    (fun m => eval (cubicBlockLength N X) s m
      (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B))
    (fun m => cubicPrefixMoment (cubicBlockLength N X) s m
      (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B)) ε
    (fun m hm => horacle m (by have := Finset.mem_range.mp hm; omega))

/-- **Exact block versus oracle block**: Taylor error plus oracle error. -/
theorem cubicShellOracleBlock_error_le (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ) (ε : ℝ)
    (N X h B s : ℕ)
    (hN : 2 ^ 36 ≤ N) (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ (X : ℝ)) (hXB : X ≤ B)
    (hh : h ≤ cubicCutoff N) (hs : s ≤ cubicBlockLength N X)
    (horacle : ∀ m ≤ cubicShellMomentDegree N,
      ‖eval (cubicBlockLength N X) s m
          (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B) -
        cubicPrefixMoment (cubicBlockLength N X) s m
          (cubicShellKey1 h N X B) (cubicShellKey2 h N X B) (cubicShellKey3 h N X B)‖ ≤ ε) :
    ‖reciprocalShellExactBlock N h B s - cubicShellOracleBlock eval N X h B s‖ ≤
      ((4 * Real.pi + 2) / (N : ℝ) ^ 2) * ∑ k ∈ Finset.range s, ((B : ℝ) + (k : ℝ)) +
        ε * ∑ m ∈ Finset.range (cubicShellMomentDegree N + 1),
          ‖(cubicShellWeightedTaylorPolynomial N X h B).coeff m‖ := by
  have h1 := cubicShellBlock_error_le N X h B s hN hXlow hXB hh hs
  have h2 := cubicShellOracleBlock_sub_taylor_le eval ε N X h B s horacle
  have h3 := norm_add_le
    (reciprocalShellExactBlock N h B s - cubicShellTaylorBlock N X h B s)
    (cubicShellTaylorBlock N X h B s - cubicShellOracleBlock eval N X h B s)
  rw [sub_add_sub_cancel] at h3
  rw [norm_sub_rev (cubicShellTaylorBlock N X h B s)] at h3
  linarith

/-- **Aggregate oracle error of the middle band**, weighted by `1/h²` over a harmonic set
`Hs ⊆ [1, cubicCutoff N]` and summed over a block set `T` (pairs `(X, B)`), full blocks
`s = K_X`: `≤ 2 · #T · (ε · Cc)`. -/
theorem cubicShellOracle_weighted_error_le (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ) (ε Cc : ℝ)
    (N : ℕ) (Hs : Finset ℕ) (hHs : Hs ⊆ Finset.Icc 1 (cubicCutoff N))
    (T : Finset (ℕ × ℕ)) (hε : 0 ≤ ε) (hCc0 : 0 ≤ Cc)
    (horacle : ∀ h ∈ Hs, ∀ p ∈ T, ∀ m ≤ cubicShellMomentDegree N,
      ‖eval (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2)
          (cubicShellKey3 h N p.1 p.2) -
        cubicPrefixMoment (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2)
          (cubicShellKey3 h N p.1 p.2)‖ ≤ ε)
    (hCc : ∀ h ∈ Hs, ∀ p ∈ T,
      ∑ m ∈ Finset.range (cubicShellMomentDegree N + 1),
        ‖(cubicShellWeightedTaylorPolynomial N p.1 h p.2).coeff m‖ ≤ Cc) :
    ∑ h ∈ Hs, (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ T, ‖cubicShellOracleBlock eval N p.1 h p.2 (cubicBlockLength N p.1) -
          cubicShellTaylorBlock N p.1 h p.2 (cubicBlockLength N p.1)‖ ≤
      2 * (T.card : ℝ) * (ε * Cc) := by
  refine weighted_block_sum_le Hs (cubicCutoff N) hHs T
    (fun h p => ‖cubicShellOracleBlock eval N p.1 h p.2 (cubicBlockLength N p.1) -
      cubicShellTaylorBlock N p.1 h p.2 (cubicBlockLength N p.1)‖)
    (ε * Cc) (mul_nonneg hε hCc0) ?_
  intro h hh p hp
  exact (cubicShellOracleBlock_sub_taylor_le eval ε N p.1 h p.2 (cubicBlockLength N p.1)
    (horacle h hh p hp)).trans (mul_le_mul_of_nonneg_left (hCc h hh p hp) hε)

/-- **Middle-band oracle ledger, `≤ 1/N` form** on the dyadic block family. -/
theorem cubicShellOracle_weighted_error_le_inv (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ) (ε Cc : ℝ)
    (N Y : ℕ) (hN : 2 ^ 36 ≤ N) (Hs : Finset ℕ) (hHs : Hs ⊆ Finset.Icc 1 (cubicCutoff N))
    (hε : 0 ≤ ε) (hCc0 : 0 ≤ Cc)
    (horacle : ∀ h ∈ Hs, ∀ p ∈ cubicDyadicBlocks N Y, ∀ m ≤ cubicShellMomentDegree N,
      ‖eval (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2)
          (cubicShellKey3 h N p.1 p.2) -
        cubicPrefixMoment (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2)
          (cubicShellKey3 h N p.1 p.2)‖ ≤ ε)
    (hCc : ∀ h ∈ Hs, ∀ p ∈ cubicDyadicBlocks N Y,
      ∑ m ∈ Finset.range (cubicShellMomentDegree N + 1),
        ‖(cubicShellWeightedTaylorPolynomial N p.1 h p.2).coeff m‖ ≤ Cc)
    (hprec : (ε * Cc) * (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) ≤ 1 / (N : ℝ)) :
    ∑ h ∈ Hs, (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖cubicShellOracleBlock eval N p.1 h p.2 (cubicBlockLength N p.1) -
            cubicShellTaylorBlock N p.1 h p.2 (cubicBlockLength N p.1)‖ ≤
      1 / (N : ℝ) :=
  (cubicShellOracle_weighted_error_le eval ε Cc N Hs hHs (cubicDyadicBlocks N Y) hε hCc0
    horacle hCc).trans
    (oracle_precision_sufficient N Y hN (ε * Cc) (mul_nonneg hε hCc0) hprec)

/-- The middle band `(L, H]` is a subset of `[1, H]`, so the aggregate theorems apply to it. -/
theorem middle_harmonics_subset (N L : ℕ) :
    Finset.Ioc L (cubicCutoff N) ⊆ Finset.Icc 1 (cubicCutoff N) := by
  intro h hh
  rw [Finset.mem_Ioc] at hh
  rw [Finset.mem_Icc]
  omega

end ThreeTen
end DirichletDivisor
