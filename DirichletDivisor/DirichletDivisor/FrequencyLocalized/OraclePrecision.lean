module

public import DirichletDivisor.FrequencyLocalized.CoeffMass

@[expose] public section

set_option linter.style.whitespace false

/-!
# Closing the oracle ledgers: explicit coefficient mass and evaluator precision

`CoeffMass` supplies `hCc` for blocks satisfying `X ≥ N^{3/10}`, `X ≤ B`, `B + K_X ≤ W`.  Every
block of `cubicDyadicBlocks N Y` satisfies this with `W = 2Y`.  Substituting
`Cc = 2Y · exp (2π (Lam + 2))` into the `≤ 1/N` oracle ledgers leaves a single hypothesis on the
external evaluator: moment accuracy `ε` with

  `ε · Cc · 6 (⌊log₂ Y⌋ + 1) · N^{7/30} ≤ 1/N`,

i.e. `ε ≤ 1 / (N · Cc · 6 (log₂ Y + 1) N^{7/30})`, which is `2^{-O(L + log N)}` (`Lam = 1/2`
middle, `Lam = L` low).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Every dyadic block `(X, B)` is a shell block with `B + K_X ≤ 2Y`. -/
theorem cubicDyadicBlocks_shell_data (N Y : ℕ) (hN : 1 ≤ N) :
    ∀ p ∈ cubicDyadicBlocks N Y, (N : ℝ) ^ (3 / 10 : ℝ) ≤ (p.1 : ℝ) ∧ p.1 ≤ p.2 ∧
      (p.2 : ℝ) + (cubicBlockLength N p.1 : ℝ) ≤ 2 * (Y : ℝ) := by
  intro p hp
  obtain ⟨s, hs, rfl⟩ := Finset.mem_image.1 hp
  obtain ⟨h1, h2, _h3, h4⟩ := cubicDyadicFamily_admissible N Y hN s hs
  refine ⟨h1, h2, ?_⟩
  show ((s.2.1 : ℕ) : ℝ) + (cubicBlockLength N s.1 : ℝ) ≤ 2 * (Y : ℝ)
  have hNpos : 0 < N := hN
  have hK := cubicBlockLength_le N s.1 hNpos
  have hR := one_le_cubicScale N hNpos
  have hKX : (cubicBlockLength N s.1 : ℝ) ≤ (s.1 : ℝ) :=
    hK.trans (div_le_self (Nat.cast_nonneg _) hR)
  have hXB : (s.1 : ℝ) ≤ (s.2.1 : ℝ) := by exact_mod_cast h2
  have hBY : (s.2.1 : ℝ) ≤ (Y : ℝ) := by
    have : s.2.1 ≤ Y := le_trans (Nat.le_add_right _ _) h4
    exact_mod_cast this
  linarith

/-- An accuracy `ε ≤ 1/(N · Cc · S)` meets the precision budget `ε · Cc · S ≤ 1/N`. -/
theorem oracle_eps_sufficient (N : ℕ) (hN : 0 < N) (ε Cc S : ℝ) (hCc : 0 < Cc) (hS : 0 < S)
    (h : ε ≤ 1 / ((N : ℝ) * Cc * S)) : ε * Cc * S ≤ 1 / (N : ℝ) := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  calc ε * Cc * S = ε * (Cc * S) := by ring
    _ ≤ 1 / ((N : ℝ) * Cc * S) * (Cc * S) :=
        mul_le_mul_of_nonneg_right h (mul_pos hCc hS).le
    _ = 1 / (N : ℝ) := by
        rw [div_mul_eq_mul_div, one_mul,
          div_eq_div_iff (by positivity) (by positivity)]
        ring

/-- **Middle band, closed ledger.**  With the explicit coefficient mass
`Cc = 2Y · exp (2π (1/2 + 2))`, an evaluator accurate to `ε` with `ε · Cc · S ≤ 1/N`
(`S = 6 (⌊log₂ Y⌋ + 1) · N^{7/30}`) makes the oracle error `≤ 1/N`. -/
theorem cubicShell_oracle_error_le_inv_closed (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ) (ε : ℝ)
    (N Y : ℕ) (hN : 2 ^ 36 ≤ N) (Hs : Finset ℕ) (hHs : Hs ⊆ Finset.Icc 1 (cubicCutoff N))
    (hε : 0 ≤ ε)
    (horacle : ∀ h ∈ Hs, ∀ p ∈ cubicDyadicBlocks N Y, ∀ m ≤ cubicShellMomentDegree N,
      ‖eval (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2)
          (cubicShellKey3 h N p.1 p.2) -
        cubicPrefixMoment (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2)
          (cubicShellKey3 h N p.1 p.2)‖ ≤ ε)
    (hprec : (ε * (2 * (Y : ℝ) * Real.exp (2 * Real.pi * (1 / 2 + 2)))) *
        (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) ≤ 1 / (N : ℝ)) :
    ∑ h ∈ Hs, (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖cubicShellOracleBlock eval N p.1 h p.2 (cubicBlockLength N p.1) -
            cubicShellTaylorBlock N p.1 h p.2 (cubicBlockLength N p.1)‖ ≤
      1 / (N : ℝ) := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  exact cubicShellOracle_weighted_error_le_inv eval ε
    (2 * (Y : ℝ) * Real.exp (2 * Real.pi * (1 / 2 + 2))) N Y hN Hs hHs hε
    (by positivity) horacle
    (cubicShell_hCc N hN Hs hHs (cubicDyadicBlocks N Y) (2 * (Y : ℝ))
      (cubicDyadicBlocks_shell_data N Y hN1)) hprec

/-- **Low band, closed ledger.**  Same with `Cc = 2Y · exp (2π (L + 2))`. -/
theorem lowShell_oracle_error_le_inv_closed (eval : ℕ → ℕ → ℕ → ℤ → ℤ → ℂ) (ε : ℝ)
    (N Y L : ℕ) (hN : 2 ^ 36 ≤ N) (hLH : (L : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ))
    (hε : 0 ≤ ε)
    (horacle : ∀ h ∈ Finset.Icc 1 L, ∀ p ∈ cubicDyadicBlocks N Y,
      ∀ m ≤ lowShellMomentDegree N L,
      ‖eval (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2) -
        cubicPrefixMoment (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2) 0‖ ≤ ε)
    (hprec : (ε * (2 * (Y : ℝ) * Real.exp (2 * Real.pi * ((L : ℝ) + 2)))) *
        (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) ≤ 1 / (N : ℝ)) :
    ∑ h ∈ Finset.Icc 1 L, (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖lowShellOracleBlock eval N p.1 h L p.2 (cubicBlockLength N p.1) -
            lowShellTaylorBlock N p.1 h L p.2 (cubicBlockLength N p.1)‖ ≤
      1 / (N : ℝ) := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  exact lowShellOracle_weighted_error_le_inv eval ε
    (2 * (Y : ℝ) * Real.exp (2 * Real.pi * ((L : ℝ) + 2))) N Y L hN hε
    (by positivity) horacle
    (lowShell_hCc N L hN hLH (cubicDyadicBlocks N Y) (2 * (Y : ℝ))
      (cubicDyadicBlocks_shell_data N Y hN1)) hprec

end ThreeTen
end DirichletDivisor
