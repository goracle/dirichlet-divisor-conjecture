module

public import DirichletDivisor.FrequencyLocalized.CubicTableSixGrid

@[expose] public section

set_option linter.style.whitespace false

/-!
# Middle band: absorb the six-variable table prefactor into the 3/10 budget

Hiary's Section 4.4 table has a six-dimensional grid.  The existing
CubicTableSixGrid theorem bounds its grid cardinality by
105^6 * Lambda^5 * K^(4 mu), and CubicTableBudget sums the shell factors
K^(4 mu) over dyadic shells.

Here Lambda = 50^4 * nu^6.  Since the middle-band degree and logarithmic
precision make nu at most a constant times (log N + 1)^2, the grid
prefactor is at most a constant times (log N + 1)^60.  This module proves
that this polylogarithmic factor is eventually absorbed by N^(1/30), so
the aggregate shellwise grid-size/storage ledger is at most N^(3/10).

This is deliberately only the shellwise table-size/storage ledger.  It does
not claim the FFT table-fill algorithm, interpolation error, or a certified
bit-operation/TM2 implementation; those remain separate evaluator work.
-/  

namespace DirichletDivisor
namespace ThreeTen

/-- The Hiary table scale from the parameter nu. -/
def midHiaryLambda (ν : ℝ) : ℝ :=
  50 ^ 4 * ν ^ 6

/-- The six-grid prefactor in the table cardinality bound. -/
def midHiaryGridPrefactor (Λ : ℝ) : ℝ :=
  105 ^ 6 * Λ ^ 5

/-- The existing six-dimensional grid count, expressed using the middle-band
table prefactor. -/
theorem mid_hiary_six_grid_count_le
    (M Nt Λ Kmu : ℝ)
    (hM : 1 ≤ M) (hMN : M ^ 3 ≤ Nt)
    (hΛ : 1 ≤ Λ) (hMΛ : M ≤ Λ * Nt)
    (hNΛ : Nt ≤ Λ * Kmu) :
    105 ^ 6 * Nt ^ 3 * M ≤ midHiaryGridPrefactor Λ * Kmu ^ 4 := by
  simpa [midHiaryGridPrefactor] using
    six_grid_count_budget M Nt Λ Kmu hM hMN hΛ hMΛ hNΛ

/-- If nu is O((log N)^2), the six-grid prefactor
105^6 * (50^4 * nu^6)^5 is O((log N)^60), with its coefficient explicit. -/
theorem mid_hiary_grid_prefactor_le_logpow
    (N : ℕ) (hN : 1 ≤ N) (Cν ν : ℝ)
    (hCν : 0 ≤ Cν) (hν : 0 ≤ ν)
    (hνbound : ν ≤ Cν * (Real.log (N : ℝ) + 1) ^ 2) :
    midHiaryGridPrefactor (midHiaryLambda ν) ≤
      (105 ^ 6 * 50 ^ 20 * Cν ^ 30) *
        (Real.log (N : ℝ) + 1) ^ 60 := by
  change 105 ^ 6 * (50 ^ 4 * ν ^ 6) ^ 5 ≤ _
  calc
    105 ^ 6 * (50 ^ 4 * ν ^ 6) ^ 5 =
        105 ^ 6 * 50 ^ 20 * ν ^ 30 := by ring
    _ ≤ 105 ^ 6 * 50 ^ 20 *
        (Cν * (Real.log (N : ℝ) + 1) ^ 2) ^ 30 := by
      exact mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ hν hνbound 30) (by positivity)
    _ = (105 ^ 6 * 50 ^ 20 * Cν ^ 30) *
        (Real.log (N : ℝ) + 1) ^ 60 := by
      rw [mul_pow, ← pow_mul, show 2 * 30 = 60 by norm_num]
      ring

/-- A concrete logarithmic envelope at the exponent needed for the
middle-band table: (log N + 1)^60 <= 3601^60 * N^(1/60). -/
theorem mid_log_add_one_pow60_le
    (N : ℕ) (hN : 1 ≤ N) :
    (Real.log (N : ℝ) + 1) ^ 60 ≤
      (3601 : ℝ) ^ 60 * (N : ℝ) ^ (1 / 60 : ℝ) := by
  let δ : ℝ := 1 / 3600
  let A : ℝ := 1 / δ + 1
  have hδ : 0 < δ := by dsimp [δ]; positivity
  have hNreal : 1 ≤ (N : ℝ) := by exact_mod_cast hN
  have hNpos : 0 < (N : ℝ) :=
    lt_of_lt_of_le zero_lt_one hNreal
  have hlog :
      Real.log (N : ℝ) ≤ (N : ℝ) ^ δ / δ :=
    Real.log_le_rpow_div (Nat.cast_nonneg N) hδ
  have hpowone : 1 ≤ (N : ℝ) ^ δ := by
    calc
      1 = (1 : ℝ) ^ δ := by simp
      _ ≤ (N : ℝ) ^ δ :=
        Real.rpow_le_rpow (by norm_num) hNreal hδ.le
  have hsum :
      Real.log (N : ℝ) + 1 ≤ A * (N : ℝ) ^ δ := by
    dsimp [A]
    calc
      Real.log (N : ℝ) + 1
          ≤ (N : ℝ) ^ δ / δ + (N : ℝ) ^ δ :=
            add_le_add hlog hpowone
      _ = (1 / δ + 1) * (N : ℝ) ^ δ := by ring
  have hsum_nonneg : 0 ≤ Real.log (N : ℝ) + 1 := by
    exact add_nonneg (Real.log_nonneg hNreal) zero_le_one
  have hpow :
      ((N : ℝ) ^ δ) ^ 60 = (N : ℝ) ^ (1 / 60 : ℝ) := by
    rw [← Real.rpow_mul_natCast (le_of_lt hNpos) δ 60]
    change (N : ℝ) ^ (δ * 60) = _
    dsimp [δ]
    norm_num
  have hA : A = 3601 := by
    dsimp [A, δ]
    norm_num
  calc
    (Real.log (N : ℝ) + 1) ^ 60
        ≤ (A * (N : ℝ) ^ δ) ^ 60 :=
          pow_le_pow_left₀ hsum_nonneg hsum 60
    _ = A ^ 60 * ((N : ℝ) ^ δ) ^ 60 := by ring
    _ = A ^ 60 * (N : ℝ) ^ (1 / 60 : ℝ) := by rw [hpow]
    _ = (3601 : ℝ) ^ 60 * (N : ℝ) ^ (1 / 60 : ℝ) := by rw [hA]

/-- The complete explicit polylogarithmic grid prefactor is eventually
small enough for the shell sum: 19 P <= N^(1/30). -/
theorem mid_hiary_log_prefactor_eventually_absorbed
    (Cν : ℝ) (hCν : 0 ≤ Cν) :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N : ℕ, N₀ ≤ (N : ℝ) →
        19 * (105 ^ 6 * 50 ^ 20 * Cν ^ 30) *
          (Real.log (N : ℝ) + 1) ^ 60 ≤
            (N : ℝ) ^ (1 / 30 : ℝ) := by
  let B : ℝ :=
    19 * (105 ^ 6 * 50 ^ 20 * Cν ^ 30) * (3601 : ℝ) ^ 60
  let N₀ : ℝ := max 2 (B ^ 60)
  have hB : 0 ≤ B := by positivity
  refine ⟨N₀, le_max_left _ _, ?_⟩
  intro N hN₀
  have hN2r : (2 : ℝ) ≤ (N : ℝ) :=
    le_trans (le_max_left (2 : ℝ) (B ^ 60)) hN₀
  have hN2 : 2 ≤ N := by exact_mod_cast hN2r
  have hN1 : 1 ≤ N := by omega
  have hNpos : 0 < (N : ℝ) := by positivity
  have hBpow : B ^ 60 ≤ (N : ℝ) :=
    le_trans (le_max_right (2 : ℝ) (B ^ 60)) hN₀
  have hroot : (B ^ 60) ^ (1 / 60 : ℝ) = B := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hB]
    norm_num
  have hBsmall : B ≤ (N : ℝ) ^ (1 / 60 : ℝ) := by
    have h := Real.rpow_le_rpow
      (by positivity : 0 ≤ B ^ 60) hBpow
      (by norm_num : (0 : ℝ) ≤ 1 / 60)
    rw [hroot] at h
    exact h
  have hlog :=
    mid_log_add_one_pow60_le N hN1
  have hlarge :
      19 * (105 ^ 6 * 50 ^ 20 * Cν ^ 30) *
          (Real.log (N : ℝ) + 1) ^ 60 ≤
        B * (N : ℝ) ^ (1 / 60 : ℝ) := by
    calc
      _ ≤ 19 * (105 ^ 6 * 50 ^ 20 * Cν ^ 30) *
          ((3601 : ℝ) ^ 60 * (N : ℝ) ^ (1 / 60 : ℝ)) :=
        mul_le_mul_of_nonneg_left hlog (by positivity)
      _ = B * (N : ℝ) ^ (1 / 60 : ℝ) := by
        dsimp [B]
        ring
  have hNpow_nonneg :
      0 ≤ (N : ℝ) ^ (1 / 60 : ℝ) :=
    Real.rpow_nonneg (Nat.cast_nonneg N) _
  calc
    _ ≤ B * (N : ℝ) ^ (1 / 60 : ℝ) := hlarge
    _ ≤ (N : ℝ) ^ (1 / 60 : ℝ) * (N : ℝ) ^ (1 / 60 : ℝ) :=
      mul_le_mul_of_nonneg_right hBsmall hNpow_nonneg
    _ = (N : ℝ) ^ (1 / 30 : ℝ) := by
      rw [← Real.rpow_add hNpos]
      norm_num

/-- If each shell parameter satisfies nu <= Cnu (log N + 1)^2, then the sum
of the six-grid table-size bounds over all dyadic shells is at most N^(3/10).
The hypotheses on the shell locations and count are exactly those consumed
by cubic_table_budget_sum_le and cubic_table_budget_balanced. -/
theorem mid_hiary_table_shell_sum_le
    (Cν : ℝ) (hCν : 0 ≤ Cν) :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N J : ℕ, ∀ X ν : ℕ → ℝ,
        N₀ ≤ (N : ℝ) →
        (J : ℝ) ≤ (N : ℝ) ^ (4 / 15 : ℝ) →
        (∀ j, 2 ^ j * (N : ℝ) ^ (3 / 10 : ℝ) ≤ X j) →
        (∀ j ∈ Finset.range J,
          0 ≤ ν j ∧
            ν j ≤ Cν * (Real.log (N : ℝ) + 1) ^ 2) →
        (∑ j ∈ Finset.range J,
          midHiaryGridPrefactor (midHiaryLambda (ν j)) *
            (max 1 (2 * (N : ℝ) ^ (11 / 30 : ℝ) / X j)) ^ 4) ≤
          (N : ℝ) ^ (3 / 10 : ℝ) := by
  obtain ⟨N₀, hN₀, hAbsorb⟩ :=
    mid_hiary_log_prefactor_eventually_absorbed Cν hCν
  refine ⟨N₀, hN₀, ?_⟩
  intro N J X ν hN hJ hX hν
  have hN2r : (2 : ℝ) ≤ (N : ℝ) := le_trans hN₀ hN
  have hN2 : 2 ≤ N := by exact_mod_cast hN2r
  have hN1 : 1 ≤ N := by omega
  have hNpos : 0 < N := by omega
  let P : ℝ :=
    (105 ^ 6 * 50 ^ 20 * Cν ^ 30) *
      (Real.log (N : ℝ) + 1) ^ 60
  have hP : 0 ≤ P := by positivity
  have hPN : 19 * P ≤ (N : ℝ) ^ (1 / 30 : ℝ) := by
    calc
      19 * P =
          19 * (105 ^ 6 * 50 ^ 20 * Cν ^ 30) *
            (Real.log (N : ℝ) + 1) ^ 60 := by
              dsimp [P]
              ring
      _ ≤ (N : ℝ) ^ (1 / 30 : ℝ) := hAbsorb N hN
  have hPref :
      ∀ j ∈ Finset.range J,
        midHiaryGridPrefactor (midHiaryLambda (ν j)) ≤ P := by
    intro j hj
    exact mid_hiary_grid_prefactor_le_logpow N hN1 Cν (ν j)
      hCν (hν j hj).1 (hν j hj).2
  have hFactorSum :
      (∑ j ∈ Finset.range J,
        (max 1 (2 * (N : ℝ) ^ (11 / 30 : ℝ) / X j)) ^ 4) ≤
        (J : ℝ) + 18 * (N : ℝ) ^ (4 / 15 : ℝ) :=
    cubic_table_budget_sum_le N hNpos X hX J
  have hWeighted :
      (∑ j ∈ Finset.range J,
        midHiaryGridPrefactor (midHiaryLambda (ν j)) *
          (max 1 (2 * (N : ℝ) ^ (11 / 30 : ℝ) / X j)) ^ 4) ≤
        P * ((J : ℝ) + 18 * (N : ℝ) ^ (4 / 15 : ℝ)) := by
    calc
      _ ≤ ∑ j ∈ Finset.range J,
          P * (max 1 (2 * (N : ℝ) ^ (11 / 30 : ℝ) / X j)) ^ 4 := by
        apply Finset.sum_le_sum
        intro j hj
        exact mul_le_mul_of_nonneg_right (hPref j hj) (by positivity)
      _ = P * ∑ j ∈ Finset.range J,
          (max 1 (2 * (N : ℝ) ^ (11 / 30 : ℝ) / X j)) ^ 4 := by
        rw [← Finset.mul_sum]
      _ ≤ P * ((J : ℝ) + 18 * (N : ℝ) ^ (4 / 15 : ℝ)) :=
        mul_le_mul_of_nonneg_left hFactorSum hP
  have hBudget :=
    cubic_table_budget_balanced N hNpos J P hP hJ hPN
  exact hWeighted.trans hBudget


/-- **Actual six-grid cardinality, summed over middle-band shells.**

For each shell, let `Q j` be its cubic-key cap and `K j` its shortened
sum length.  The logarithmic choice
`mu = log_{K j}(max 1 (Q j))` gives
`K j ^ mu = max 1 (Q j)).  If the three table-dimension inequalities
`M^3 <= Nt`, `M <= Lambda * Nt`, and
`Nt <= Lambda * K^mu` hold, the actual six-grid point count is bounded
by the shell envelope already summed in
`mid_hiary_table_shell_sum_le`.

This is the concrete grid-cardinality consequence of the shell budget.
It still does not count the arithmetic operations used to fill the table. -/
theorem mid_hiary_actual_six_grid_shell_sum_le
    (Cν : ℝ) (hCν : 0 ≤ Cν) :
    ∃ N₀ : ℝ, 2 ≤ N₀ ∧
      ∀ N J : ℕ, ∀ X ν K Q M Nt : ℕ → ℝ,
        N₀ ≤ (N : ℝ) →
        (J : ℝ) ≤ (N : ℝ) ^ (4 / 15 : ℝ) →
        (∀ j, 2 ^ j * (N : ℝ) ^ (3 / 10 : ℝ) ≤ X j) →
        (∀ j ∈ Finset.range J,
          1 ≤ ν j ∧
            ν j ≤ Cν * (Real.log (N : ℝ) + 1) ^ 2) →
        (∀ j ∈ Finset.range J,
          1 < K j ∧
            0 ≤ Q j ∧
            Q j ≤ K j ∧
            Q j ≤ 2 * (N : ℝ) ^ (11 / 30 : ℝ) / X j ∧
            1 ≤ M j ∧
            (M j) ^ 3 ≤ Nt j ∧
            M j ≤ midHiaryLambda (ν j) * Nt j ∧
            Nt j ≤ midHiaryLambda (ν j) *
              (K j) ^ Real.logb (K j) (max 1 (Q j))) →
        (∑ j ∈ Finset.range J, 105 ^ 6 * (Nt j) ^ 3 * M j) ≤
          (N : ℝ) ^ (3 / 10 : ℝ) := by
  obtain ⟨N₀, hN₀, hbudget⟩ :=
    mid_hiary_table_shell_sum_le Cν hCν
  refine ⟨N₀, hN₀, ?_⟩
  intro N J X ν K Q M Nt hN hJ hX hν htable
  have hνold : ∀ j ∈ Finset.range J,
      0 ≤ ν j ∧ ν j ≤ Cν * (Real.log (N : ℝ) + 1) ^ 2 := by
    intro j hj
    exact ⟨le_trans (by norm_num) (hν j hj).1, (hν j hj).2⟩
  have hproxy := hbudget N J X ν hN hJ hX hνold
  have hgrid :
      ∀ j ∈ Finset.range J,
        105 ^ 6 * (Nt j) ^ 3 * M j ≤
          midHiaryGridPrefactor (midHiaryLambda (ν j)) *
            (max 1 (2 * (N : ℝ) ^ (11 / 30 : ℝ) / X j)) ^ 4 := by
    intro j hj
    rcases htable j hj with
      ⟨hK, hQ0, hQK, hQcap, hM, hMN, hMΛ, hNtΛ⟩
    have hν1 : 1 ≤ ν j := (hν j hj).1
    have hΛ : 1 ≤ midHiaryLambda (ν j) := by
      dsimp [midHiaryLambda]
      have hνpow : 1 ≤ (ν j) ^ 6 := one_le_pow₀ hν1
      have h50 : (1 : ℝ) ≤ (50 : ℝ) ^ 4 := by norm_num
      calc
        1 = 1 * 1 := by ring
        _ ≤ (50 : ℝ) ^ 4 * (ν j) ^ 6 :=
          mul_le_mul h50 hνpow (by norm_num) (by positivity)
    have hKpos : 0 < K j := by linarith
    have hQmaxpos : 0 < max 1 (Q j) := by positivity
    have hKpow :
        (K j) ^ Real.logb (K j) (max 1 (Q j)) = max 1 (Q j) :=
      Real.rpow_logb hKpos hK.ne' hQmaxpos
    have hNt :
        Nt j ≤ midHiaryLambda (ν j) * max 1 (Q j) := by
      calc
        Nt j ≤ midHiaryLambda (ν j) *
            (K j) ^ Real.logb (K j) (max 1 (Q j)) := hNtΛ
        _ = midHiaryLambda (ν j) * max 1 (Q j) := by rw [hKpow]
    have hXpos : 0 < X j := by
      have hNpos : 0 < (N : ℝ) := by linarith
      have hNpow : 0 < (N : ℝ) ^ (3 / 10 : ℝ) := Real.rpow_pos_of_pos hNpos _
      have h2pow : 0 < (2 : ℝ) ^ j := by positivity
      exact lt_of_lt_of_le (mul_pos h2pow hNpow) (hX j)
    have hQmax :
        max 1 (Q j) ≤
          max 1 (2 * (N : ℝ) ^ (11 / 30 : ℝ) / X j) :=
      max_le_max le_rfl hQcap
    have hQpow :
        (max 1 (Q j)) ^ 4 ≤
          (max 1 (2 * (N : ℝ) ^ (11 / 30 : ℝ) / X j)) ^ 4 :=
      pow_le_pow_left₀ (by positivity) hQmax 4
    have hΛ0 : 0 ≤ midHiaryLambda (ν j) := by linarith
    have hpre : 0 ≤ midHiaryGridPrefactor (midHiaryLambda (ν j)) :=
      mul_nonneg (by norm_num) (pow_nonneg hΛ0 5)
    have hcount :=
      mid_hiary_six_grid_count_le (M j) (Nt j)
        (midHiaryLambda (ν j)) (max 1 (Q j))
        hM hMN hΛ hMΛ hNt
    calc
      105 ^ 6 * (Nt j) ^ 3 * M j
          ≤ midHiaryGridPrefactor (midHiaryLambda (ν j)) *
              (max 1 (Q j)) ^ 4 := hcount
      _ ≤ midHiaryGridPrefactor (midHiaryLambda (ν j)) *
            (max 1 (2 * (N : ℝ) ^ (11 / 30 : ℝ) / X j)) ^ 4 :=
          mul_le_mul_of_nonneg_left hQpow hpre
  calc
    (∑ j ∈ Finset.range J, 105 ^ 6 * (Nt j) ^ 3 * M j)
        ≤ ∑ j ∈ Finset.range J,
            midHiaryGridPrefactor (midHiaryLambda (ν j)) *
              (max 1 (2 * (N : ℝ) ^ (11 / 30 : ℝ) / X j)) ^ 4 := by
          apply Finset.sum_le_sum
          intro j hj
          exact hgrid j hj
    _ ≤ (N : ℝ) ^ (3 / 10 : ℝ) := hproxy

end ThreeTen
end DirichletDivisor
