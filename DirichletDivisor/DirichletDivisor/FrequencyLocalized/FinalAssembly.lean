import DirichletDivisor.Paired.CellwiseCutoff
import DirichletDivisor.Paired.WeightedRunCut
import DirichletDivisor.HigherSplineTransition
import DirichletDivisor.Main
import DirichletDivisor.FrequencyLocalized.MidEvaluatorContract
import DirichletDivisor.FrequencyLocalized.LowEvaluatorInstance
import DirichletDivisor.FrequencyLocalized.LowMidBitCost
import DirichletDivisor.FrequencyLocalized.HighBandBernoulliMachineBridge
import DirichletDivisor.FrequencyLocalized.LowSide

set_option linter.style.whitespace false

/-!
# Final `3/10` assembly: the target theorem and the glue from every regime

Supersedes `GlobalAssemblySkeleton.lean` (kept, not deleted).  Everything below the module doc is
checked by Lean; the only unproved statements are the four `sorry`s listed here, plus the hypotheses
of `three_tenths_main`.

## What is proved here

* `R_eq_cumSum`, `R_cutoff_decomposition`: `R(N) = 2 (head + forest + cut) − square`, exactly, from
  `Paired.cumSum_cutoff_split` at `W(z) = N − z`, `K = P` (WP1), given the root certificate `hc`.
* One parameter set `paramP/paramY/paramX0/paramH` with `P ≤ N^{4/15}`, `Y^30 ≤ N^11`,
  `1 ≤ X₀ ≤ Y ≤ N`, `H = N^{1/15}`, all simultaneously, for `N ≥ 2^36`.  `P` is chosen first and
  `Y = ⌊√(N/(P+1))⌋` derived from it; defining `P := N/Y²` from a floor `Y` (as the reuse plan
  suggests) makes `P` exceed `N^{4/15}` and breaks `lowSide_charge_at_balance`.
* `topLoop_runs_to_column_Y`: the top loop is not stopped early, so its last column is `Y`.
* `lowMid_env`: low + mid contribution approximable to `2/N` at cost `N^{3/10+η}`, from the two
  evaluator families and weights `‖ω_h‖ ≤ 1/h²`.
* `high_env`: the high-band certificate at `A = X₀`, `Y`, `H = N^{1/15}`: error `2/N`, cost `N^{3/10+η}`.
* `forest_charge_at_params`: `lowSide_charge_at_balance` at `P = paramP N`.
* `three_tenths_main`: composes everything; `hoyingSum n = round (Ahat (n+1))` for `N` large, with
  cost `N^{3/10+η}` for every `η > 0` (in mixed regime units, see below).

## Remaining obligations

| name | content | closes it |
|---|---|---|
| `elem_env` | Fourier column identity: columns `a ≤ Y` = high target + low/mid Taylor + elementary remainder (weight partition, `A = X₀` seam, Taylor-block identification) | WP3 + WP4 |
| `corr_env` | head-to-column correction (polygon, `S₂`, strips of roots `a ≤ P`) is an evaluable closed form | WP1 (seam 2 formula) + WP6 |
| `forest_env` | forest value exactly evaluable at `N^{3/10+o(1)}`: `hLeaves`, `hSpines`, node count vs spine length, `TruncMatchesWeightedRun`, charge to bit cost | WP2 |
| `square_env` | `∑_{x,y ≤ √N}(N − xy)` closed form | WP1/WP6 (elementary) |

## Hypotheses of `three_tenths_main` (not sorries)

* `M`, `hTime`: external single-call `minFac` machine (roadmap §5; port the companion theorem).
* `FL : LowEvaluatorFamily C`, `FM : MidEvaluatorFamily`: the low evaluator (`lowQuadEval` with its
  bit cost packaged, low roadmap item 4) and the Hiary cubic evaluator (`midEvaluatorFamily_of_paper`,
  mid roadmap).
* `hωL`, `hωM`: the weight bounds `‖ω_h‖ ≤ 1/h²` (WP3).
* `hcert`: `TruncCert` at every emitted root (WP2(c), `Paired/TruncatedFromRoot` with Sladkey wide
  root data).
* `hcut`: **the cut residual `∑_{m(M) > P} W(M)` is evaluable to `c/N` at cost `N^{3/10+η}`.**  This
  is the open 4/15 problem; no file in the repository evaluates it, and the near-diagonal
  concentration of `m > P` nodes (`old_notes/3-10_lens_partition.md` §9) makes it the biggest risk.
* `Cword`, `Cwide`: the certificate's operand-width constants (WP6).

## Known mismatches carried

* Cost units: `ApproxEnv.cost` is each regime's own unit (evaluator queries × per-query cost,
  TM2 steps, branch-length charge).  Nothing converts them to one machine model (WP6).
* `ApproxEnv` records an approximation and a cost *bound*, not an algorithm: it does not prove that a
  machine computing the approximation exists with that cost.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace FinalAssembly

open Finset

/-! ### The exact Riesz sum as a cumulative hyperbola sum -/

theorem cumSum_nested (W : ℤ → ℤ) (n : ℕ) :
    Paired.cumSum (fun k : ℕ => W (k : ℤ)) n =
      ∑ x ∈ Icc 1 n, ∑ y ∈ Icc 1 (n / x), W ((x : ℤ) * (y : ℤ)) := by
  classical
  unfold Paired.cumSum Paired.cumSet
  rw [Finset.sum_filter, Finset.sum_product]
  refine Finset.sum_congr rfl fun x hx => ?_
  have hx1 : 1 ≤ x := (Finset.mem_Icc.mp hx).1
  rw [← Finset.sum_filter]
  refine Finset.sum_congr ?_ (fun y _ => by push_cast; rfl)
  ext y
  simp only [Finset.mem_filter, Finset.mem_Icc]
  constructor
  · rintro ⟨⟨h1, _⟩, h3⟩
    exact ⟨h1, (Nat.le_div_iff_mul_le (by omega)).2 (by linarith [mul_comm x y])⟩
  · rintro ⟨h1, h2⟩
    have h3 : y * x ≤ n := (Nat.le_div_iff_mul_le (by omega)).1 h2
    refine ⟨⟨h1, ?_⟩, by linarith [mul_comm x y]⟩
    nlinarith

/-- The Riesz mean `R(T)` is the cumulative hyperbola sum of the weight `W(z) = T - z`. -/
theorem R_eq_cumSum (T : ℕ) :
    R (T : ℝ) = ((Paired.cumSum (fun k : ℕ => ((T : ℤ) - (k : ℤ))) T : ℤ) : ℝ) := by
  rw [← riesz1Q_cast_eq_R]
  have h := cumSum_nested (fun z => (T : ℤ) - z) T
  rw [h]
  have h2 := sum_pairs_eq_sum_d_rat T (fun m => (T : ℚ) - (m : ℚ))
  unfold riesz1Q
  rw [← h2]
  push_cast
  rfl

/-! ### The single parameter set

`b = N^{1/30}`; `P = ⌊b⁸⌋ ≈ N^{4/15}` (forest cutoff), `X₀ = ⌊b⁹⌋ ≈ N^{3/10}` (small columns),
`Y = ⌊√(N/(P+1))⌋ ≈ N^{11/30}` (column cutoff), `H = N^{1/15}`.

`P` is chosen first and `Y` is derived from it, so the forest cutoff satisfies `P ≤ N^{4/15}` exactly
(needed by `lowSide_charge_at_balance`) and the column cutoff satisfies `Y^30 ≤ N^11` exactly (needed
by the high-band certificate).  Defining `P := N / Y²` from a floor `Y ≈ N^{11/30}` instead would
make `P` slightly exceed `N^{4/15}`. -/

/-- `N^{1/30}`. -/
noncomputable def paramB (N : ℕ) : ℝ := (N : ℝ) ^ (1 / 30 : ℝ)

/-- Forest cutoff `P = ⌊N^{4/15}⌋`. -/
noncomputable def paramP (N : ℕ) : ℕ := ⌊paramB N ^ 8⌋₊

/-- Small-column cutoff `X₀ = ⌊N^{3/10}⌋`. -/
noncomputable def paramX0 (N : ℕ) : ℕ := ⌊paramB N ^ 9⌋₊

/-- Column cutoff `Y = ⌊√(N/(P+1))⌋ ≈ N^{11/30}`: the column at which the top loop of
`Paired.cumSum_cutoff_split` stops after `K = P` roots (see `topLoop_column_eq_Y`). -/
noncomputable def paramY (N : ℕ) : ℕ := Nat.sqrt (N / (paramP N + 1))

/-- Harmonic cutoff `H = N^{1/15}`. -/
noncomputable def paramH (N : ℕ) : ℝ := (N : ℝ) ^ (1 / 15 : ℝ)

theorem paramB_pos {N : ℕ} (hN : 0 < N) : 0 < paramB N :=
  Real.rpow_pos_of_pos (by exact_mod_cast hN) _

theorem paramB_pow30 (N : ℕ) : paramB N ^ 30 = (N : ℝ) := by
  unfold paramB
  rw [← Real.rpow_natCast, ← Real.rpow_mul (by positivity)]
  norm_num

theorem two_le_paramB {N : ℕ} (hN : 2 ^ 36 ≤ N) : (2 : ℝ) ≤ paramB N := by
  have hb0 : 0 < paramB N := paramB_pos (by omega)
  by_contra hlt
  have hlt := not_le.mp hlt
  have h30 : paramB N ^ 30 < 2 ^ 30 := pow_lt_pow_left₀ hlt hb0.le (by norm_num)
  rw [paramB_pow30] at h30
  have : ((2 ^ 36 : ℕ) : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  push_cast at this
  nlinarith [h30, this]

theorem paramH_eq (N : ℕ) : paramH N = paramB N ^ 2 := by
  unfold paramH paramB
  rw [← Real.rpow_natCast, ← Real.rpow_mul (by positivity)]
  norm_num

theorem paramP_le (N : ℕ) (hN : 0 < N) : (paramP N : ℝ) ≤ paramB N ^ 8 :=
  Nat.floor_le (pow_nonneg (paramB_pos hN).le _)

theorem lt_paramP_succ (N : ℕ) : paramB N ^ 8 < (paramP N : ℝ) + 1 :=
  Nat.lt_floor_add_one _

/-- `P ≤ N^{4/15}`, the hypothesis of `lowSide_charge_at_balance`. -/
theorem paramP_le_rpow {N : ℕ} (hN : 0 < N) : (paramP N : ℝ) ≤ (N : ℝ) ^ (4 / 15 : ℝ) := by
  refine (paramP_le N hN).trans (le_of_eq ?_)
  unfold paramB
  rw [← Real.rpow_natCast, ← Real.rpow_mul (by positivity)]
  norm_num

theorem paramP_succ_le {N : ℕ} (hN : 2 ^ 36 ≤ N) : paramP N + 1 ≤ N := by
  have hb2 := two_le_paramB hN
  have hb0 : 0 < paramB N := by linarith
  have h1 := paramP_le N (by omega)
  have h8 : paramB N ^ 8 + 1 ≤ paramB N ^ 30 := by
    have : paramB N ^ 8 * 2 ≤ paramB N ^ 8 * paramB N ^ 22 := by
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      calc (2:ℝ) ≤ 2 ^ 22 := by norm_num
        _ ≤ paramB N ^ 22 := pow_le_pow_left₀ (by norm_num) hb2 _
    nlinarith [pow_pos hb0 8, pow_pos hb0 22, show paramB N ^ 8 * paramB N ^ 22 = paramB N ^ 30 by ring,
      one_le_pow₀ (show (1:ℝ) ≤ paramB N by linarith) (n := 8)]
  rw [paramB_pow30] at h8
  have : ((paramP N + 1 : ℕ) : ℝ) ≤ (N : ℝ) := by push_cast; linarith
  exact_mod_cast this

theorem paramY_sq_mul_le (N : ℕ) : paramY N ^ 2 * (paramP N + 1) ≤ N := by
  have h1 : paramY N * paramY N ≤ N / (paramP N + 1) := Nat.sqrt_le _
  have h2 := (Nat.le_div_iff_mul_le (Nat.succ_pos (paramP N))).1 h1
  nlinarith [h2]

/-- `Y^30 ≤ N^11`: the hypothesis of the high-band certificate. -/
theorem paramY_pow30_le {N : ℕ} (hN : 2 ^ 36 ≤ N) : paramY N ^ 30 ≤ N ^ 11 := by
  have hb2 := two_le_paramB hN
  have hb0 : 0 < paramB N := by linarith
  have hNpos : (0 : ℝ) < N := by exact_mod_cast (show 0 < N by omega)
  have h1 : ((paramY N : ℝ)) ^ 2 * ((paramP N : ℝ) + 1) ≤ N := by exact_mod_cast paramY_sq_mul_le N
  have h2 : paramB N ^ 8 < (paramP N : ℝ) + 1 := lt_paramP_succ N
  have hY0 : (0 : ℝ) ≤ (paramY N : ℝ) := Nat.cast_nonneg _
  -- (Y² (P+1))^15 ≤ N^15 and (P+1)^15 > b^120 = N^4
  have h3 : ((paramY N : ℝ) ^ 2 * ((paramP N : ℝ) + 1)) ^ 15 ≤ (N : ℝ) ^ 15 :=
    pow_le_pow_left₀ (by positivity) h1 _
  have h4 : (paramB N ^ 8) ^ 15 ≤ ((paramP N : ℝ) + 1) ^ 15 :=
    pow_le_pow_left₀ (by positivity) h2.le _
  have h5 : (paramB N ^ 8) ^ 15 = (N : ℝ) ^ 4 := by
    rw [← pow_mul, show 8 * 15 = 30 * 4 by norm_num, pow_mul, paramB_pow30]
  have h6 : (paramY N : ℝ) ^ 30 * (N : ℝ) ^ 4 ≤ (N : ℝ) ^ 15 := by
    calc (paramY N : ℝ) ^ 30 * (N : ℝ) ^ 4
        ≤ (paramY N : ℝ) ^ 30 * ((paramP N : ℝ) + 1) ^ 15 := by
          apply mul_le_mul_of_nonneg_left (h5 ▸ h4) (by positivity)
      _ = ((paramY N : ℝ) ^ 2 * ((paramP N : ℝ) + 1)) ^ 15 := by ring
      _ ≤ (N : ℝ) ^ 15 := h3
  have h7 : (paramY N : ℝ) ^ 30 ≤ (N : ℝ) ^ 11 := by
    have h4pos : (0 : ℝ) < (N : ℝ) ^ 4 := by positivity
    refine le_of_mul_le_mul_right ?_ h4pos
    calc (paramY N : ℝ) ^ 30 * (N : ℝ) ^ 4 ≤ (N : ℝ) ^ 15 := h6
      _ = (N : ℝ) ^ 11 * (N : ℝ) ^ 4 := by ring
  exact_mod_cast h7

/-- `X₀ ≤ Y`, and `1 ≤ X₀`: the seam `1 ≤ A ≤ Y` of the high-band certificate with `A = X₀`. -/
theorem paramX0_le_paramY {N : ℕ} (hN : 2 ^ 36 ≤ N) : paramX0 N ≤ paramY N := by
  have hb2 := two_le_paramB hN
  have hb0 : 0 < paramB N := by linarith
  have h9 : (paramX0 N : ℝ) ≤ paramB N ^ 9 := Nat.floor_le (pow_nonneg hb0.le _)
  have h8 := lt_paramP_succ N
  have hX0 : (0 : ℝ) ≤ paramX0 N := Nat.cast_nonneg _
  have hmain : paramX0 N ^ 2 * (paramP N + 1) ≤ N := by
    have : ((paramX0 N : ℝ)) ^ 2 * ((paramP N : ℝ) + 1) ≤ (N : ℝ) := by
      have hP1 : (paramP N : ℝ) + 1 ≤ paramB N ^ 8 + 1 := by
        have := paramP_le N (by omega); linarith
      calc (paramX0 N : ℝ) ^ 2 * ((paramP N : ℝ) + 1)
          ≤ (paramB N ^ 9) ^ 2 * (paramB N ^ 8 + 1) := by
            apply mul_le_mul (pow_le_pow_left₀ hX0 h9 2) hP1 (by positivity) (by positivity)
        _ ≤ (paramB N ^ 9) ^ 2 * paramB N ^ 12 := by
            apply mul_le_mul_of_nonneg_left _ (by positivity)
            have h12 : paramB N ^ 8 * 2 ≤ paramB N ^ 8 * paramB N ^ 4 := by
              apply mul_le_mul_of_nonneg_left _ (by positivity)
              calc (2:ℝ) ≤ 2 ^ 4 := by norm_num
                _ ≤ paramB N ^ 4 := pow_le_pow_left₀ (by norm_num) hb2 _
            nlinarith [one_le_pow₀ (show (1:ℝ) ≤ paramB N by linarith) (n := 8),
              show paramB N ^ 8 * paramB N ^ 4 = paramB N ^ 12 by ring]
        _ = paramB N ^ 30 := by ring
        _ = N := paramB_pow30 N
    exact_mod_cast this
  have : paramX0 N * paramX0 N ≤ N / (paramP N + 1) :=
    (Nat.le_div_iff_mul_le (Nat.succ_pos _)).2 (by nlinarith [hmain])
  exact Nat.le_sqrt.2 this

theorem one_le_paramX0 {N : ℕ} (hN : 2 ^ 36 ≤ N) : 1 ≤ paramX0 N := by
  have hb2 := two_le_paramB hN
  unfold paramX0
  apply Nat.le_floor
  push_cast
  exact one_le_pow₀ (by linarith)

theorem one_le_paramY {N : ℕ} (hN : 2 ^ 36 ≤ N) : 1 ≤ paramY N :=
  (one_le_paramX0 hN).trans (paramX0_le_paramY hN)

theorem paramY_le {N : ℕ} (hN : 2 ^ 36 ≤ N) : paramY N ≤ N := by
  have h := paramY_sq_mul_le N
  have h1 := one_le_paramY hN
  nlinarith [Nat.succ_pos (paramP N)]

/-- The harmonic cutoff dominates `N^{1/15}`, as required by the high-band certificate. -/
theorem paramH_ge (N : ℕ) : (N : ℝ) ^ (1 / 15 : ℝ) ≤ paramH N := le_rfl

/-! ### Approximable quantities

`ApproxEnv v c` says: for every `η > 0` there is an approximation of `v N` with error `≤ c / N`
and a cost number bounded by `C N^{3/10+η}`.  `cost` is the regime's own certified bound in its
own unit (queries × per-query cost, TM2 steps, or branch-length charge); unifying the units is
work package 6 (runtime budget), and nothing here proves the unit conversion. -/

/-- `v` can be approximated to `c / N` at cost `N^{3/10+η}`, for every `η > 0`. -/
def ApproxEnv (v : ℕ → ℝ) (c : ℝ) : Prop :=
  ∀ η : ℝ, 0 < η → ∃ (approx cost : ℕ → ℝ) (C N₀ : ℝ), ∀ N : ℕ, N₀ ≤ (N : ℝ) →
    |approx N - v N| ≤ c / (N : ℝ) ∧ cost N ≤ C * (N : ℝ) ^ (3 / 10 + η)

theorem ApproxEnv.add {v w : ℕ → ℝ} {c d : ℝ} (hv : ApproxEnv v c) (hw : ApproxEnv w d) :
    ApproxEnv (fun N => v N + w N) (c + d) := by
  intro η hη
  obtain ⟨a₁, k₁, C₁, N₁, h₁⟩ := hv η hη
  obtain ⟨a₂, k₂, C₂, N₂, h₂⟩ := hw η hη
  refine ⟨fun N => a₁ N + a₂ N, fun N => k₁ N + k₂ N, C₁ + C₂, max N₁ N₂, fun N hN => ?_⟩
  obtain ⟨e₁, c₁⟩ := h₁ N ((le_max_left _ _).trans hN)
  obtain ⟨e₂, c₂⟩ := h₂ N ((le_max_right _ _).trans hN)
  refine ⟨?_, by rw [add_mul]; linarith⟩
  calc |a₁ N + a₂ N - (v N + w N)| = |(a₁ N - v N) + (a₂ N - w N)| := by ring_nf
    _ ≤ |a₁ N - v N| + |a₂ N - w N| := abs_add_le _ _
    _ ≤ c / (N : ℝ) + d / (N : ℝ) := add_le_add e₁ e₂
    _ = (c + d) / (N : ℝ) := by ring

theorem ApproxEnv.neg {v : ℕ → ℝ} {c : ℝ} (hv : ApproxEnv v c) :
    ApproxEnv (fun N => - v N) c := by
  intro η hη
  obtain ⟨a, k, C, N₀, h⟩ := hv η hη
  refine ⟨fun N => - a N, k, C, N₀, fun N hN => ?_⟩
  obtain ⟨e, c'⟩ := h N hN
  exact ⟨by rw [show -a N - -v N = -(a N - v N) by ring, abs_neg]; exact e, c'⟩

theorem ApproxEnv.const_mul {v : ℕ → ℝ} {c : ℝ} (hv : ApproxEnv v c) (t : ℝ) :
    ApproxEnv (fun N => t * v N) (|t| * c) := by
  intro η hη
  obtain ⟨a, k, C, N₀, h⟩ := hv η hη
  refine ⟨fun N => t * a N, k, C, N₀, fun N hN => ?_⟩
  obtain ⟨e, c'⟩ := h N hN
  refine ⟨?_, c'⟩
  rw [show t * a N - t * v N = t * (a N - v N) by ring, abs_mul, mul_div_assoc]
  exact mul_le_mul_of_nonneg_left e (abs_nonneg t)

theorem ApproxEnv.mono {v : ℕ → ℝ} {c d : ℝ} (hv : ApproxEnv v c) (hcd : c ≤ d) :
    ApproxEnv v d := by
  intro η hη
  obtain ⟨a, k, C, N₀, h⟩ := hv η hη
  refine ⟨a, k, C, max N₀ 1, fun N hN => ?_⟩
  obtain ⟨e, c'⟩ := h N ((le_max_left _ _).trans hN)
  have hN1 : (0 : ℝ) < N := lt_of_lt_of_le one_pos ((le_max_right _ _).trans hN)
  exact ⟨e.trans (div_le_div_of_nonneg_right hcd hN1.le), c'⟩

/-- A regime evaluated *exactly* with cost `≤ C N^{3/10+η}` (no approximation error). -/
theorem ApproxEnv.exact {v : ℕ → ℝ} (cost : ℝ → ℕ → ℝ)
    (hcost : ∀ η : ℝ, 0 < η → ∃ C N₀ : ℝ, ∀ N : ℕ, N₀ ≤ (N : ℝ) →
      cost η N ≤ C * (N : ℝ) ^ (3 / 10 + η)) : ApproxEnv v 0 := by
  intro η hη
  obtain ⟨C, N₀, h⟩ := hcost η hη
  exact ⟨v, cost η, C, N₀, fun N hN => ⟨by simp, h N hN⟩⟩

/-! ### WP1: the exact cut identity for `R(N)` -/

open Paired Sladkey in
/-- The Riesz weight `W(z) = N - z`. -/
def Wt (N : ℕ) : ℤ → ℤ := fun z => (N : ℤ) - z

/-- Top-loop column cutoff `x_min`. -/
noncomputable def xMinOf (N : ℕ) : ℕ := min (Sladkey.ceilCubeRoot (2 * N)) (Nat.sqrt N)

theorem xMinOf_pos {N : ℕ} (hN : 1 ≤ N) : 0 < xMinOf N := by
  unfold xMinOf
  refine lt_min ?_ (Nat.sqrt_pos.2 hN)
  by_contra h
  have h0 : Sladkey.ceilCubeRoot (2 * N) = 0 := by omega
  have := Sladkey.ceilCubeRoot_spec (2 * N)
  rw [h0] at this
  simp at this
  omega

open Paired Sladkey in
/-- The top loop stopped after `K = P` roots: head value (`S₁ + S₂ + roots`), the list of emitted
root nodes. -/
noncomputable def topRoots (N : ℕ) : ℤ × List Node :=
  genTopRootsUpTo (Wt N) N (xMinOf N) (paramP N)

open Paired Sladkey in
/-- Exact head value: columns below `x_min`, the middle block, and the strips/polygons of the
roots `a ≤ P`. -/
noncomputable def headVal (N : ℕ) : ℤ :=
  genS1 (Wt N) N (xMinOf N) + genS2 (Wt N) (xMinOf N) (Nat.sqrt N) (N / Nat.sqrt N) +
    (topRoots N).1

open Paired Sladkey in
/-- Exact low-forest value: the truncated recursion `m(F) ≤ P` below each emitted root. -/
noncomputable def forestVal (N C fuel : ℕ) : ℤ :=
  (truncRoots (Wt N) N C (paramP N) fuel (topRoots N).2).1

open Paired Sladkey in
/-- **The cut residual**: the weight sum over the first-high cut subtrees (`m(F) > P`).  This is the
open problem of `notes/3-10_4-15_reuse_plan.md` §3; nothing in the repository evaluates it. -/
noncomputable def cutVal (N C fuel : ℕ) : ℤ :=
  ((truncRoots (Wt N) N C (paramP N) fuel (topRoots N).2).2.map (nodeWeightSum (Wt N) N)).sum

open Paired Sladkey in
/-- The square `∑_{x,y ≤ √N} W(xy)`. -/
noncomputable def squareVal (N : ℕ) : ℤ := genSquare (Wt N) N

open Paired Sladkey in
/-- **WP1 (exact identity), conditional on the truncation certificate.**
`R(N) = 2 (head + forest + cut) − square`, from `Paired.cumSum_cutoff_split` at `W(z) = N - z`,
`K = P`.  The hypothesis `hc` is the root-data discharge (`TruncCert` at every emitted root), which is
WP2(c): `Paired/TruncatedFromRoot` with the Sladkey wide root data. -/
theorem R_cutoff_decomposition (N C fuel : ℕ) (hN : 1 ≤ N)
    (hc : ∀ M ∈ (topRoots N).2, TruncCert N C (paramP N) fuel M) :
    R (N : ℝ) =
      2 * ((headVal N : ℝ) + (forestVal N C fuel : ℝ) + (cutVal N C fuel : ℝ)) -
        (squareVal N : ℝ) := by
  have h := cumSum_cutoff_split (Wt N) N (xMinOf N) (paramP N) C (paramP N) fuel hN rfl
    (xMinOf_pos hN) hc
  rw [R_eq_cumSum]
  have h' : Paired.cumSum (fun k : ℕ => ((N : ℤ) - (k : ℤ))) N = _ := h
  rw [h']
  simp only [headVal, forestVal, cutVal, squareVal, topRoots]
  push_cast
  ring

/-! ### Low and middle harmonics: from the oracle ledgers to a real-valued error

The ledgers bound `∑_h (1/h²) ∑_p ‖oracle − Taylor‖`.  The exact low/mid Fourier contribution is a
weighted combination of the Taylor blocks with coefficients `ω_h`; WP3 (weight partition seam) must
supply `‖ω_h‖ ≤ 1/h²` for the low weights and the mid weights. -/

theorem weighted_diff_le {ι κ : Type*} (s : Finset ι) (t : Finset κ) (ω : ι → ℂ) (w : ι → ℝ)
    (hω : ∀ i ∈ s, ‖ω i‖ ≤ w i) (o τ : ι → κ → ℂ) :
    ‖(∑ i ∈ s, ω i * ∑ k ∈ t, o i k) - ∑ i ∈ s, ω i * ∑ k ∈ t, τ i k‖ ≤
      ∑ i ∈ s, w i * ∑ k ∈ t, ‖o i k - τ i k‖ := by
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i hi => ?_)
  rw [← mul_sub, ← Finset.sum_sub_distrib, norm_mul]
  exact mul_le_mul (hω i hi) (norm_sum_le _ _) (norm_nonneg _) ((norm_nonneg _).trans (hω i hi))

/-- The exact (Taylor-block) low + middle contribution, with weights `ωL`, `ωM`. -/
noncomputable def lowMidTaylor (C : ℕ) (ωL ωM : ℕ → ℂ) (N Y : ℕ) : ℝ :=
  ((∑ h ∈ Finset.Icc 1 (cubicCutoff N), ωM h *
      ∑ p ∈ cubicDyadicBlocks N Y,
        cubicShellTaylorBlock N p.1 h p.2 (cubicBlockLength N p.1)) +
    ∑ h ∈ Finset.Icc 1 (lowBandL N C), ωL h *
      ∑ p ∈ cubicDyadicBlocks N Y,
        lowShellTaylorBlock N p.1 h (lowBandL N C) p.2 (cubicBlockLength N p.1)).re

/-- The same combination with the evaluators' oracle blocks. -/
noncomputable def lowMidOracle (C : ℕ) (ωL ωM : ℕ → ℂ)
    (evalL : ℕ → ℕ → ℕ → ℤ → ℤ → ℂ) (evalM : ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ) (N Y : ℕ) : ℝ :=
  ((∑ h ∈ Finset.Icc 1 (cubicCutoff N), ωM h *
      ∑ p ∈ cubicDyadicBlocks N Y,
        cubicShellOracleBlock evalM N p.1 h p.2 (cubicBlockLength N p.1)) +
    ∑ h ∈ Finset.Icc 1 (lowBandL N C), ωL h *
      ∑ p ∈ cubicDyadicBlocks N Y,
        lowShellOracleBlock evalL N p.1 h (lowBandL N C) p.2 (cubicBlockLength N p.1)).re

/-- **Low + mid error `≤ 2/N`** from the two weighted ledgers and `‖ω_h‖ ≤ 1/h²`. -/
theorem lowMid_value_error_le (C : ℕ) (ωL ωM : ℕ → ℂ)
    (evalL : ℕ → ℕ → ℕ → ℤ → ℤ → ℂ) (evalM : ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ) (N Y : ℕ)
    (hωL : ∀ h ∈ Finset.Icc 1 (lowBandL N C), ‖ωL h‖ ≤ 1 / (h : ℝ) ^ 2)
    (hωM : ∀ h ∈ Finset.Icc 1 (cubicCutoff N), ‖ωM h‖ ≤ 1 / (h : ℝ) ^ 2)
    (hLow : ∑ h ∈ Finset.Icc 1 (lowBandL N C), (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖lowShellOracleBlock evalL N p.1 h (lowBandL N C) p.2 (cubicBlockLength N p.1) -
            lowShellTaylorBlock N p.1 h (lowBandL N C) p.2 (cubicBlockLength N p.1)‖ ≤
      1 / (N : ℝ))
    (hMid : ∑ h ∈ Finset.Icc 1 (cubicCutoff N), (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖cubicShellOracleBlock evalM N p.1 h p.2 (cubicBlockLength N p.1) -
            cubicShellTaylorBlock N p.1 h p.2 (cubicBlockLength N p.1)‖ ≤
      1 / (N : ℝ)) :
    |lowMidOracle C ωL ωM evalL evalM N Y - lowMidTaylor C ωL ωM N Y| ≤ 2 / (N : ℝ) := by
  unfold lowMidOracle lowMidTaylor
  rw [← Complex.sub_re]
  refine (Complex.abs_re_le_norm _).trans ?_
  have hM := weighted_diff_le (Finset.Icc 1 (cubicCutoff N)) (cubicDyadicBlocks N Y) ωM
    (fun h => 1 / (h : ℝ) ^ 2) hωM
    (fun h p => cubicShellOracleBlock evalM N p.1 h p.2 (cubicBlockLength N p.1))
    (fun h p => cubicShellTaylorBlock N p.1 h p.2 (cubicBlockLength N p.1))
  have hL := weighted_diff_le (Finset.Icc 1 (lowBandL N C)) (cubicDyadicBlocks N Y) ωL
    (fun h => 1 / (h : ℝ) ^ 2) hωL
    (fun h p => lowShellOracleBlock evalL N p.1 h (lowBandL N C) p.2 (cubicBlockLength N p.1))
    (fun h p => lowShellTaylorBlock N p.1 h (lowBandL N C) p.2 (cubicBlockLength N p.1))
  calc _ = ‖((∑ h ∈ Finset.Icc 1 (cubicCutoff N), ωM h *
        ∑ p ∈ cubicDyadicBlocks N Y,
          cubicShellOracleBlock evalM N p.1 h p.2 (cubicBlockLength N p.1)) -
        ∑ h ∈ Finset.Icc 1 (cubicCutoff N), ωM h *
        ∑ p ∈ cubicDyadicBlocks N Y,
          cubicShellTaylorBlock N p.1 h p.2 (cubicBlockLength N p.1)) +
      ((∑ h ∈ Finset.Icc 1 (lowBandL N C), ωL h *
        ∑ p ∈ cubicDyadicBlocks N Y,
          lowShellOracleBlock evalL N p.1 h (lowBandL N C) p.2 (cubicBlockLength N p.1)) -
        ∑ h ∈ Finset.Icc 1 (lowBandL N C), ωL h *
        ∑ p ∈ cubicDyadicBlocks N Y,
          lowShellTaylorBlock N p.1 h (lowBandL N C) p.2 (cubicBlockLength N p.1))‖ := by
        congr 1; ring
    _ ≤ _ := (norm_add_le _ _).trans (add_le_add hM hL)
    _ ≤ 1 / (N : ℝ) + 1 / (N : ℝ) := add_le_add hMid hLow
    _ = 2 / (N : ℝ) := by ring

/-- Polylogarithmic factors are absorbed by any power of `N`. -/
theorem polylog_absorb (k : ℕ) (η : ℝ) (hη : 0 < η) :
    ∃ N₀ : ℝ, 1 ≤ N₀ ∧ ∀ N : ℕ, N₀ ≤ (N : ℝ) →
      (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ k ≤ (N : ℝ) ^ (3 / 10 + η) := by
  obtain ⟨N₀, h1, h⟩ := polylog_add_one_le_rpow k η hη
  refine ⟨N₀, h1, fun N hN => ?_⟩
  have hN0 : (0 : ℝ) < N := by linarith
  have := h N hN
  rw [Real.rpow_add hN0]
  exact mul_le_mul_of_nonneg_left (by linarith) (Real.rpow_nonneg hN0.le _)

/-- **Low + mid regime.**  Given the two evaluator families (the hypotheses closing the low and
middle bands; `FL` is closed by `lowQuadEval` once its bit cost is packaged, `FM` by the Hiary cubic
evaluator, `midEvaluatorFamily_of_paper`) and weights with `‖ω_h‖ ≤ 1/h²`, the Taylor-block low+mid
contribution is approximable to `2/N` at cost `N^{3/10+η}`. -/
theorem lowMid_env (C : ℕ) (FL : LowEvaluatorFamily C) (FM : MidEvaluatorFamily)
    (ωL ωM : ℕ → ℕ → ℂ)
    (hωL : ∀ N, 2 ^ 36 ≤ N → ∀ h ∈ Finset.Icc 1 (lowBandL N C), ‖ωL N h‖ ≤ 1 / (h : ℝ) ^ 2)
    (hωM : ∀ N, 2 ^ 36 ≤ N → ∀ h ∈ Finset.Icc 1 (cubicCutoff N), ‖ωM N h‖ ≤ 1 / (h : ℝ) ^ 2) :
    ApproxEnv (fun N => lowMidTaylor C (ωL N) (ωM N) N (paramY N)) 2 := by
  intro η hη
  obtain ⟨Ns, hNs, hspec⟩ := lowBandL_spec C
  obtain ⟨Na, hNa1, hNa⟩ := polylog_absorb (C + 2 + FL.j) η hη
  obtain ⟨Nb, hNb1, hNb⟩ := polylog_absorb (2 + FM.j) η hη
  refine ⟨fun N => lowMidOracle C (ωL N) (ωM N) (FL.eval N) (FM.eval N) N (paramY N),
    fun N => (((lowBandL N C : ℝ) * ((cubicDyadicBlocks N (paramY N)).card : ℝ)) *
        ((672 * lowBandL N C + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ)) * FL.cost N +
      ((cubicCutoff N : ℝ) * ((cubicDyadicBlocks N (paramY N)).card : ℝ)) *
        ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ) * FM.cost N,
    300000 * FL.K0 + 300000 * FM.K0, max (Ns : ℝ) (max Na Nb), fun N hN => ?_⟩
  have hNsN : Ns ≤ N := by
    have := (le_max_left _ _).trans hN
    exact_mod_cast this
  have hN36 : 2 ^ 36 ≤ N := hNs.trans hNsN
  obtain ⟨hL1, hLN, hLH, hLc⟩ := hspec N hNsN
  have hY := one_le_paramY hN36
  have hYN := paramY_le hN36
  have hNa' : Na ≤ (N : ℝ) := (le_max_left _ _).trans ((le_max_right _ _).trans hN)
  have hNb' : Nb ≤ (N : ℝ) := (le_max_right _ _).trans ((le_max_right _ _).trans hN)
  have hN0 : (0 : ℝ) < N := by
    have : (0 : ℝ) < (2 : ℝ) ^ 36 := by norm_num
    have h2 : ((2 ^ 36 : ℕ) : ℝ) ≤ N := by exact_mod_cast hN36
    push_cast at h2
    linarith
  refine ⟨?_, ?_⟩
  · refine (lowMid_value_error_le C (ωL N) (ωM N) (FL.eval N) (FM.eval N) N (paramY N)
      (hωL N hN36) (hωM N hN36)
      (FL.oracle_error_le_inv N (paramY N) hN36 hY hLH)
      (FM.oracle_error_le_inv N (paramY N) hN36 hY hYN)).trans ?_
    exact le_refl _
  · have h1 := FL.low_cost_le N (paramY N) hN36 hYN hLc
    have h2 := FM.mid_cost_le N (paramY N) hN36 hYN
    have h3 := hNa N hNa'
    have h4 := hNb N hNb'
    have hK1 : 0 ≤ 300000 * FL.K0 := mul_nonneg (by norm_num) FL.hK0
    have hK2 : 0 ≤ 300000 * FM.K0 := mul_nonneg (by norm_num) FM.hK0
    calc _ ≤ 300000 * FL.K0 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ (C + 2 + FL.j) +
          300000 * FM.K0 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ (2 + FM.j) :=
          add_le_add h1 h2
      _ = 300000 * FL.K0 * ((N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ (C + 2 + FL.j)) +
          300000 * FM.K0 * ((N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ (2 + FM.j)) := by ring
      _ ≤ 300000 * FL.K0 * (N : ℝ) ^ (3 / 10 + η) + 300000 * FM.K0 * (N : ℝ) ^ (3 / 10 + η) :=
          add_le_add (mul_le_mul_of_nonneg_left h3 hK1) (mul_le_mul_of_nonneg_left h4 hK2)
      _ = _ := by ring

/-! ### High band: the certificate at the common parameters -/

/-- The high-band target: small columns `a < X₀` through `splineBernS`, plus the large-column
band harmonic sums over `X₀ ≤ a ≤ Y`, at the common parameters.  This is exactly the object the
certificate approximates. -/
noncomputable def highTarget (N : ℕ) : ℝ :=
  ((-2 * Real.pi ^ 2) * (splineBernS 0 1 N (paramX0 N - 1) : ℝ)) +
    ∑ a ∈ Finset.Icc (paramX0 N) (paramY N),
      ∑ j ∈ Finset.range (highBandFiniteBandCount N),
        highBandColumnBandHarmonicSum N a (paramH N) j

/-- **High regime at the common parameters** (`A = X₀`, `Y`, `H = N^{1/15}`).  The only premise is
the external single-call `minFac` machine (`HighBandMinFacMachine`, `HighBandSubexponentialBitTime`),
to be removed by the companion port (roadmap §5).  `Cword`, `Cwide` are the certificate's
operand-word-width constants, which the final runtime budget (WP6) must instantiate. -/
theorem high_env (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time) (Cword Cwide : ℕ) :
    ApproxEnv highTarget 2 := by
  intro η hη
  obtain ⟨C_time, C_machine, C_work, C_cache, C_total, N₀, -, -, -, -, hCt, hN₀, -, hmain⟩ :=
    highBand_splineBernS_and_spectral_large_column_total_bit_time_certificate
      M hTime η hη Cword Cwide
  have key : ∀ N : ℕ, max N₀ (2 ^ 36) ≤ (N : ℝ) → ∃ a k : ℝ,
      |a - highTarget N| ≤ 2 / (N : ℝ) ∧ k ≤ C_total * (N : ℝ) ^ (3 / 10 + η) := by
    intro N hN
    have hN₀' : N₀ ≤ (N : ℝ) := (le_max_left _ _).trans hN
    have hN36 : 2 ^ 36 ≤ N := by
      have h2 : ((2 ^ 36 : ℕ) : ℝ) ≤ N := by
        have := (le_max_right N₀ (2 ^ 36)).trans hN
        exact_mod_cast this
      exact_mod_cast h2
    obtain ⟨err, h1, h2, -, -, h5⟩ := hmain N (paramY N) (paramX0 N) (paramH N) hN₀'
      (one_le_paramY hN36) (paramY_pow30_le hN36) (one_le_paramX0 hN36)
      (paramX0_le_paramY hN36) (paramH_ge N)
    refine ⟨((-2 * Real.pi ^ 2) * (splineBernS 0 1 N (paramX0 N - 1) : ℝ)) +
        highBandEtaSpectralCachedPairApproxSum N (paramY N) (paramX0 N) (paramH N)
          (highBandEtaSpectralCanonicalKernelCachedTables N), _, ?_, h5⟩
    unfold highTarget
    rw [show _ - _ = -err by linarith [h1], abs_neg]
    exact h2
  choose! a k hak using key
  exact ⟨a, k, C_total, max N₀ (2 ^ 36), fun N hN => hak N hN⟩

/-! ### Forest: the charge at the common parameters -/

theorem one_le_paramP {N : ℕ} (hN : 2 ^ 36 ≤ N) : 1 ≤ paramP N := by
  have hb2 := two_le_paramB hN
  unfold paramP
  apply Nat.le_floor
  push_cast
  exact one_le_pow₀ (by linarith)

open Sladkey in
/-- **Forest cost row at `P = paramP N`.**  `lowSide_charge_at_balance` with the hypotheses
`P ≤ N^{4/15}` and `1 ≤ P` discharged by the parameter set.  The leaf and spine hypotheses
`hLeaves`, `hSpines` are *not* discharged: they are the open WP2 items (link `weightedRunLow`'s
fallback leaves to `hLeaves`; supply `hSpines` from `Sladkey/Surv*`).  The charge bounds spine
length, not node count: a node-count-versus-spine-length lemma is also still missing (WP2(b)). -/
theorem forest_charge_at_params (N : ℕ) (hN : 2 ^ 36 ≤ N) (C : ℕ) (root : ℕ → Node)
    (S : Finset (ℕ × List Bool))
    (hLeaves : ∀ x ∈ S, ∃ M r w,
      pathNode N C (root x.1) x.2 = some M ∧ step N C M = .leaf (.fallback r) w)
    (hs : ∀ x ∈ S, 1 ≤ x.1)
    (length : (ℕ × List Bool) → ℕ)
    (hSpines : ∀ x ∈ lowProductFallbackSet (paramP N) S,
      ∃ F k, length x = k ∧
        ((0 < F.p ∧ 0 < F.q ∧ F.p ≤ F.q ∧ nodeF x = spineW F false k ∧
            ((spineW F false k).D : ℝ) ≤ 62 / 100 * (N : ℝ) ^ (1 / 3 : ℝ)) ∨
         (0 < F.p ∧ 0 < F.q ∧ F.q ≤ F.p ∧ nodeF x = spineW F true k ∧
            ((spineW F true k).D : ℝ) ≤ 62 / 100 * (N : ℝ) ^ (1 / 3 : ℝ)))) :
    (∑ x ∈ lowProductFallbackSet (paramP N) S, (length x : ℝ)) ≤
      4 * (N : ℝ) ^ (3 / 10 : ℝ) * (1 + Real.log (N : ℝ) / 2) :=
  lowSide_charge_at_balance N C root S (paramP N) hLeaves hs (one_le_paramP hN)
    (N : ℝ) (by exact_mod_cast (show 1 ≤ N by omega)) (paramP_le_rpow (by omega)) length hSpines

/-! ### Open obligations, each a named `sorry` with the work package that closes it -/

/-- Exact column sums `∑_{x ≤ Y} ∑_{y ≤ N/x} (N - xy)` over the Fourier range of columns. -/
noncomputable def colsVal (N : ℕ) : ℤ :=
  ∑ x ∈ Finset.Icc 1 (paramY N), ∑ y ∈ Finset.Icc 1 (N / x), Wt N ((x : ℤ) * (y : ℤ))

/-- The integer-arithmetic correction between the head value of the cut identity and the column
sums: the polygon below the terminal line of slope `P + 1`, the middle block `S₂`, and the strips of
the roots `a ≤ P`, together with the column overlap at `Y`.  Defined as the difference; its content
is the obligation `corr_env` (everything in it is a closed form, but nobody has written the formula
down: `Paired.genS1_add_S3G_eq_head` is the starting point). -/
noncomputable def corrVal (N : ℕ) : ℤ := headVal N - colsVal N

/-- The Fourier-side elementary remainder: column sums minus the high-band target minus the
low/mid Taylor contribution.  Defined as the difference; its content is the obligation `elem_env`
(harmonic-number terms `N² H_A − N A + A(A+1)/12` from `HigherSplineMain`, the central mode, the
weight partition and the identification of the Taylor blocks with the shell sums). -/
noncomputable def elemVal (C : ℕ) (ωL ωM : ℕ → ℕ → ℂ) (N : ℕ) : ℝ :=
  (colsVal N : ℝ) - highTarget N - lowMidTaylor C (ωL N) (ωM N) N (paramY N)

theorem two_mul_le_paramY_pred_cube {N : ℕ} (hN : 2 ^ 36 ≤ N) :
    2 * N ≤ (paramY N - 1) ^ 3 := by
  have hb2 := two_le_paramB hN
  have hb0 : 0 < paramB N := by linarith
  set b := paramB N with hb
  have hY1 := one_le_paramY hN
  have hlt : N / (paramP N + 1) < (paramY N + 1) * (paramY N + 1) := Nat.lt_succ_sqrt _
  have hlt2 : N < (paramY N + 1) * (paramY N + 1) * (paramP N + 1) :=
    (Nat.div_lt_iff_lt_mul (Nat.succ_pos _)).1 hlt
  have hltR : (N : ℝ) < ((paramY N : ℝ) + 1) * ((paramY N : ℝ) + 1) * ((paramP N : ℝ) + 1) := by
    exact_mod_cast hlt2
  have hP : (paramP N : ℝ) + 1 ≤ b ^ 8 + 1 := by have := paramP_le N (by omega); linarith
  have hY0 : (0 : ℝ) ≤ (paramY N : ℝ) := Nat.cast_nonneg _
  set v := b ^ 8 with hv
  set u := b ^ 11 with hu
  have hv256 : (256 : ℝ) ≤ v := by
    calc (256 : ℝ) = 2 ^ 8 := by norm_num
      _ ≤ b ^ 8 := pow_le_pow_left₀ (by norm_num) hb2 8
  have hu8 : 8 * v ≤ u := by
    have : u = b ^ 3 * v := by rw [hu, hv]; ring
    rw [this]
    have : (8 : ℝ) ≤ b ^ 3 := by
      calc (8 : ℝ) = 2 ^ 3 := by norm_num
        _ ≤ b ^ 3 := pow_le_pow_left₀ (by norm_num) hb2 3
    nlinarith
  have hN30 : (N : ℝ) = v * u ^ 2 := by
    rw [← paramB_pow30 N, hu, hv]; ring
  have hu0 : 0 < u := by positivity
  have hv0 : 0 < v := by positivity
  have h09 : 9 / 10 * u ≤ (paramY N : ℝ) + 1 := by
    by_contra hcon
    have hcon := not_le.mp hcon
    have hsq : ((paramY N : ℝ) + 1) * ((paramY N : ℝ) + 1) < (9 / 10 * u) * (9 / 10 * u) :=
      mul_self_lt_mul_self (by linarith) hcon
    have h1 : v * u ^ 2 < ((paramY N : ℝ) + 1) * ((paramY N : ℝ) + 1) * (v + 1) := by
      calc v * u ^ 2 = (N : ℝ) := hN30.symm
        _ < ((paramY N : ℝ) + 1) * ((paramY N : ℝ) + 1) * ((paramP N : ℝ) + 1) := hltR
        _ ≤ _ := mul_le_mul_of_nonneg_left hP (by positivity)
    nlinarith [mul_pos hu0 hu0, hv256]
  have hu20 : (20 : ℝ) ≤ u := by nlinarith
  have h08 : 8 / 10 * u ≤ (paramY N : ℝ) - 1 := by linarith
  have hcube : (8 / 10 * u) ^ 3 ≤ ((paramY N : ℝ) - 1) ^ 3 :=
    pow_le_pow_left₀ (by positivity) h08 3
  have hfin : (2 * N : ℝ) ≤ ((paramY N : ℝ) - 1) ^ 3 := by
    rw [hN30]
    nlinarith [mul_pos hu0 hu0, mul_pos hv0 hu0]
  have : ((2 * N : ℕ) : ℝ) ≤ (((paramY N - 1 : ℕ) ^ 3 : ℕ) : ℝ) := by
    push_cast
    rw [Nat.cast_sub hY1]
    push_cast
    linarith
  exact_mod_cast this

/-- **Seam 2 (WP1): the top loop runs to the column `Y` after `K = P` roots.**  For every
`1 ≤ a ≤ P`, `x_min < ⌊√(N/(a+1))⌋ < ⌊√N⌋`, so `genTopLoop` never stops early and its last column is
`⌊√(N/(P+1))⌋ = paramY N`.  (Proved.)  What remains of seam 2 is the formula for `corrVal`. -/
theorem topLoop_runs_to_column_Y (N : ℕ) (hN : 2 ^ 36 ≤ N) :
    ∀ a ∈ Finset.Icc 1 (paramP N),
      xMinOf N < Nat.sqrt (N / (a + 1)) ∧ Nat.sqrt (N / (a + 1)) < Nat.sqrt N := by
  intro a ha
  obtain ⟨ha1, haP⟩ := Finset.mem_Icc.mp ha
  have hY1 := one_le_paramY hN
  constructor
  · have h1 : xMinOf N ≤ paramY N - 1 :=
      (min_le_left _ _).trans (Sladkey.ceilCubeRoot_le_of_cube _ _ (two_mul_le_paramY_pred_cube hN))
    have h2 : paramY N ≤ Nat.sqrt (N / (a + 1)) :=
      Nat.sqrt_le_sqrt (Nat.div_le_div_left (by omega) (Nat.succ_pos _))
    omega
  · rw [Nat.sqrt_lt']
    have hs : N < (Nat.sqrt N + 1) ^ 2 := by
      have := Nat.lt_succ_sqrt' N; simpa using this
    have hs3 : 3 ≤ Nat.sqrt N := by
      have : 3 ^ 2 ≤ N := by
        have : (2 : ℕ) ^ 36 ≤ N := hN
        calc 3 ^ 2 ≤ 2 ^ 36 := by norm_num
          _ ≤ N := this
      exact Nat.le_sqrt'.2 this
    have h2 : N / (a + 1) ≤ N / 2 := Nat.div_le_div_left (by omega) (by norm_num)
    have : N / 2 < Nat.sqrt N ^ 2 := by
      by_contra hcon
      have hcon := not_lt.mp hcon
      have h3 : N / 2 * 2 ≤ N := Nat.div_mul_le_self N 2
      nlinarith [hs, hs3, hcon, h3]
    omega

/-- **WP1 seam 2 / WP6: the head-to-column correction is evaluable.**  Exact (error 0); cost is
`P = N^{4/15}` strip closed forms plus one polygon, so `N^{4/15+o(1)}` bit operations. -/
theorem corr_env : ApproxEnv (fun N => (corrVal N : ℝ)) 0 := by
  sorry

/-- **WP3 + WP4 (+ high-band bridge): the Fourier column identity.**  The column sums over `a ≤ Y`
equal the high-band target (which already contains the `a < X₀` small columns through
`splineBernS`) plus the low/mid Taylor contribution plus an elementary remainder.  This is the
single statement that needs the weight partition `ω_low + ω_mid + high weights = 1/h²` with matching
`H`, the column range `A = X₀` consistent in all three ledgers, and the Taylor-block identification.
The remainder is elementary (harmonic numbers, central mode), evaluable exactly. -/
theorem elem_env (C : ℕ) (ωL ωM : ℕ → ℕ → ℂ) : ApproxEnv (elemVal C ωL ωM) 0 := by
  sorry

/-- **Elementary closed form (WP1/WP6).**  `∑_{x,y ≤ √N} (N - xy) = N s² − (s(s+1)/2)²`, `s = ⌊√N⌋`. -/
theorem square_env : ApproxEnv (fun N => (squareVal N : ℝ)) 0 := by
  sorry

/-- **WP2: the forest value is evaluable exactly at cost `N^{3/10+o(1)}`.**  Needs the leaf and
spine hypotheses of `forest_charge_at_params`, the node-count-versus-spine-length lemma, the bridge
from `truncRoots` to `weightedRunLow` (`TruncMatchesWeightedRun`), and the units conversion of
branch-length charge to bit operations. -/
theorem forest_env (Cn fuelN : ℕ → ℕ) :
    ApproxEnv (fun N => (forestVal N (Cn N) (fuelN N) : ℝ)) 0 := by
  sorry

open Paired Sladkey in
/-- **WP2(a), undecided.**  The spec-level framework (`Paired.truncRun`, used by
`cumSum_cutoff_split`) and the executed framework (`Sladkey.weightedRunLow`) agree on the low
value for every emitted root.  Not known whether it is true as stated (strip handling differs);
whichever of the two frameworks is kept as primary, one direction has to be proved. -/
def TruncMatchesWeightedRun (N C fuel : ℕ) : Prop :=
  ∀ M ∈ (topRoots N).2,
    (truncRun (Wt N) N C (paramP N) fuel M).1 = weightedRunLow N C (paramP N) fuel M

/-! ### The assembled theorem -/

theorem ApproxEnv.congr {v w : ℕ → ℝ} {c : ℝ} (hv : ApproxEnv v c) (N₁ : ℕ)
    (h : ∀ N : ℕ, N₁ ≤ N → v N = w N) : ApproxEnv w c := by
  intro η hη
  obtain ⟨a, k, C, N₀, hh⟩ := hv η hη
  refine ⟨a, k, C, max N₀ (N₁ : ℝ), fun N hN => ?_⟩
  have hN1 : N₁ ≤ N := by exact_mod_cast (le_max_right _ _).trans hN
  rw [← h N hN1]
  exact hh N ((le_max_left _ _).trans hN)

/-- **The `3/10` theorem, assembled.**  Hypotheses are exactly the external premises:
the single-call `minFac` machine (`M`, `hTime`), the two evaluator families `FL`, `FM` with weights
`‖ω_h‖ ≤ 1/h²`, the root-data certificate `hcert` (WP2(c)), and the cut-residual evaluator `hcut`,
which is the open 4/15 problem and has no proof anywhere in the repository.  Every other gap is a
`sorry` in this file (`#print axioms` shows them).  Conclusion: for every `η > 0`, the Hoying sum is
the nearest integer to a quantity computed at cost `N^{3/10+η}` (in the mixed regime units; WP6). -/
theorem three_tenths_main
    (M : HighBandMinFacMachine) (hTime : HighBandSubexponentialBitTime M.machine.time)
    (Cword Cwide : ℕ)
    (C : ℕ) (FL : LowEvaluatorFamily C) (FM : MidEvaluatorFamily) (ωL ωM : ℕ → ℕ → ℂ)
    (hωL : ∀ N, 2 ^ 36 ≤ N → ∀ h ∈ Finset.Icc 1 (lowBandL N C), ‖ωL N h‖ ≤ 1 / (h : ℝ) ^ 2)
    (hωM : ∀ N, 2 ^ 36 ≤ N → ∀ h ∈ Finset.Icc 1 (cubicCutoff N), ‖ωM N h‖ ≤ 1 / (h : ℝ) ^ 2)
    (Cn fuelN : ℕ → ℕ)
    (hcert : ∀ N, 2 ^ 36 ≤ N → ∀ M ∈ (topRoots N).2,
      Paired.TruncCert N (Cn N) (paramP N) (fuelN N) M)
    (cCut : ℝ) (hcut : ApproxEnv (fun N => (cutVal N (Cn N) (fuelN N) : ℝ)) cCut) :
    ∀ η : ℝ, 0 < η → ∃ (Ahat cost : ℕ → ℝ) (C₁ N₀ : ℝ), ∀ n : ℕ, N₀ ≤ (n : ℝ) + 1 →
      (hoyingSum n : ℤ) = round (Ahat (n + 1)) ∧ cost (n + 1) ≤ C₁ * ((n : ℝ) + 1) ^ (3 / 10 + η) := by
  have hexact : ∀ N : ℕ, 2 ^ 36 ≤ N →
      (2 * (elemVal C ωL ωM N + (corrVal N : ℝ) + (forestVal N (Cn N) (fuelN N) : ℝ) +
          (cutVal N (Cn N) (fuelN N) : ℝ) + highTarget N +
          lowMidTaylor C (ωL N) (ωM N) N (paramY N)) + -(squareVal N : ℝ)) = R (N : ℝ) := by
    intro N hN
    rw [R_cutoff_decomposition N (Cn N) (fuelN N) (by omega) (hcert N hN)]
    unfold elemVal corrVal
    push_cast
    ring
  have hTot := ((((((elem_env C ωL ωM).add corr_env).add (forest_env Cn fuelN)).add hcut).add
      (high_env M hTime Cword Cwide)).add (lowMid_env C FL FM ωL ωM hωL hωM)).const_mul 2 |>.add
    square_env.neg
  have hR := hTot.congr (2 ^ 36) (fun N hN => hexact N hN)
  intro η hη
  obtain ⟨a, k, C₁, N₁, hh⟩ := hR η hη
  set c : ℝ := |(2 : ℝ)| * (0 + 0 + 0 + cCut + 2 + 2) + 0 with hc
  refine ⟨a, k, C₁, max N₁ (max (4 * |c| + 1) 1), fun n hn => ?_⟩
  have hN1 : N₁ ≤ ((n + 1 : ℕ) : ℝ) := by push_cast; exact (le_max_left _ _).trans hn
  have hNc : 4 * |c| + 1 ≤ ((n + 1 : ℕ) : ℝ) := by
    push_cast; exact (le_max_left _ _).trans ((le_max_right _ _).trans hn)
  obtain ⟨he, hk⟩ := hh (n + 1) hN1
  refine ⟨?_, by simpa using hk⟩
  apply (round_eq_hoyingSum_of_R n (a (n + 1)) _).symm
  have hNpos : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by linarith [abs_nonneg c]
  have h1 : |a (n + 1) - R (((n + 1 : ℕ) : ℝ))| ≤ c / ((n + 1 : ℕ) : ℝ) := he
  have h2 : c / ((n + 1 : ℕ) : ℝ) < 1 / 4 := by
    rw [div_lt_iff₀ hNpos]
    nlinarith [le_abs_self c]
  push_cast at h1 h2 ⊢
  linarith

end FinalAssembly
end ThreeTen
end DirichletDivisor
