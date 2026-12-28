import DirichletDivisor.RealOutput
import DirichletDivisor.BlockCost
import DirichletDivisor.LocalStage

set_option linter.style.whitespace false

namespace DirichletDivisor

open Finset

/-! # Bridge: the single program run `AlgProgram` and the analytic ledger

`AlgProgram.Ahat` (cost track: `Program`, `BlockCost`, `LocalStage`) and the analytic theorem
`hoyingSum_eq_round_quad_real` (error track: `DualQuad`, `RealOutput`) were two separate
developments linked only by the hypothesis `L.Ahat = P.Ahat A` with an undischarged
`LedgerClaims`.  This file removes that hypothesis: for the dual cutoff
`M = Mn 3 n = ⌊Mpar 3 N⌋` (which lies in `[tailM0 N, 2 tailM0 N]`), if the program's oracle `f`
returns the negated computed dual terms and its local stage returns numerical values for the
smooth main integral and the correction sum, then `hoyingSum n = round (P.Ahat 3 n)`.
Block stage is the exact pair sum (`BlkValSpec`), as in `Program`. -/

/-- With `A = 3`, `M = ⌊Mpar 3 N⌋` satisfies `M₀ ≤ M ≤ 2 M₀` for `N ≥ 2^65536`. -/
theorem Mn_three_bounds (n : ℕ) (hN : (2 : ℝ) ^ 65536 ≤ (n : ℝ) + 1) :
    tailM0 ((n : ℝ) + 1) ≤ (Mn 3 n : ℝ) ∧ (Mn 3 n : ℝ) ≤ 2 * tailM0 ((n : ℝ) + 1) := by
  set N : ℝ := (n : ℝ) + 1 with hNdef
  have hN0 : 0 < N := lt_of_lt_of_le (by positivity) hN
  have hl := log_ge_45000 N hN
  have hr : 1 ≤ N ^ (5 / 14 : ℝ) :=
    Real.one_le_rpow (le_trans (one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2) |>.trans' (by norm_num)) hN) (by norm_num)
  have hl4 : (45000 : ℝ) ^ 4 ≤ Real.log N ^ 4 := pow_le_pow_left₀ (by norm_num) hl 4
  have hMp : Mpar 3 N = 6561 / 4 * (N ^ (5 / 14 : ℝ) * Real.log N ^ 4) := by
    rw [Mpar_eq 3 N hN0]; unfold Ppar; ring
  have hM0 : tailM0 N = 1024 * (N ^ (5 / 14 : ℝ) * Real.log N ^ 4) := by
    unfold tailM0; ring
  have hX : (45000 : ℝ) ^ 4 ≤ N ^ (5 / 14 : ℝ) * Real.log N ^ 4 := by nlinarith
  have hfl := Nat.floor_le (show 0 ≤ Mpar 3 N by rw [hMp]; positivity)
  have hfl2 := Nat.lt_floor_add_one (Mpar 3 N)
  unfold Mn
  rw [← hNdef] at *
  constructor <;> [skip; skip] <;> nlinarith [hX]

/-- **The program's output rounds to the Hoying sum**, with the analytic ledger discharged.

For one `n` with `N = n+1 ≥ 2^65536`: `H = N^{9/28}`, and the program run `P` is wired to the
analytic objects of `RealOutput`:
* `P.f n m = -(O.comp (m-1)) / d m` for `1 ≤ m ≤ M` (dual oracle returns the negated computed
  dual term; `d m ≥ 1` so the division is exact),
* the block stage is the exact pair sum (`hblk : BlkValSpec`),
* the local stage returns `Jhat + Chat`, numerical values of the smooth main integral and of the
  correction sum, within `EJ`, `EC`.
Then `hoyingSum n = round (P.Ahat 3 n)`.  No `LedgerClaims` and no `L.Ahat = P.Ahat` needed. -/
theorem program_round_eq_hoyingSum (ci : CitedInputs) (P : AlgProgram) (N0 : ℝ) (hN0 : 2 ≤ N0)
    (hblk : BlkValSpec P 3 N0) (n : ℕ) (hn : N0 ≤ (n : ℝ) + 1)
    (H sigh ε εQ εφ Jhat Chat EJ EC : ℝ)
    (hH : H = ((n : ℝ) + 1) ^ (9 / 28 : ℝ))
    (hN : 2 ^ 65536 ≤ n + 1)
    (hsig0 : 0 ≤ sigh) (hsig1 : sigh ≤ 1)
    (hsigε : |etaVar - sigh| ≤ ε)
    (hεQ0 : 0 ≤ εQ) (hεφ0 : 0 ≤ εφ)
    (hquad : (1 + εφ) * εQ + 2 * εφ ≤ (((n : ℝ) + 1) ^ 5)⁻¹)
    (O : FsQuadOracle (parS (n + 1) H sigh) (parL (n + 1) H) (Mn 3 n) εQ εφ)
    (hσbud : H ^ 2 * ε * (1 + Real.log (2 * ((n : ℝ) + 1))) / 8
      ≤ 2 ^ 58 * (((n : ℝ) + 1) ^ 4)⁻¹)
    (hJ : |Jhat - ∫ u in (-1 : ℝ)..1,
      eta u * voronoiP ((parS (n + 1) H sigh + parL (n + 1) H * u) ^ 2)| ≤ EJ)
    (hC : |Chat - corrSum (parS (n + 1) H sigh) (parL (n + 1) H) (parK (n + 1) H sigh)| ≤ EC)
    (hJC : EJ + EC ≤ 2 ^ 58 * (((n : ℝ) + 1) ^ 4)⁻¹)
    (hf : ∀ m ∈ Icc 1 (Mn 3 n), P.f n m = -(O.comp (m - 1)) / (d m : ℝ))
    (hloc : (P.loc n).1 = Jhat + Chat) :
    (hoyingSum n : ℤ) = round (P.Ahat 3 n) := by
  have hN' : (2 : ℝ) ^ 65536 ≤ (n : ℝ) + 1 := by exact_mod_cast hN
  obtain ⟨hM1, hM2⟩ := Mn_three_bounds n hN'
  rw [AlgProgram.Ahat_eq P 3 (by norm_num) N0 hN0 hblk n hn, hloc]
  have hsum : ∑ m ∈ Icc 1 (Mn 3 n), (d m : ℝ) * P.f n m
      = -∑ j ∈ Finset.range (Mn 3 n), O.comp j := by
    have e1 : ∑ m ∈ Icc 1 (Mn 3 n), (d m : ℝ) * P.f n m
        = ∑ m ∈ Icc 1 (Mn 3 n), -(O.comp (m - 1)) := by
      refine Finset.sum_congr rfl fun m hm => ?_
      have hd : (d m : ℝ) ≠ 0 := by
        have : 0 < d m := by
          unfold d
          exact Finset.card_pos.2 ⟨1, Nat.mem_divisors.2 ⟨one_dvd _, by
            have := (Finset.mem_Icc.1 hm).1; omega⟩⟩
        exact_mod_cast this.ne'
      rw [hf m hm]
      field_simp
    rw [e1, Finset.sum_neg_distrib, show Icc 1 (Mn 3 n) = Ico 1 (Mn 3 n + 1) from rfl,
      Finset.sum_Ico_eq_sum_range]
    simp [add_comm]
  rw [hsum]
  have := hoyingSum_eq_round_quad_real ci n H sigh ε εQ εφ Jhat Chat EJ EC (Mn 3 n) hH hN hsig0
    hsig1 hsigε hM1 hM2 hεQ0 hεφ0 hquad O hσbud hJ hC hJC
  rw [this]
  congr 1
  ring

/-- Exact value of the block stage (the pair sum over `X0 < ab ≤ M`). -/
noncomputable def blkExact (P : AlgProgram) (A : ℝ) (n : ℕ) : ℝ :=
  ∑ p ∈ ((Icc 1 (Mn A n)) ×ˢ (Icc 1 (Mn A n))).filter
      (fun p => p.1 ≤ p.2 ∧ X0n n < p.1 * p.2 ∧ p.1 * p.2 ≤ Mn A n), P.f n (p.1 * p.2)

/-- `Ahat` with an inexact block stage: exact value plus `2 (blk − blkExact)`. -/
theorem AlgProgram.Ahat_eq_approx (P : AlgProgram) (A : ℝ) (hA : 0 ≤ A) (n : ℕ)
    (hn : 2 ≤ (n : ℝ) + 1) :
    P.Ahat A n = ∑ m ∈ Icc 1 (Mn A n), (d m : ℝ) * P.f n m + (P.loc n).1
      + 2 * ((P.blk n).1 - blkExact P A n) := by
  have hXM : X0n n ≤ Mn A n := X0n_le_Mn A hA n hn
  have h1 := divisor_factorization (Mn A n) (P.f n)
  have hs := smallStage_val (P.f n) (P.c n) (X0n n)
  have hd := diagStage_val (P.f n) (P.c n) (Mn A n)
  have hsplit := pair_split (Mn A n) (X0n n) hXM (P.f n)
  have hse := small_pairs_eq (X0n n) (Mn A n) hXM (P.f n)
  unfold AlgProgram.Ahat blkExact
  rw [hs, hd]
  linarith [h1, hsplit, hse]

/-- **Round-off with an approximate block stage**: as `program_round_eq_hoyingSum`, but the block
stage need only be within `Eb` of the exact pair sum; `2 Eb` joins the error budget. -/
theorem program_round_eq_hoyingSum_approx (ci : CitedInputs) (P : AlgProgram) (n : ℕ)
    (H sigh ε εQ εφ Jhat Chat EJ EC Eb : ℝ)
    (hH : H = ((n : ℝ) + 1) ^ (9 / 28 : ℝ))
    (hN : 2 ^ 65536 ≤ n + 1)
    (hsig0 : 0 ≤ sigh) (hsig1 : sigh ≤ 1)
    (hsigε : |etaVar - sigh| ≤ ε)
    (hεQ0 : 0 ≤ εQ) (hεφ0 : 0 ≤ εφ)
    (hquad : (1 + εφ) * εQ + 2 * εφ ≤ (((n : ℝ) + 1) ^ 5)⁻¹)
    (O : FsQuadOracle (parS (n + 1) H sigh) (parL (n + 1) H) (Mn 3 n) εQ εφ)
    (hσbud : H ^ 2 * ε * (1 + Real.log (2 * ((n : ℝ) + 1))) / 8
      ≤ 2 ^ 58 * (((n : ℝ) + 1) ^ 4)⁻¹)
    (hJ : |Jhat - ∫ u in (-1 : ℝ)..1,
      eta u * voronoiP ((parS (n + 1) H sigh + parL (n + 1) H * u) ^ 2)| ≤ EJ)
    (hC : |Chat - corrSum (parS (n + 1) H sigh) (parL (n + 1) H) (parK (n + 1) H sigh)| ≤ EC)
    (hEb : |(P.blk n).1 - blkExact P 3 n| ≤ Eb)
    (hJC : EJ + EC + 2 * Eb ≤ 2 ^ 58 * (((n : ℝ) + 1) ^ 4)⁻¹)
    (hf : ∀ m ∈ Icc 1 (Mn 3 n), P.f n m = -(O.comp (m - 1)) / (d m : ℝ))
    (hloc : (P.loc n).1 = Jhat + Chat) :
    (hoyingSum n : ℤ) = round (P.Ahat 3 n) := by
  have hN' : (2 : ℝ) ^ 65536 ≤ (n : ℝ) + 1 := by exact_mod_cast hN
  have hn2 : 2 ≤ (n : ℝ) + 1 := le_trans two_le_two_pow_65536 hN'
  obtain ⟨hM1, hM2⟩ := Mn_three_bounds n hN'
  rw [AlgProgram.Ahat_eq_approx P 3 (by norm_num) n hn2, hloc]
  have hsum : ∑ m ∈ Icc 1 (Mn 3 n), (d m : ℝ) * P.f n m
      = -∑ j ∈ Finset.range (Mn 3 n), O.comp j := by
    have e1 : ∑ m ∈ Icc 1 (Mn 3 n), (d m : ℝ) * P.f n m
        = ∑ m ∈ Icc 1 (Mn 3 n), -(O.comp (m - 1)) := by
      refine Finset.sum_congr rfl fun m hm => ?_
      have hd : (d m : ℝ) ≠ 0 := by
        have : 0 < d m := by
          unfold d
          exact Finset.card_pos.2 ⟨1, Nat.mem_divisors.2 ⟨one_dvd _, by
            have := (Finset.mem_Icc.1 hm).1; omega⟩⟩
        exact_mod_cast this.ne'
      rw [hf m hm]
      field_simp
    rw [e1, Finset.sum_neg_distrib, show Icc 1 (Mn 3 n) = Ico 1 (Mn 3 n + 1) from rfl,
      Finset.sum_Ico_eq_sum_range]
    simp [add_comm]
  rw [hsum]
  have := hoyingSum_eq_round_quad_real ci n H sigh ε εQ εφ Jhat (Chat + 2 * ((P.blk n).1 - blkExact P 3 n))
    EJ (EC + 2 * Eb) (Mn 3 n) hH hN hsig0 hsig1 hsigε hM1 hM2 hεQ0 hεφ0 hquad O hσbud hJ
    (by
      have := abs_le.1 hC
      have h2 := abs_le.1 hEb
      rw [abs_le]; constructor <;> linarith [this.1, this.2, h2.1, h2.2])
    (by linarith)
  rw [this]
  congr 1
  ring

end DirichletDivisor
