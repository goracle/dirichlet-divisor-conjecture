module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

/-!
# A concrete block plan for the balanced dual region, with a counted cost

`Arch.lean` attaches an abstract `CostBound` to each evaluator. As stated, such a field is
satisfied by the zero function, so it does not tie cost to work. This file starts the repair for
the balanced region: the evaluator is a **concrete, explicitly defined set of primitive calls**,
its call count is **proved** from `Finset.card`, and the only assumption is a named per-call cost
hypothesis on the primitive (`FastBlocks`).

## The plan

Dual pairs `(n, k)` with `n k ≤ M` are covered, for rows `n ≤ √M` (the mirror half `k ≤ √M` is
the same plan with the roles swapped), by dyadic bands `k ∈ [2^b, 2^{b+1})`. In band `(n, b)`
the block length is

  `bandLen N n b = max 1 ⌊2^b (N n 2^b)^{-1/14}⌋`,

the largest length for which the 7th Taylor coefficient of `2√(N n k)` over a block is `O(1)`
(so a degree-6 polynomial phase represents the block). The band is cut into
`bandBlocks = ⌈2^b / bandLen⌉` blocks (`blockStart` gives their starts; `two_pow_le_cover`
says they cover the band).

## What is proved

* `bandBlocks_le`: every band has at most `2 (N n 2^b)^{1/14} + 1` blocks.
* `card_blockIndex_le`: the number of calls is at most
  `⌊√M⌋ · (log₂ M + 1) · (2 (N M)^{1/14} + 1)`.
* `card_blockIndex_threeTen`: for `M ≤ N^{2/5}` this is `≤ 3 N^{3/10} (log₂ M + 1)`.
* `planCost_threeTen`: under `FastBlocks` (each call costs `≤ C₀ (log N)^k`), the plan costs
  `≤ 9 C₀ N^{3/10} (log N)^{k+1}`.

## What is not proved here

* `FastBlocks` itself — fast evaluation of these degree-6 block sums. This is the open research
  primitive (`notes/old_notes/3-10_balanced_1d.md` §G–§I); it is an explicit hypothesis.
* Accuracy: that the block outputs (degree-6 Taylor phase, smooth amplitude) sum to the balanced
  dual target within `1/N`. That is the evaluator's accuracy obligation in `Arch.lean`.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace BlockPlan

open Finset

/-! ## The plan -/

/-- Block length in row `n`, dyadic band `b` (dual index `k ∈ [2^b, 2^{b+1})`). -/
noncomputable def bandLen (N n b : ℕ) : ℕ :=
  max 1 ⌊(2 : ℝ) ^ b * ((N : ℝ) * n * 2 ^ b) ^ (-(1 / 14 : ℝ))⌋₊

theorem one_le_bandLen (N n b : ℕ) : 1 ≤ bandLen N n b := le_max_left _ _

theorem bandLen_pos (N n b : ℕ) : 0 < bandLen N n b :=
  Nat.lt_of_lt_of_le Nat.zero_lt_one (one_le_bandLen N n b)

/-- Number of blocks in band `(n, b)`: `⌈2^b / bandLen⌉`. -/
noncomputable def bandBlocks (N n b : ℕ) : ℕ :=
  (2 ^ b + bandLen N n b - 1) / bandLen N n b

/-- Start of block `j` in band `(n, b)`. -/
noncomputable def blockStart (N n b j : ℕ) : ℕ :=
  2 ^ b + j * bandLen N n b

/-- The blocks of band `(n, b)` cover its `2^b` indices. -/
theorem two_pow_le_cover (N n b : ℕ) : 2 ^ b ≤ bandBlocks N n b * bandLen N n b := by
  have hL := bandLen_pos N n b
  have h := Nat.lt_div_mul_add (a := 2 ^ b + bandLen N n b - 1) hL
  unfold bandBlocks
  omega

/-- Rows `1 ≤ n ≤ ⌊√M⌋` and dyadic bands meeting `n k ≤ M`. -/
def rowBands (M : ℕ) : Finset (ℕ × ℕ) :=
  ((Icc 1 (Nat.sqrt M)) ×ˢ (range (Nat.log 2 M + 1))).filter
    (fun p => p.1 * 2 ^ p.2 ≤ M)

/-- The primitive calls of the plan: `(n, b, j)` is block `j` of band `(n, b)`. -/
noncomputable def blockIndex (N M : ℕ) : Finset (ℕ × ℕ × ℕ) :=
  (rowBands M).biUnion
    (fun p => (range (bandBlocks N p.1 p.2)).image (fun j => (p.1, p.2, j)))

/-! ## Counting -/

theorem card_rowBands_le (M : ℕ) :
    (rowBands M).card ≤ Nat.sqrt M * (Nat.log 2 M + 1) := by
  unfold rowBands
  calc ((Icc 1 (Nat.sqrt M) ×ˢ range (Nat.log 2 M + 1)).filter
          (fun p => p.1 * 2 ^ p.2 ≤ M)).card
      ≤ (Icc 1 (Nat.sqrt M) ×ˢ range (Nat.log 2 M + 1)).card := card_filter_le _ _
    _ = Nat.sqrt M * (Nat.log 2 M + 1) := by
      rw [card_product, Nat.card_Icc, card_range, Nat.add_sub_cancel]

/-- **Key inequality.** `2^b ≤ 2 (N n 2^b)^{1/14} · bandLen`. -/
theorem two_pow_le (N n b : ℕ) (hN : 1 ≤ N) (hn : 1 ≤ n) :
    (2 : ℝ) ^ b ≤ 2 * ((N : ℝ) * n * 2 ^ b) ^ (1 / 14 : ℝ) * bandLen N n b := by
  have hN0 : (0 : ℝ) < N := Nat.cast_pos.mpr (Nat.lt_of_lt_of_le Nat.zero_lt_one hN)
  have hn0 : (0 : ℝ) < n := Nat.cast_pos.mpr (Nat.lt_of_lt_of_le Nat.zero_lt_one hn)
  have hz : (0 : ℝ) < (N : ℝ) * n * 2 ^ b := by positivity
  have hneg : ((N : ℝ) * n * 2 ^ b) ^ (-(1 / 14 : ℝ)) =
      (((N : ℝ) * n * 2 ^ b) ^ (1 / 14 : ℝ))⁻¹ := Real.rpow_neg hz.le _
  have hy : (0 : ℝ) < ((N : ℝ) * n * 2 ^ b) ^ (1 / 14 : ℝ) := Real.rpow_pos_of_pos hz _
  obtain ⟨y, hydef⟩ : ∃ y : ℝ, y = ((N : ℝ) * n * 2 ^ b) ^ (1 / 14 : ℝ) := ⟨_, rfl⟩
  rw [← hydef] at hy hneg ⊢
  have hL : (bandLen N n b : ℝ) = max 1 (⌊(2 : ℝ) ^ b * y⁻¹⌋₊ : ℝ) := by
    unfold bandLen
    rw [hneg, Nat.cast_max, Nat.cast_one]
  have hL1 : (1 : ℝ) ≤ bandLen N n b := by
    rw [hL]
    exact le_max_left _ _
  have hry : (2 : ℝ) ^ b = ((2 : ℝ) ^ b * y⁻¹) * y := by
    rw [mul_assoc, inv_mul_cancel₀ hy.ne', mul_one]
  rcases lt_or_ge ((2 : ℝ) ^ b * y⁻¹) 1 with h1 | h1
  · calc (2 : ℝ) ^ b = ((2 : ℝ) ^ b * y⁻¹) * y := hry
      _ ≤ 1 * y := mul_le_mul_of_nonneg_right h1.le hy.le
      _ ≤ 2 * y * bandLen N n b := by
        nlinarith [mul_le_mul_of_nonneg_left hL1 hy.le]
  · have hfl : (2 : ℝ) ^ b * y⁻¹ < (⌊(2 : ℝ) ^ b * y⁻¹⌋₊ : ℝ) + 1 := Nat.lt_floor_add_one _
    have hfl1 : (1 : ℝ) ≤ (⌊(2 : ℝ) ^ b * y⁻¹⌋₊ : ℝ) :=
      Nat.one_le_cast.mpr (Nat.floor_pos.mpr h1)
    have hLge : (⌊(2 : ℝ) ^ b * y⁻¹⌋₊ : ℝ) ≤ bandLen N n b := by
      rw [hL]
      exact le_max_right _ _
    have hr2 : (2 : ℝ) ^ b * y⁻¹ ≤ 2 * (⌊(2 : ℝ) ^ b * y⁻¹⌋₊ : ℝ) := by linarith
    calc (2 : ℝ) ^ b = ((2 : ℝ) ^ b * y⁻¹) * y := hry
      _ ≤ (2 * (⌊(2 : ℝ) ^ b * y⁻¹⌋₊ : ℝ)) * y := mul_le_mul_of_nonneg_right hr2 hy.le
      _ ≤ 2 * y * bandLen N n b := by
        nlinarith [mul_le_mul_of_nonneg_left hLge hy.le]

/-- Every band has at most `2 (N n 2^b)^{1/14} + 1` blocks. -/
theorem bandBlocks_le (N n b : ℕ) (hN : 1 ≤ N) (hn : 1 ≤ n) :
    (bandBlocks N n b : ℝ) ≤ 2 * ((N : ℝ) * n * 2 ^ b) ^ (1 / 14 : ℝ) + 1 := by
  have hmul : bandBlocks N n b * bandLen N n b ≤ 2 ^ b + bandLen N n b - 1 :=
    Nat.div_mul_le_self _ _
  have h2n : bandBlocks N n b * bandLen N n b ≤ 2 ^ b + bandLen N n b :=
    hmul.trans (Nat.sub_le _ _)
  have h2 : (bandBlocks N n b : ℝ) * bandLen N n b ≤ (2 : ℝ) ^ b + bandLen N n b := by
    exact_mod_cast h2n
  have hk := two_pow_le N n b hN hn
  have hLpos : (0 : ℝ) < bandLen N n b := Nat.cast_pos.mpr (bandLen_pos N n b)
  apply le_of_mul_le_mul_right _ hLpos
  nlinarith

/-- On the plan, `(N n 2^b)^{1/14} ≤ (N M)^{1/14}`. -/
theorem bandBlocks_le_global (N M : ℕ) (hN : 1 ≤ N) (p : ℕ × ℕ) (hp : p ∈ rowBands M) :
    (bandBlocks N p.1 p.2 : ℝ) ≤ 2 * ((N : ℝ) * M) ^ (1 / 14 : ℝ) + 1 := by
  simp only [rowBands, mem_filter, mem_product, mem_Icc, mem_range] at hp
  obtain ⟨⟨⟨hn1, _⟩, _⟩, hle⟩ := hp
  have hb := bandBlocks_le N p.1 p.2 hN hn1
  have hN0 : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  have hle' : ((p.1 : ℝ) * 2 ^ p.2) ≤ (M : ℝ) := by exact_mod_cast hle
  have hprod : (N : ℝ) * p.1 * 2 ^ p.2 ≤ (N : ℝ) * M := by
    have := mul_le_mul_of_nonneg_left hle' hN0
    calc (N : ℝ) * p.1 * 2 ^ p.2 = (N : ℝ) * ((p.1 : ℝ) * 2 ^ p.2) := by ring
      _ ≤ (N : ℝ) * M := this
  have hrp : ((N : ℝ) * p.1 * 2 ^ p.2) ^ (1 / 14 : ℝ) ≤ ((N : ℝ) * M) ^ (1 / 14 : ℝ) :=
    Real.rpow_le_rpow (by positivity) hprod (by norm_num)
  linarith

/-- **Call count.** -/
theorem card_blockIndex_le (N M : ℕ) (hN : 1 ≤ N) :
    ((blockIndex N M).card : ℝ) ≤
      (Nat.sqrt M : ℝ) * ((Nat.log 2 M : ℝ) + 1) * (2 * ((N : ℝ) * M) ^ (1 / 14 : ℝ) + 1) := by
  have hnat : (blockIndex N M).card ≤ ∑ p ∈ rowBands M, bandBlocks N p.1 p.2 := by
    have h := card_biUnion_le (s := rowBands M)
      (t := fun p => (range (bandBlocks N p.1 p.2)).image (fun j => (p.1, p.2, j)))
    have h' : ∀ p ∈ rowBands M,
        ((range (bandBlocks N p.1 p.2)).image (fun j => (p.1, p.2, j))).card ≤
          bandBlocks N p.1 p.2 := fun p _ => by
      calc ((range (bandBlocks N p.1 p.2)).image (fun j => (p.1, p.2, j))).card
          ≤ (range (bandBlocks N p.1 p.2)).card := card_image_le
        _ = bandBlocks N p.1 p.2 := card_range _
    exact h.trans (sum_le_sum h')
  have hrow : ((rowBands M).card : ℝ) ≤ (Nat.sqrt M : ℝ) * ((Nat.log 2 M : ℝ) + 1) := by
    exact_mod_cast card_rowBands_le M
  calc ((blockIndex N M).card : ℝ)
      ≤ ∑ p ∈ rowBands M, (bandBlocks N p.1 p.2 : ℝ) := by exact_mod_cast hnat
    _ ≤ ∑ _p ∈ rowBands M, (2 * ((N : ℝ) * M) ^ (1 / 14 : ℝ) + 1) :=
      sum_le_sum (fun p hp => bandBlocks_le_global N M hN p hp)
    _ = ((rowBands M).card : ℝ) * (2 * ((N : ℝ) * M) ^ (1 / 14 : ℝ) + 1) := by
      rw [sum_const, nsmul_eq_mul]
    _ ≤ ((Nat.sqrt M : ℝ) * ((Nat.log 2 M : ℝ) + 1)) *
          (2 * ((N : ℝ) * M) ^ (1 / 14 : ℝ) + 1) :=
      mul_le_mul_of_nonneg_right hrow (by positivity)

/-- `⌊√M⌋ ≤ N^{1/5}` when `M ≤ N^{2/5}`. -/
theorem sqrt_le_fifth (N M : ℕ) (hN : 1 ≤ N) (hM : (M : ℝ) ≤ (N : ℝ) ^ (2 / 5 : ℝ)) :
    (Nat.sqrt M : ℝ) ≤ (N : ℝ) ^ (1 / 5 : ℝ) := by
  have hN0 : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  calc (Nat.sqrt M : ℝ) ≤ Real.sqrt (M : ℝ) := Real.nat_sqrt_le_real_sqrt
    _ ≤ Real.sqrt ((N : ℝ) ^ (2 / 5 : ℝ)) := Real.sqrt_le_sqrt hM
    _ = ((N : ℝ) ^ (2 / 5 : ℝ)) ^ (1 / (2 : ℝ)) := Real.sqrt_eq_rpow _
    _ = (N : ℝ) ^ (1 / 5 : ℝ) := by
      rw [← Real.rpow_mul hN0]
      norm_num

/-- `2 (N M)^{1/14} + 1 ≤ 3 N^{1/10}` when `M ≤ N^{2/5}`. -/
theorem band_factor_le (N M : ℕ) (hN : 1 ≤ N) (hM : (M : ℝ) ≤ (N : ℝ) ^ (2 / 5 : ℝ)) :
    2 * ((N : ℝ) * M) ^ (1 / 14 : ℝ) + 1 ≤ 3 * (N : ℝ) ^ (1 / 10 : ℝ) := by
  have hN1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < N := by linarith
  have hprod : (N : ℝ) * M ≤ (N : ℝ) ^ (7 / 5 : ℝ) := by
    have h75 : (N : ℝ) ^ (7 / 5 : ℝ) = (N : ℝ) * (N : ℝ) ^ (2 / 5 : ℝ) := by
      rw [show (7 / 5 : ℝ) = 1 + 2 / 5 by norm_num, Real.rpow_add hNpos, Real.rpow_one]
    rw [h75]
    exact mul_le_mul_of_nonneg_left hM hNpos.le
  have hrp : ((N : ℝ) * M) ^ (1 / 14 : ℝ) ≤ (N : ℝ) ^ (1 / 10 : ℝ) := by
    calc ((N : ℝ) * M) ^ (1 / 14 : ℝ) ≤ ((N : ℝ) ^ (7 / 5 : ℝ)) ^ (1 / 14 : ℝ) :=
          Real.rpow_le_rpow (by positivity) hprod (by norm_num)
      _ = (N : ℝ) ^ (1 / 10 : ℝ) := by
          rw [← Real.rpow_mul hNpos.le]
          norm_num
  have hone : (1 : ℝ) ≤ (N : ℝ) ^ (1 / 10 : ℝ) := Real.one_le_rpow hN1 (by norm_num)
  linarith

/-- **Call count at the `3/10` point.**  For `M ≤ N^{2/5}`: at most `3 N^{3/10}(log₂ M + 1)`. -/
theorem card_blockIndex_threeTen (N M : ℕ) (hN : 1 ≤ N)
    (hM : (M : ℝ) ≤ (N : ℝ) ^ (2 / 5 : ℝ)) :
    ((blockIndex N M).card : ℝ) ≤ 3 * (N : ℝ) ^ (3 / 10 : ℝ) * ((Nat.log 2 M : ℝ) + 1) := by
  have hNpos : (0 : ℝ) < N := Nat.cast_pos.mpr (Nat.lt_of_lt_of_le Nat.zero_lt_one hN)
  have hsq := sqrt_le_fifth N M hN hM
  have hband := band_factor_le N M hN hM
  have hlog0 : (0 : ℝ) ≤ (Nat.log 2 M : ℝ) + 1 := by positivity
  calc ((blockIndex N M).card : ℝ)
      ≤ (Nat.sqrt M : ℝ) * ((Nat.log 2 M : ℝ) + 1) *
          (2 * ((N : ℝ) * M) ^ (1 / 14 : ℝ) + 1) := card_blockIndex_le N M hN
    _ ≤ ((N : ℝ) ^ (1 / 5 : ℝ) * ((Nat.log 2 M : ℝ) + 1)) * (3 * (N : ℝ) ^ (1 / 10 : ℝ)) :=
      mul_le_mul (mul_le_mul_of_nonneg_right hsq hlog0) hband (by positivity) (by positivity)
    _ = 3 * ((N : ℝ) ^ (1 / 5 : ℝ) * (N : ℝ) ^ (1 / 10 : ℝ)) * ((Nat.log 2 M : ℝ) + 1) := by
      ring
    _ = 3 * (N : ℝ) ^ (3 / 10 : ℝ) * ((Nat.log 2 M : ℝ) + 1) := by
      rw [← Real.rpow_add hNpos]
      norm_num

/-- `log₂ M + 1 ≤ 3 log N` when `2 ≤ N` and `M ≤ N^{2/5}`. -/
theorem natLog_add_one_le (N M : ℕ) (hN : 2 ≤ N) (hM : (M : ℝ) ≤ (N : ℝ) ^ (2 / 5 : ℝ)) :
    (Nat.log 2 M : ℝ) + 1 ≤ 3 * Real.log N := by
  have hN2 : (2 : ℝ) ≤ N := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < N := by linarith
  have hl2 : (0.6931471803 : ℝ) < Real.log 2 := Real.log_two_gt_d9
  have hl2' : (1 / 2 : ℝ) < Real.log 2 := by linarith
  have hlogN : Real.log 2 ≤ Real.log N := Real.log_le_log (by norm_num) hN2
  have hlogM : Real.log M ≤ (2 / 5) * Real.log N := by
    rcases Nat.eq_zero_or_pos M with h0 | hpos
    · subst h0
      simp only [Nat.cast_zero, Real.log_zero]
      linarith
    · have hMpos : (0 : ℝ) < M := Nat.cast_pos.mpr hpos
      calc Real.log M ≤ Real.log ((N : ℝ) ^ (2 / 5 : ℝ)) := Real.log_le_log hMpos hM
        _ = (2 / 5) * Real.log N := Real.log_rpow hNpos _
  have hnl : (Nat.log 2 M : ℝ) ≤ Real.logb 2 M := by
    exact_mod_cast Real.natLog_le_logb M 2
  have hlogb : Real.logb 2 M ≤ Real.log N := by
    unfold Real.logb
    rw [div_le_iff₀ (by linarith)]
    have hlN0 : (0 : ℝ) ≤ Real.log N := by linarith
    nlinarith [mul_nonneg hlN0 (by linarith : (0 : ℝ) ≤ Real.log 2 - 2 / 5)]
  linarith

/-! ## Cost -/

/-- Cost of the plan when call `c` costs `cost c`. -/
noncomputable def planCost (N M : ℕ) (cost : ℕ × ℕ × ℕ → ℝ) : ℝ :=
  ∑ c ∈ blockIndex N M, cost c

/-- **The fast-block primitive hypothesis** (open): each call of the plan — one degree-6 block
sum of the balanced dual region — costs at most `C₀ (log N)^k`. -/
def FastBlocks (cost : ℕ → ℕ → ℕ × ℕ × ℕ → ℝ) (C₀ : ℝ) (k : ℕ) : Prop :=
  ∀ N M : ℕ, 2 ≤ N → ∀ c ∈ blockIndex N M, cost N M c ≤ C₀ * Real.log N ^ k

theorem planCost_le (N M : ℕ) (cost : ℕ × ℕ × ℕ → ℝ) (κ : ℝ)
    (h : ∀ c ∈ blockIndex N M, cost c ≤ κ) :
    planCost N M cost ≤ ((blockIndex N M).card : ℝ) * κ := by
  unfold planCost
  calc ∑ c ∈ blockIndex N M, cost c ≤ ∑ _c ∈ blockIndex N M, κ := sum_le_sum h
    _ = ((blockIndex N M).card : ℝ) * κ := by rw [sum_const, nsmul_eq_mul]

/-- **Cost of the balanced plan at the `3/10` point**, from the counted call set and the
per-call hypothesis `FastBlocks` only. -/
theorem planCost_threeTen (cost : ℕ → ℕ → ℕ × ℕ × ℕ → ℝ) (C₀ : ℝ) (k : ℕ)
    (hfast : FastBlocks cost C₀ k) (hC₀ : 0 ≤ C₀) (N M : ℕ) (hN : 2 ≤ N)
    (hM : (M : ℝ) ≤ (N : ℝ) ^ (2 / 5 : ℝ)) :
    planCost N M (cost N M) ≤ 9 * C₀ * (N : ℝ) ^ (3 / 10 : ℝ) * Real.log N ^ (k + 1) := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  have hN2 : (2 : ℝ) ≤ N := by exact_mod_cast hN
  have hlogpos : 0 ≤ Real.log N := Real.log_nonneg (by linarith)
  have hκ : 0 ≤ C₀ * Real.log N ^ k := mul_nonneg hC₀ (pow_nonneg hlogpos k)
  have hcard := card_blockIndex_threeTen N M hN1 hM
  have hlog := natLog_add_one_le N M hN hM
  have hpow : (0 : ℝ) ≤ (N : ℝ) ^ (3 / 10 : ℝ) := by positivity
  calc planCost N M (cost N M)
      ≤ ((blockIndex N M).card : ℝ) * (C₀ * Real.log N ^ k) :=
        planCost_le N M (cost N M) _ (hfast N M hN)
    _ ≤ (3 * (N : ℝ) ^ (3 / 10 : ℝ) * ((Nat.log 2 M : ℝ) + 1)) * (C₀ * Real.log N ^ k) :=
        mul_le_mul_of_nonneg_right hcard hκ
    _ ≤ (3 * (N : ℝ) ^ (3 / 10 : ℝ) * (3 * Real.log N)) * (C₀ * Real.log N ^ k) := by
        apply mul_le_mul_of_nonneg_right _ hκ
        exact mul_le_mul_of_nonneg_left hlog (by positivity)
    _ = 9 * C₀ * (N : ℝ) ^ (3 / 10 : ℝ) * Real.log N ^ (k + 1) := by
        ring

/-! ## General dual length: the plan realises the balanced exponent `N^{1/14} M^{4/7}` -/

/-- **Call count for any `M`.**  `#calls ≤ 3 N^{1/14} M^{4/7} (log₂ M + 1)`.  In the notation of
`BalancedExponents.lean` this is `eBal (1/14) (4/7)`; at `M = N^{2/5}` it is `3/10`. -/
theorem card_blockIndex_general (N M : ℕ) (hN : 1 ≤ N) (hM : 1 ≤ M) :
    ((blockIndex N M).card : ℝ) ≤
      3 * (N : ℝ) ^ (1 / 14 : ℝ) * (M : ℝ) ^ (4 / 7 : ℝ) * ((Nat.log 2 M : ℝ) + 1) := by
  have hN1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hM1 : (1 : ℝ) ≤ M := by exact_mod_cast hM
  have hN0 : (0 : ℝ) < N := by linarith
  have hM0 : (0 : ℝ) < M := by linarith
  have hsq : (Nat.sqrt M : ℝ) ≤ (M : ℝ) ^ (1 / 2 : ℝ) := by
    calc (Nat.sqrt M : ℝ) ≤ Real.sqrt (M : ℝ) := Real.nat_sqrt_le_real_sqrt
      _ = (M : ℝ) ^ (1 / (2 : ℝ)) := Real.sqrt_eq_rpow _
      _ = (M : ℝ) ^ (1 / 2 : ℝ) := by norm_num
  have hNM1 : (1 : ℝ) ≤ ((N : ℝ) * M) ^ (1 / 14 : ℝ) :=
    Real.one_le_rpow (by nlinarith) (by norm_num)
  have hband : 2 * ((N : ℝ) * M) ^ (1 / 14 : ℝ) + 1 ≤ 3 * ((N : ℝ) * M) ^ (1 / 14 : ℝ) := by
    linarith
  have hlog0 : (0 : ℝ) ≤ (Nat.log 2 M : ℝ) + 1 := by positivity
  have hsplit : ((N : ℝ) * M) ^ (1 / 14 : ℝ) = (N : ℝ) ^ (1 / 14 : ℝ) * (M : ℝ) ^ (1 / 14 : ℝ) :=
    Real.mul_rpow hN0.le hM0.le
  calc ((blockIndex N M).card : ℝ)
      ≤ (Nat.sqrt M : ℝ) * ((Nat.log 2 M : ℝ) + 1) *
          (2 * ((N : ℝ) * M) ^ (1 / 14 : ℝ) + 1) := card_blockIndex_le N M hN
    _ ≤ ((M : ℝ) ^ (1 / 2 : ℝ) * ((Nat.log 2 M : ℝ) + 1)) *
          (3 * ((N : ℝ) * M) ^ (1 / 14 : ℝ)) :=
      mul_le_mul (mul_le_mul_of_nonneg_right hsq hlog0) hband (by positivity) (by positivity)
    _ = 3 * (N : ℝ) ^ (1 / 14 : ℝ) * ((M : ℝ) ^ (1 / 2 : ℝ) * (M : ℝ) ^ (1 / 14 : ℝ)) *
          ((Nat.log 2 M : ℝ) + 1) := by
      rw [hsplit]
      ring
    _ = 3 * (N : ℝ) ^ (1 / 14 : ℝ) * (M : ℝ) ^ (4 / 7 : ℝ) * ((Nat.log 2 M : ℝ) + 1) := by
      rw [← Real.rpow_add hM0]
      norm_num

/-- **Cost for any `M`** under `FastBlocks`. -/
theorem planCost_general (cost : ℕ → ℕ → ℕ × ℕ × ℕ → ℝ) (C₀ : ℝ) (k : ℕ)
    (hfast : FastBlocks cost C₀ k) (hC₀ : 0 ≤ C₀) (N M : ℕ) (hN : 2 ≤ N) (hM : 1 ≤ M) :
    planCost N M (cost N M) ≤
      3 * C₀ * (N : ℝ) ^ (1 / 14 : ℝ) * (M : ℝ) ^ (4 / 7 : ℝ) * ((Nat.log 2 M : ℝ) + 1) *
        Real.log N ^ k := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  have hN2 : (2 : ℝ) ≤ N := by exact_mod_cast hN
  have hlogpos : 0 ≤ Real.log N := Real.log_nonneg (by linarith)
  have hκ : 0 ≤ C₀ * Real.log N ^ k := mul_nonneg hC₀ (pow_nonneg hlogpos k)
  calc planCost N M (cost N M)
      ≤ ((blockIndex N M).card : ℝ) * (C₀ * Real.log N ^ k) :=
        planCost_le N M (cost N M) _ (hfast N M hN)
    _ ≤ (3 * (N : ℝ) ^ (1 / 14 : ℝ) * (M : ℝ) ^ (4 / 7 : ℝ) * ((Nat.log 2 M : ℝ) + 1)) *
          (C₀ * Real.log N ^ k) :=
        mul_le_mul_of_nonneg_right (card_blockIndex_general N M hN1 hM) hκ
    _ = 3 * C₀ * (N : ℝ) ^ (1 / 14 : ℝ) * (M : ℝ) ^ (4 / 7 : ℝ) * ((Nat.log 2 M : ℝ) + 1) *
          Real.log N ^ k := by
        ring

end BlockPlan
end ThreeTen
end DirichletDivisor
