module

public import DirichletDivisor.FrequencyLocalized.CubicTableFFTRow
public import DirichletDivisor.FrequencyLocalized.CubicTableSixGrid

@[expose] public section

set_option linter.style.whitespace false

/-!
# Operation count of the FFT fill of the Hiary table (WP C8, via Tau Ceti)

`CubicTableFFTRow` shows that a table row (all linear frequencies `m₁` at once) is the DFT over
`ZMod (2^T)` of a zero-padded input, hence the Cooley–Tukey product
`Bₜ Tₜ ⋯ B₁ T₁ R` of Tau Ceti's butterfly / twiddle / bit-reversal factors applied to that input.
That file leaves the *cost* of applying this product open.  This file proves it.

## What is proved

* **Cost model.**  `rowSupport A i` is the set of columns where row `i` of `A` is nonzero and
  `mulVecCost A = ∑ᵢ |rowSupport A i|` the multiply–add count of `A.mulVec` when each output
  coordinate is the sum over its support (`mulVec_apply_eq_sum_rowSupport`).  `listCost L` adds
  these over a list of factors, and `applyFactors L v` applies the factors one at a time
  (rightmost first); `applyFactors_eq_prod_mulVec` identifies this with `L.prod.mulVec v`.
* **Sparsity of Tau Ceti's factors.**  Every row of the butterfly factor `Bₙ` has at most two
  nonzero entries (`rowNnz_butterfly_le`), every twiddle factor `Tₙ` is diagonal
  (`rowNnz_twiddle_le`), and the bit-reversal permutation matrix has one nonzero per row
  (`rowNnz_bitReversal_le`).
* **FFT cost.**  `listCost (cooleyTukeyFactors T) ≤ 3 T 2^T + 2^T`
  (`listCost_cooleyTukeyFactors_le`).
* **General phase rows.**  For *any* real polynomial `Q` (so the higher-degree phases
  `β₄ k⁴ + ⋯` of Hiary's six-variable table are covered, not only `β₂ k² + β₃ k³`) the row
  `m₁ ↦ ∑_{k<N} k^l e(m₁ k / 2^T + Q(k))` equals the evaluation of the Cooley–Tukey factor
  list on the zero-padded input `k ↦ k^l e(Q(k))` (`polyExpSum_row_eq_applyFactors_gen`).
* **Fill cost against the grid.**  With the FFT length `2^T`, `T = ⌊log₂ M⌋ + 6`
  (so `32 M < 2^T ≤ 64 M`), a row costs `M φ + listCost (…)` where `φ` is the (abstract) cost of
  one input entry, and the whole table (the number of rows is at most the product of the five
  grid counts other than `β₁`) costs at most `105⁶ N³ M (φ + 3T + 1)`
  (`tableFill_le_sixGrid`), i.e. the grid count of `CubicTableSixGrid` times a logarithm.

## What is not proved

`φ` is a parameter: the certified cost of producing one input entry
`k^l e(β₂ k² + β₃ k³ + τ η_s k^{s+3} …)` belongs to the certified-arithmetic layer (R5).  The
count is in complex multiply–adds, not bit operations, and it does not include the Taylor
derivative recursions of the interpolation (`CubicTableInterp`).
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-! ### A cost model for sparse matrix–vector products -/

open Classical in
/-- The columns on which row `i` of `A` is nonzero. -/
noncomputable def rowSupport {ι : Type*} [Fintype ι] (A : Matrix ι ι ℂ) (i : ι) : Finset ι :=
  Finset.univ.filter fun j => A i j ≠ 0

theorem mem_rowSupport {ι : Type*} [Fintype ι] (A : Matrix ι ι ℂ) (i j : ι) :
    j ∈ rowSupport A i ↔ A i j ≠ 0 := by
  unfold rowSupport
  simp

/-- The number of nonzero entries of row `i`. -/
noncomputable def rowNnz {ι : Type*} [Fintype ι] (A : Matrix ι ι ℂ) (i : ι) : ℕ :=
  (rowSupport A i).card

/-- Multiply–add count of applying `A`: one per stored (nonzero) entry. -/
noncomputable def mulVecCost {ι : Type*} [Fintype ι] (A : Matrix ι ι ℂ) : ℕ :=
  ∑ i, rowNnz A i

/-- Each output coordinate of `A.mulVec v` is a sum over the support of the row only, so that
`rowNnz` multiply–adds suffice. -/
theorem mulVec_apply_eq_sum_rowSupport {ι : Type*} [Fintype ι] (A : Matrix ι ι ℂ) (v : ι → ℂ)
    (i : ι) :
    A.mulVec v i = ∑ j ∈ rowSupport A i, A i j * v j := by
  have hsum : ∑ j ∈ rowSupport A i, A i j * v j = ∑ j, A i j * v j := by
    unfold rowSupport
    exact Finset.sum_filter_of_ne (fun j _ hj hA => hj (by rw [hA, zero_mul]))
  rw [hsum]
  rfl

theorem mulVecCost_le_of_rowNnz_le {ι : Type*} [Fintype ι] (A : Matrix ι ι ℂ) (k : ℕ)
    (h : ∀ i, rowNnz A i ≤ k) : mulVecCost A ≤ Fintype.card ι * k := by
  unfold mulVecCost
  calc ∑ i, rowNnz A i ≤ ∑ _i : ι, k := Finset.sum_le_sum fun i _ => h i
    _ = Fintype.card ι * k := by simp

/-- Total multiply–add count of a list of factors. -/
noncomputable def listCost {ι : Type*} [Fintype ι] : List (Matrix ι ι ℂ) → ℕ
  | [] => 0
  | A :: L => mulVecCost A + listCost L

theorem listCost_append {ι : Type*} [Fintype ι] (L₁ L₂ : List (Matrix ι ι ℂ)) :
    listCost (L₁ ++ L₂) = listCost L₁ + listCost L₂ := by
  induction L₁ with
  | nil => simp [listCost]
  | cons A L ih =>
    simp only [List.cons_append, listCost, ih]
    omega

theorem listCost_flatMap {ι : Type*} [Fintype ι] {α : Type*} (l : List α)
    (f : α → List (Matrix ι ι ℂ)) :
    listCost (l.flatMap f) = (l.map fun a => listCost (f a)).sum := by
  induction l with
  | nil => simp [listCost]
  | cons a l ih => simp [List.flatMap_cons, listCost_append, ih]

/-- Apply the factors one at a time, rightmost factor first. -/
noncomputable def applyFactors {ι : Type*} [Fintype ι] :
    List (Matrix ι ι ℂ) → (ι → ℂ) → (ι → ℂ)
  | [], v => v
  | A :: L, v => A.mulVec (applyFactors L v)

theorem applyFactors_eq_prod_mulVec {ι : Type*} [Fintype ι] [DecidableEq ι]
    (L : List (Matrix ι ι ℂ)) (v : ι → ℂ) :
    applyFactors L v = L.prod.mulVec v := by
  induction L with
  | nil => simp [applyFactors]
  | cons A L ih =>
    rw [applyFactors, ih, List.prod_cons, Matrix.mulVec_mulVec]

/-! ### Sparsity of the radix-two factors -/

theorem rowNnz_diagonal_le {ι : Type*} [Fintype ι] [DecidableEq ι] (d : ι → ℂ) (i : ι) :
    rowNnz (Matrix.diagonal d) i ≤ 1 := by
  unfold rowNnz
  refine (Finset.card_le_card ?_).trans (Finset.card_singleton i).le
  intro j hj
  rw [mem_rowSupport] at hj
  rw [Finset.mem_singleton]
  by_contra hne
  exact hj (Matrix.diagonal_apply_ne d (Ne.symm hne))

/-- A natural number is determined by its block `x / (2a)`, its bit `(x / a) % 2` and its
remainder `x % a`. -/
theorem nat_eq_of_block_data (a x y : ℕ) (hx : x / (a * 2) = y / (a * 2))
    (hb : (x / a) % 2 = (y / a) % 2) (hr : x % a = y % a) : x = y := by
  have e1 := Nat.div_add_mod (x / a) 2
  have e2 := Nat.div_add_mod (y / a) 2
  rw [Nat.div_div_eq_div_mul] at e1 e2
  have h1 : x / a = y / a := by
    calc x / a = 2 * (x / (a * 2)) + (x / a) % 2 := e1.symm
      _ = 2 * (y / (a * 2)) + (y / a) % 2 := by rw [hx, hb]
      _ = y / a := e2
  calc x = a * (x / a) + x % a := (Nat.div_add_mod x a).symm
    _ = a * (y / a) + y % a := by rw [h1, hr]
    _ = y := Nat.div_add_mod y a

/-- **Each row of a butterfly factor has at most two nonzero entries.** -/
theorem rowNnz_butterfly_le (t m : ℕ) (i : ZMod (2 ^ t)) :
    rowNnz (TauCeti.butterflyMatrix t (m + 1)) i ≤ 2 := by
  unfold rowNnz
  have hmem : ∀ j ∈ rowSupport (TauCeti.butterflyMatrix t (m + 1)) i,
      i.val / 2 ^ (m + 1) = j.val / 2 ^ (m + 1) ∧ i.val % 2 ^ m = j.val % 2 ^ m := by
    intro j hj
    rw [mem_rowSupport, TauCeti.butterflyMatrix_apply] at hj
    by_cases hc : i.val / 2 ^ (m + 1) = j.val / 2 ^ (m + 1) ∧
        i.val % 2 ^ (m + 1 - 1) = j.val % 2 ^ (m + 1 - 1)
    · simpa only [Nat.add_sub_cancel] using hc
    · exact absurd (if_neg hc) hj
  have hinj : Set.InjOn (fun j : ZMod (2 ^ t) => (j.val / 2 ^ m) % 2)
      (↑(rowSupport (TauCeti.butterflyMatrix t (m + 1)) i) : Set (ZMod (2 ^ t))) := by
    intro j hj j' hj' hjj
    have a1 := hmem j (Finset.mem_coe.mp hj)
    have a2 := hmem j' (Finset.mem_coe.mp hj')
    apply ZMod.val_injective
    refine nat_eq_of_block_data (2 ^ m) j.val j'.val ?_ hjj ?_
    · rw [← pow_succ]
      exact a1.1.symm.trans a2.1
    · exact a1.2.symm.trans a2.2
  have hcard : (rowSupport (TauCeti.butterflyMatrix t (m + 1)) i).card ≤
      (Finset.range 2).card := by
    refine Finset.card_le_card_of_injOn (fun j : ZMod (2 ^ t) => (j.val / 2 ^ m) % 2) ?_ hinj
    intro j _
    simpa using Nat.mod_lt (j.val / 2 ^ m) (show 0 < 2 by norm_num)
  exact hcard.trans (by simp)

/-- **The twiddle factors are diagonal.** -/
theorem rowNnz_twiddle_le (t n : ℕ) (i : ZMod (2 ^ t)) :
    rowNnz (TauCeti.twiddleMatrix t n) i ≤ 1 := by
  rw [TauCeti.twiddleMatrix_eq_diagonal]
  exact rowNnz_diagonal_le _ i

/-- **The bit-reversal permutation matrix has one nonzero entry per row.** -/
theorem rowNnz_bitReversal_le (t : ℕ) (i : ZMod (2 ^ t)) :
    rowNnz ((TauCeti.bitReversalPerm t).permMatrix ℂ) i ≤ 1 := by
  unfold rowNnz
  refine (Finset.card_le_card ?_).trans
    (Finset.card_singleton (TauCeti.bitReversalPerm t i)).le
  intro j hj
  rw [mem_rowSupport, TauCeti.permMatrix_bitReversalPerm_apply] at hj
  rw [Finset.mem_singleton]
  by_cases hv : j.val = Nat.bitReverse t i.val
  · apply ZMod.val_injective
    rw [TauCeti.val_bitReversalPerm]
    exact hv
  · exact absurd (if_neg hv) hj

theorem mulVecCost_butterfly_le (t m : ℕ) :
    mulVecCost (TauCeti.butterflyMatrix t (m + 1)) ≤ 2 ^ t * 2 := by
  have h := mulVecCost_le_of_rowNnz_le (TauCeti.butterflyMatrix t (m + 1)) 2
    (fun i => rowNnz_butterfly_le t m i)
  rwa [ZMod.card] at h

theorem mulVecCost_twiddle_le (t n : ℕ) :
    mulVecCost (TauCeti.twiddleMatrix t n) ≤ 2 ^ t * 1 := by
  have h := mulVecCost_le_of_rowNnz_le (TauCeti.twiddleMatrix t n) 1
    (fun i => rowNnz_twiddle_le t n i)
  rwa [ZMod.card] at h

theorem mulVecCost_bitReversal_le (t : ℕ) :
    mulVecCost ((TauCeti.bitReversalPerm t).permMatrix ℂ) ≤ 2 ^ t * 1 := by
  have h := mulVecCost_le_of_rowNnz_le ((TauCeti.bitReversalPerm t).permMatrix ℂ) 1
    (fun i => rowNnz_bitReversal_le t i)
  rwa [ZMod.card] at h

/-! ### The cost of the Cooley–Tukey product -/

theorem sum_stage_costs_le (t : ℕ) (f : ℕ → ℕ) (c : ℕ) (h : ∀ a, f a ≤ c) :
    (((List.range t).reverse).map f).sum ≤ t * c := by
  have h3 := List.sum_le_card_nsmul (((List.range t).reverse).map f) c (by
    intro x hx
    rw [List.mem_map] at hx
    obtain ⟨a, _, rfl⟩ := hx
    exact h a)
  refine h3.trans (le_of_eq ?_)
  simp

/-- **The radix-two FFT costs at most `(3 T + 1) 2^T` multiply–adds.**  Each of the `T` stages
is a butterfly (two entries per row) followed by a diagonal twiddle, plus the bit-reversal
permutation. -/
theorem listCost_cooleyTukeyFactors_le (T : ℕ) :
    listCost (TauCeti.cooleyTukeyFactors T) ≤ 3 * T * 2 ^ T + 2 ^ T := by
  rw [TauCeti.cooleyTukeyFactors_def, listCost_append, listCost_flatMap]
  have h3 := sum_stage_costs_le T
    (fun a => listCost [TauCeti.butterflyMatrix T (a + 1), TauCeti.twiddleMatrix T (a + 1)])
    (3 * 2 ^ T) (by
      intro a
      have h1 := mulVecCost_butterfly_le T a
      have h2 := mulVecCost_twiddle_le T (a + 1)
      simp only [listCost]
      omega)
  have h4 : listCost [(TauCeti.bitReversalPerm T).permMatrix ℂ] ≤ 2 ^ T := by
    have h5 := mulVecCost_bitReversal_le T
    simp only [listCost]
    omega
  calc _ ≤ T * (3 * 2 ^ T) + 2 ^ T := Nat.add_le_add h3 h4
    _ = 3 * T * 2 ^ T + 2 ^ T := by ring

/-! ### A general phase row is a Cooley–Tukey evaluation -/

/-- Zero-padded input of a general phase row: `k ↦ k^l e(g k)` for `k < N`. -/
noncomputable def phaseRowInput (R N l : ℕ) (g : ℕ → ℝ) : ZMod R → ℂ := fun j =>
  if j.val < N then (((j.val : ℝ) : ℂ)) ^ l * unitPhase (g j.val) else 0

/-- **Phase row = DFT**, for an arbitrary real phase `g`. -/
theorem phase_row_eq_dft (R N l : ℕ) [NeZero R] (hNR : N ≤ R) (m₁ : ℤ) (g : ℕ → ℝ) :
    ∑ k ∈ Finset.range N, (((k : ℝ) : ℂ)) ^ l *
        (unitPhase ((m₁ : ℝ) / (R : ℝ) * (k : ℝ)) * unitPhase (g k)) =
      ZMod.dft (phaseRowInput R N l g) (-(m₁ : ZMod R)) := by
  have hR : (R : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne R)
  rw [ZMod.dft_apply]
  have hterm : ∀ j : ZMod R,
      ZMod.stdAddChar (-(j * (-(m₁ : ZMod R)))) • phaseRowInput R N l g j =
        (fun k : ℕ => if k < N then
            (((k : ℝ) : ℂ)) ^ l *
              (unitPhase ((m₁ : ℝ) / (R : ℝ) * (k : ℝ)) * unitPhase (g k)) else 0) j.val := by
    intro j
    have hchar : ZMod.stdAddChar (-(j * (-(m₁ : ZMod R)))) =
        unitPhase ((m₁ : ℝ) / (R : ℝ) * (j.val : ℝ)) := by
      have e : -(j * (-(m₁ : ZMod R))) = (((j.val : ℤ) * m₁ : ℤ) : ZMod R) := by
        push_cast
        rw [ZMod.natCast_zmod_val]
        ring
      rw [e, ZMod.stdAddChar_coe]
      unfold unitPhase
      congr 1
      push_cast
      field_simp
    rw [hchar, smul_eq_mul]
    unfold phaseRowInput
    by_cases hj : j.val < N
    · simp only [hj, if_true]
      ring
    · simp only [hj, if_false]
      ring
  rw [Finset.sum_congr rfl (fun j _ => hterm j)]
  rw [sum_zmod_val_eq_sum_range' R
    (fun k : ℕ => if k < N then
            (((k : ℝ) : ℂ)) ^ l *
              (unitPhase ((m₁ : ℝ) / (R : ℝ) * (k : ℝ)) * unitPhase (g k)) else 0)]
  have hsub : Finset.range N ⊆ Finset.range R :=
    Finset.range_subset_range.mpr hNR
  have hz : ∀ k ∈ Finset.range R, k ∉ Finset.range N →
      (fun k : ℕ => if k < N then
            (((k : ℝ) : ℂ)) ^ l *
              (unitPhase ((m₁ : ℝ) / (R : ℝ) * (k : ℝ)) * unitPhase (g k)) else 0) k = 0 := by
    intro k _ hk
    rw [Finset.mem_range] at hk
    simp [hk]
  rw [← Finset.sum_subset hsub hz]
  refine Finset.sum_congr rfl (fun k hk => ?_)
  rw [Finset.mem_range] at hk
  simp only [hk, if_true]

/-- The row of the table at the linear frequency `m₁ / R`, for an arbitrary polynomial phase `Q`,
is the DFT of the zero-padded input `k ↦ k^l e(Q k)`. -/
theorem polyExpSum_row_eq_dft_gen (R N l : ℕ) [NeZero R] (hNR : N ≤ R) (m₁ : ℤ) (Q : ℝ[X]) :
    polyExpSum N l (Polynomial.C ((m₁ : ℝ) / (R : ℝ)) * Polynomial.X + Q) =
      ZMod.dft (phaseRowInput R N l (fun k => Q.eval (k : ℝ))) (-(m₁ : ZMod R)) := by
  rw [← phase_row_eq_dft R N l hNR m₁ (fun k => Q.eval (k : ℝ))]
  unfold polyExpSum
  refine Finset.sum_congr rfl (fun k _ => ?_)
  rw [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X,
    unitPhase_add]

/-- **General table row = evaluation of the Cooley–Tukey factor list.** -/
theorem polyExpSum_row_eq_applyFactors_gen (T N l : ℕ) (hNR : N ≤ 2 ^ T) (m₁ : ℤ) (Q : ℝ[X]) :
    polyExpSum N l (Polynomial.C ((m₁ : ℝ) / ((2 ^ T : ℕ) : ℝ)) * Polynomial.X + Q) =
      applyFactors (TauCeti.cooleyTukeyFactors T)
        (phaseRowInput (2 ^ T) N l (fun k => Q.eval (k : ℝ))) (-(m₁ : ZMod (2 ^ T))) := by
  rw [polyExpSum_row_eq_dft_gen (2 ^ T) N l hNR m₁ Q, applyFactors_eq_prod_mulVec,
    ← TauCeti.dftMatrix_eq_prod_cooleyTukeyFactors, TauCeti.dftMatrix_mulVec]

/-! ### The FFT length and the fill cost -/

/-- The FFT size exponent for a block of length `M`: `2^T` lies in `(32 M, 64 M]`. -/
def tableFFTLog (M : ℕ) : ℕ := Nat.log 2 M + 6

theorem two_pow_tableFFTLog (M : ℕ) : 2 ^ tableFFTLog M = 2 ^ Nat.log 2 M * 64 := by
  unfold tableFFTLog
  ring

theorem tableFFT_len_gt (M : ℕ) : 32 * M < 2 ^ tableFFTLog M := by
  rw [two_pow_tableFFTLog]
  have h1 := Nat.lt_pow_succ_log_self (by norm_num : 1 < 2) M
  simp only [Nat.succ_eq_add_one, pow_succ] at h1
  omega

theorem tableFFT_len_le (M : ℕ) (hM : 1 ≤ M) : 2 ^ tableFFTLog M ≤ 64 * M := by
  rw [two_pow_tableFFTLog]
  have h1 := Nat.pow_log_le_self 2 (show M ≠ 0 by omega)
  omega

/-- Cost of one table row: `M` input entries at `φ` operations each, plus the FFT. -/
noncomputable def tableRowOps (M φ T : ℕ) : ℕ :=
  M * φ + listCost (TauCeti.cooleyTukeyFactors T)

theorem tableRowOps_le (M φ T : ℕ) (hMT : M ≤ 2 ^ T) :
    tableRowOps M φ T ≤ 2 ^ T * (φ + 3 * T + 1) := by
  unfold tableRowOps
  have h1 : M * φ ≤ 2 ^ T * φ := Nat.mul_le_mul_right φ hMT
  have h2 := listCost_cooleyTukeyFactors_le T
  calc M * φ + listCost (TauCeti.cooleyTukeyFactors T)
      ≤ 2 ^ T * φ + (3 * T * 2 ^ T + 2 ^ T) := Nat.add_le_add h1 h2
    _ = 2 ^ T * (φ + 3 * T + 1) := by ring

/-- The number of grid points of the five variables other than `β₁` in the six-variable grid of
`CubicTableSixGrid` (each factor is the coordinate count `2 B / w + 4`). -/
noncomputable def sixGridRows (M N : ℝ) : ℝ :=
  (2 * (1 / (1 / (16 * Real.pi * M ^ 2))) + 4) *
    (2 * (1 / (1 / (16 * Real.pi * M ^ 3))) + 4) *
    (2 * ((N / M ^ 3) / (1 / (16 * Real.pi * M ^ 2))) + 4) *
    (2 * ((1 / M ^ 2) / (1 / (16 * Real.pi * N * M))) + 4) *
    (2 * ((1 / M ^ 2) / (M / (16 * Real.pi * N))) + 4)

theorem sixGridRows_nonneg (M N : ℝ) (hM : 0 < M) (hN : 0 < N) : 0 ≤ sixGridRows M N := by
  unfold sixGridRows
  positivity

/-- Rows times the `β₁` count is the full six-grid count. -/
theorem sixGridRows_mul_le (M N : ℝ) (hM : 1 ≤ M) (hMN : M ^ 3 ≤ N) :
    sixGridRows M N * (2 * (1 / (1 / (16 * Real.pi * M))) + 4) ≤ 105 ^ 6 * N ^ 3 * M := by
  refine le_trans (le_of_eq ?_) (six_grid_count_le M N hM hMN)
  unfold sixGridRows
  ring

/-- **Fill cost of the Hiary table against its grid count.**  If the table has at most
`sixGridRows M Nt` rows (one FFT of length `2^T` per grid point of the other five variables),
filling it costs at most `105⁶ Nt³ M (φ + 3T + 1)` operations, `T = ⌊log₂ M⌋ + 6`: the grid
cardinality of `CubicTableSixGrid` times a logarithm, at an input-entry cost `φ`. -/
theorem tableFill_le_sixGrid (M Nt φ rows : ℕ) (hM : 1 ≤ M) (hMN : M ^ 3 ≤ Nt)
    (hrows : (rows : ℝ) ≤ sixGridRows (M : ℝ) (Nt : ℝ)) :
    ((rows * tableRowOps M φ (tableFFTLog M) : ℕ) : ℝ) ≤
      105 ^ 6 * (Nt : ℝ) ^ 3 * (M : ℝ) * ((φ : ℝ) + 3 * (tableFFTLog M : ℝ) + 1) := by
  have hMr : (1 : ℝ) ≤ (M : ℝ) := by exact_mod_cast hM
  have hMNr : (M : ℝ) ^ 3 ≤ (Nt : ℝ) := by exact_mod_cast hMN
  have hM0 : 0 < (M : ℝ) := by linarith
  have hπ0 := Real.pi_pos
  have hN0 : 0 < (Nt : ℝ) := by
    have h3 : 1 ≤ (M : ℝ) ^ 3 := one_le_pow₀ hMr
    linarith
  have hgrid := sixGridRows_mul_le (M : ℝ) (Nt : ℝ) hMr hMNr
  have hrows0 : 0 ≤ sixGridRows (M : ℝ) (Nt : ℝ) := sixGridRows_nonneg _ _ hM0 hN0
  have hc1 : 2 * (1 / (1 / (16 * Real.pi * (M : ℝ)))) + 4 = 32 * Real.pi * (M : ℝ) + 4 := by
    field_simp
    ring
  -- the FFT length is at most the `β₁` count
  have hRn : 2 ^ tableFFTLog M ≤ 64 * M := tableFFT_len_le M hM
  have hR64 : ((2 ^ tableFFTLog M : ℕ) : ℝ) ≤ 64 * (M : ℝ) := by exact_mod_cast hRn
  have hpiM : 3 * (M : ℝ) ≤ Real.pi * (M : ℝ) :=
    mul_le_mul_of_nonneg_right Real.pi_gt_three.le hM0.le
  have hR : ((2 ^ tableFFTLog M : ℕ) : ℝ) ≤
      2 * (1 / (1 / (16 * Real.pi * (M : ℝ)))) + 4 := by
    rw [hc1]
    nlinarith
  -- one row costs at most `2^T (φ + 3 T + 1)`
  have hMT : M ≤ 2 ^ tableFFTLog M := by
    have := tableFFT_len_gt M
    omega
  have hrowN := tableRowOps_le M φ (tableFFTLog M) hMT
  have hrow : ((tableRowOps M φ (tableFFTLog M) : ℕ) : ℝ) ≤
      ((2 ^ tableFFTLog M : ℕ) : ℝ) * ((φ : ℝ) + 3 * (tableFFTLog M : ℝ) + 1) := by
    exact_mod_cast hrowN
  have hF : 0 ≤ (φ : ℝ) + 3 * (tableFFTLog M : ℝ) + 1 := by positivity
  have hRnn : 0 ≤ ((2 ^ tableFFTLog M : ℕ) : ℝ) := Nat.cast_nonneg _
  push_cast
  calc (rows : ℝ) * ((tableRowOps M φ (tableFFTLog M) : ℕ) : ℝ)
      ≤ sixGridRows (M : ℝ) (Nt : ℝ) *
          (((2 ^ tableFFTLog M : ℕ) : ℝ) * ((φ : ℝ) + 3 * (tableFFTLog M : ℝ) + 1)) :=
        mul_le_mul hrows hrow (Nat.cast_nonneg _) hrows0
    _ = (sixGridRows (M : ℝ) (Nt : ℝ) * ((2 ^ tableFFTLog M : ℕ) : ℝ)) *
          ((φ : ℝ) + 3 * (tableFFTLog M : ℝ) + 1) := by ring
    _ ≤ (sixGridRows (M : ℝ) (Nt : ℝ) *
          (2 * (1 / (1 / (16 * Real.pi * (M : ℝ)))) + 4)) *
          ((φ : ℝ) + 3 * (tableFFTLog M : ℝ) + 1) :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hR hrows0) hF
    _ ≤ (105 ^ 6 * (Nt : ℝ) ^ 3 * (M : ℝ)) *
          ((φ : ℝ) + 3 * (tableFFTLog M : ℝ) + 1) :=
        mul_le_mul_of_nonneg_right hgrid hF

end ThreeTen
end DirichletDivisor
