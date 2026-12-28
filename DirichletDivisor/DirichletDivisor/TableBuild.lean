import DirichletDivisor.BlockTable

set_option linter.style.whitespace false

namespace DirichletDivisor

open Finset Complex

/-! # Section 5: the moment table as a family of length-`K` Fourier transforms

`T_r(K; q₁,…,q₄) = ∑_{k<K} (k/K)^r e(∑_{j=1}^4 q_j (k/K)^j)`.  Fixing `(q₂,q₃,q₄,r)` and putting
`v_k = (k/K)^r e(q₂(k/K)² + q₃(k/K)³ + q₄(k/K)⁴)`, we get `T = ∑_k v_k e(q₁ k/K)`: the
length-`K` DFT of `v`, read off at `q₁ ∈ [0,K)`.  So the table is `K^5 |Q| (d+1)` transforms. -/

/-- `v_k` for the key `(q₂,q₃,q₄,r)`. -/
noncomputable def vecV (K r : ℕ) (q2 q3 q4 : ℤ) (k : ℕ) : ℂ :=
  ((k : ℂ) / K) ^ r * eC ((q2 : ℝ) * ((k : ℝ) / K) ^ 2 + (q3 : ℝ) * ((k : ℝ) / K) ^ 3
    + (q4 : ℝ) * ((k : ℝ) / K) ^ 4)

/-- The length-`K` DFT of `v`, at frequency `q₁`. -/
noncomputable def dftAt (K : ℕ) (v : ℕ → ℂ) (q1 : ℤ) : ℂ :=
  ∑ k ∈ range K, v k * eC ((q1 : ℝ) * (k : ℝ) / K)

theorem eC_add (x y : ℝ) : eC (x + y) = eC x * eC y := by
  unfold eC
  rw [← Complex.exp_add]; congr 1; push_cast; ring

theorem eC_intReal (m : ℤ) : eC (m : ℝ) = 1 := by
  have := eC_add_int 0 m
  simpa [eC] using this

/-- The moment table entry is the DFT of `v` (for `q₀ = 0`). -/
theorem momT_eq_dft (K r : ℕ) (q : ℕ → ℤ) (h0 : q 0 = 0) :
    momT K 4 r q = dftAt K (vecV K r (q 2) (q 3) (q 4)) (q 1) := by
  unfold momT dftAt vecV
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [mul_assoc, ← eC_add]
  congr 2
  simp [Finset.sum_range_succ, h0]
  ring

/-- The key set of the table: `(q₂,q₃,q₄,r)` with `q₂ ∈ [0,K²)`, `q₃ ∈ [0,K³)`, `q₄ ∈ Q`,
`r ≤ d`. -/
def tableKeySet (K d : ℕ) (Q : Finset ℤ) : Finset ((ℕ × ℕ) × ℤ × ℕ) :=
  ((range (K ^ 2)) ×ˢ (range (K ^ 3))) ×ˢ (Q ×ˢ range (d + 1))

theorem card_tableKeySet (K d : ℕ) (Q : Finset ℤ) :
    (tableKeySet K d Q).card = K ^ 5 * Q.card * (d + 1) := by
  unfold tableKeySet
  simp only [card_product, card_range]
  ring

/-- Ticks to build the table for the key set: per key, form the vector (`K` entries, `cv` ticks
each) and run one length-`K` DFT (all outputs, `cD` ticks). -/
def tableTicks (K d : ℕ) (Q : Finset ℤ) (cv cD : ℕ) : ℕ :=
  (tableKeySet K d Q).card * (K * cv + cD)

/-- Cost of the table: `|keys| (K cv + cD) ≤ 2 L^w K^6 |Q| (d+1)` when `cv, cD/K ≤ L^w`. -/
theorem tableTicks_le (K d : ℕ) (Q : Finset ℤ) (cv cD : ℕ) (Lw : ℝ) (hcv : (cv : ℝ) ≤ Lw)
    (hcD : (cD : ℝ) ≤ Lw * K) (hL : 0 ≤ Lw) :
    (tableTicks K d Q cv cD : ℝ) ≤ 2 * Lw * (K : ℝ) ^ 6 * Q.card * (d + 1) := by
  unfold tableTicks
  rw [card_tableKeySet]
  push_cast
  have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg _
  have h1 : (K : ℝ) * cv + cD ≤ 2 * Lw * K := by nlinarith
  calc ((K : ℝ) ^ 5 * Q.card * (d + 1)) * (K * cv + cD)
      ≤ ((K : ℝ) ^ 5 * Q.card * (d + 1)) * (2 * Lw * K) :=
        mul_le_mul_of_nonneg_left h1 (by positivity)
    _ = 2 * Lw * (K : ℝ) ^ 6 * Q.card * (d + 1) := by ring

/-- The restricted fourth-residue set of a shell: residues mod `K⁴` of `[-⌈C K⁴⌉-1, 1]`
(`C = min(1, 2^{j_X}…)` in the paper; for `C = 1` this is all of `[0,K⁴)`). -/
noncomputable def q4Set (K : ℕ) (C : ℝ) : Finset ℤ :=
  (Finset.Icc (-⌈C * (K : ℝ) ^ 4⌉ - 1) 1).image (fun z => z % ((K : ℤ) ^ 4))

theorem q4Set_subset (K : ℕ) (hK : 0 < K) (C : ℝ) : q4Set K C ⊆ Finset.Ico 0 ((K : ℤ) ^ 4) := by
  intro z hz
  obtain ⟨y, _, rfl⟩ := Finset.mem_image.1 hz
  have hp : 0 < (K : ℤ) ^ 4 := by positivity
  exact Finset.mem_Ico.2 ⟨Int.emod_nonneg _ hp.ne', Int.emod_lt_of_pos _ hp⟩

theorem card_q4Set_le (K : ℕ) (hK : 0 < K) (C : ℝ) (hC0 : 0 ≤ C) :
    ((q4Set K C).card : ℝ) ≤ min ((K : ℝ) ^ 4) (4 + C * (K : ℝ) ^ 4) := by
  refine le_min ?_ ?_
  · have h := Finset.card_le_card (q4Set_subset K hK C)
    rw [Int.card_Ico] at h
    have : (((K : ℤ) ^ 4 - 0).toNat : ℤ) = (K : ℤ) ^ 4 := Int.toNat_of_nonneg (by simp)
    have h2 : ((q4Set K C).card : ℤ) ≤ (K : ℤ) ^ 4 := by
      have : ((q4Set K C).card : ℤ) ≤ (((K : ℤ) ^ 4 - 0).toNat : ℤ) := by exact_mod_cast h
      linarith
    exact_mod_cast h2
  · have h := Finset.card_image_le (s := Finset.Icc (-⌈C * (K : ℝ) ^ 4⌉ - 1) 1)
      (f := fun z => z % ((K : ℤ) ^ 4))
    rw [Int.card_Icc] at h
    push_cast at h
    have hnn : 0 ≤ ⌈C * (K : ℝ) ^ 4⌉ := Int.ceil_nonneg (by positivity)
    have h2 : ((q4Set K C).card : ℤ) ≤ ⌈C * (K : ℝ) ^ 4⌉ + 3 := by
      have : ((q4Set K C).card : ℤ) ≤ ((1 + 1 - (-⌈C * (K : ℝ) ^ 4⌉ - 1)).toNat : ℤ) := by
        exact_mod_cast (show (q4Set K C).card ≤ _ from h)
      rw [Int.toNat_of_nonneg (by omega)] at this
      linarith
    have h3 : ((q4Set K C).card : ℝ) ≤ (⌈C * (K : ℝ) ^ 4⌉ : ℝ) + 3 := by exact_mod_cast h2
    have := Int.ceil_lt_add_one (C * (K : ℝ) ^ 4)
    linarith

/-- Covering: a fourth coefficient `α₄ ∈ [-C K⁴, 0]` has its nearest integer `q₄`
(`|q₄ − α₄| ≤ 1`) represented in `Q` modulo `K⁴`. -/
theorem q4_residue_mem (K : ℕ) (C α q4 : ℝ) (z : ℤ) (hz : (z : ℝ) = q4) (hα0 : α ≤ 0)
    (hα : -(C * (K : ℝ) ^ 4) ≤ α) (hq : |q4 - α| ≤ 1) :
    z % ((K : ℤ) ^ 4) ∈ q4Set K C := by
  refine Finset.mem_image.2 ⟨z, Finset.mem_Icc.2 ⟨?_, ?_⟩, rfl⟩
  · have h1 : (-(⌈C * (K : ℝ) ^ 4⌉ : ℝ) - 1) ≤ z := by
      have := Int.le_ceil (C * (K : ℝ) ^ 4)
      rw [hz]; have := abs_le.1 hq; linarith
    have : (-⌈C * (K : ℝ) ^ 4⌉ - 1 : ℤ) ≤ z := by exact_mod_cast h1
    exact this
  · have h1 : (z : ℝ) ≤ 1 := by rw [hz]; have := abs_le.1 hq; linarith
    exact_mod_cast h1

/-- The shape needed by `BlockCost.htc`: with `Q = q4Set K C`, `C K⁴ ≤ 2 A_X`, `d + 1 ≤ L^w`,
`cv ≤ L^w`, `cD ≤ L^w K`:  `ticks ≤ 8 (L^w)² K⁶ min(K⁴, 1 + A_X)`. -/
theorem tableTicks_q4_le (K d : ℕ) (hK : 0 < K) (C Ax : ℝ) (hC0 : 0 ≤ C) (hCA : C * (K : ℝ) ^ 4 ≤ 2 * Ax)
    (hAx : 0 ≤ Ax) (cv cD : ℕ) (Lw : ℝ) (hcv : (cv : ℝ) ≤ Lw) (hcD : (cD : ℝ) ≤ Lw * K)
    (hd : (d : ℝ) + 1 ≤ Lw) (hL : 0 ≤ Lw) :
    (tableTicks K d (q4Set K C) cv cD : ℝ)
      ≤ 8 * Lw ^ 2 * ((K : ℝ) ^ 6 * min ((K : ℝ) ^ 4) (1 + Ax)) := by
  have h1 := tableTicks_le K d (q4Set K C) cv cD Lw hcv hcD hL
  have h2 := card_q4Set_le K hK C hC0
  have hK4 : (0 : ℝ) ≤ (K : ℝ) ^ 4 := by positivity
  have h3 : min ((K : ℝ) ^ 4) (4 + C * (K : ℝ) ^ 4) ≤ 4 * min ((K : ℝ) ^ 4) (1 + Ax) := by
    rcases le_total ((K : ℝ) ^ 4) (1 + Ax) with h | h
    · rw [min_eq_left h]; exact (min_le_left _ _).trans (by linarith)
    · rw [min_eq_right h]; exact (min_le_right _ _).trans (by linarith)
  have hcard : ((q4Set K C).card : ℝ) ≤ 4 * min ((K : ℝ) ^ 4) (1 + Ax) := h2.trans h3
  have hK6 : (0 : ℝ) ≤ (K : ℝ) ^ 6 := by positivity
  calc (tableTicks K d (q4Set K C) cv cD : ℝ)
      ≤ 2 * Lw * (K : ℝ) ^ 6 * (q4Set K C).card * (d + 1) := h1
    _ ≤ 2 * Lw * (K : ℝ) ^ 6 * (4 * min ((K : ℝ) ^ 4) (1 + Ax)) * Lw :=
        mul_le_mul (mul_le_mul_of_nonneg_left hcard (by positivity)) hd (by positivity)
          (by positivity)
    _ = 8 * Lw ^ 2 * ((K : ℝ) ^ 6 * min ((K : ℝ) ^ 4) (1 + Ax)) := by ring

end DirichletDivisor
