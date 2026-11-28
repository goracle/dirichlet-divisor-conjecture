import DirichletDivisor.CostLedger
import DirichletDivisor.ShellCost

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor

/-! # DRAFT (not compiled): stage-level specification of the 9/28 algorithm

Source: open_items_v3_16.pdf, §3-§5 and "Status of the exponent".
Everything here is a *specification skeleton*.  Definitions are meant to be copied
one-to-one into Julia.  Parameter formulas were checked against the rendered PDF pages.
-/

/-! ## Parameters (all functions of `N = n+1` and the accuracy knob `A`) -/

/-- Correction-window half-width `H = N^{9/28}`. -/
noncomputable def Hpar (N : ℝ) : ℝ := N ^ (9 / 28 : ℝ)

/-- Smoothing scale `L = H / (4 √N)`. -/
noncomputable def Lpar (N : ℝ) : ℝ := Hpar N / (4 * Real.sqrt N)

/-- Dual cutoff `M = ((A+6) ln N)^4 · N / (4 H^2)`.
Matches §3 of the note (verified against the PDF); `M ≍ N^{10/28} (ln N)^4`. -/
noncomputable def Mpar (A N : ℝ) : ℝ :=
  ((A + 6) * Real.log N) ^ 4 * N / (4 * Hpar N ^ 2)

/-- Row-block length in shell `X`: `K_X = ⌊ N^{-11/112} X^{3/8} ⌋`. -/
noncomputable def KX (N X : ℝ) : ℕ := ⌊blkLen N X⌋₊

/-- Fourth-phase coordinate range `A_X = √N · K_X^4 · X^{-3/2}`.
Matches the note (verified against the rendered PDF). -/
noncomputable def AX (N X : ℝ) : ℝ :=
  Real.sqrt N * (KX N X : ℝ) ^ 4 * X ^ (-(3 / 2) : ℝ)

/-- Number of moment-table keys per block shape: `K^6 · min(K^4, 1 + A_X)` (up to polylog). -/
noncomputable def tableKeys (N X : ℝ) : ℝ :=
  (KX N X : ℝ) ^ 6 * min ((KX N X : ℝ) ^ 4) (1 + AX N X)

/-! ## Stage 0: divisor-sum factorization (purely combinatorial, provable) -/

/-- Ordered pairs `(a, b)` with `ab ≤ M`. -/
def divPairs (M : ℕ) : Finset (ℕ × ℕ) :=
  ((Icc 1 M) ×ˢ (Icc 1 M)).filter (fun p => p.1 * p.2 ≤ M)

/-- Truncated term `f(ab)` if `ab ≤ M`, else `0`. -/
def gT (M : ℕ) (f : ℕ → ℝ) (a b : ℕ) : ℝ := if a * b ≤ M then f (a * b) else 0

theorem gT_comm (M : ℕ) (f : ℕ → ℝ) (a b : ℕ) : gT M f a b = gT M f b a := by
  unfold gT
  rw [mul_comm]

/-- The pairs with product `m ∈ [1, M]` are exactly the divisor antidiagonal of `m`. -/
theorem card_divPairs_fiber (M m : ℕ) (hm : m ∈ Icc 1 M) :
    ((divPairs M).filter (fun p => p.1 * p.2 = m)).card = d m := by
  have hfib : (divPairs M).filter (fun p => p.1 * p.2 = m) = Nat.divisorsAntidiagonal m := by
    ext ⟨a, b⟩
    simp only [divPairs, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc,
      Nat.mem_divisorsAntidiagonal]
    rw [Finset.mem_Icc] at hm
    constructor
    · rintro ⟨⟨_, _⟩, h⟩
      exact ⟨h, by omega⟩
    · rintro ⟨h, hm0⟩
      have ha : 1 ≤ a := Nat.pos_of_ne_zero (by rintro rfl; simp at h; omega)
      have hb : 1 ≤ b := Nat.pos_of_ne_zero (by rintro rfl; simp at h; omega)
      have hale : a ≤ a * b := by nlinarith
      have hble : b ≤ a * b := by nlinarith
      exact ⟨⟨⟨⟨ha, by omega⟩, hb, by omega⟩, by omega⟩, h⟩
  rw [hfib]
  unfold d
  rw [← Nat.map_div_right_divisors, Finset.card_map]

/-- `∑_{m ≤ M} d(m) f(m) = ∑_{(a,b), ab ≤ M} f(ab)` (ordered pairs). -/
theorem sum_d_eq_divPairs (M : ℕ) (f : ℕ → ℝ) :
    ∑ m ∈ Icc 1 M, (d m : ℝ) * f m = ∑ p ∈ divPairs M, f (p.1 * p.2) := by
  have hmaps : ∀ p ∈ divPairs M, p.1 * p.2 ∈ Icc 1 M := by
    rintro ⟨a, b⟩ hp
    simp only [divPairs, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc] at hp ⊢
    obtain ⟨⟨⟨ha, _⟩, hb, _⟩, hab⟩ := hp
    exact ⟨by nlinarith, hab⟩
  rw [← Finset.sum_fiberwise_of_maps_to hmaps (fun p => f (p.1 * p.2))]
  refine Finset.sum_congr rfl fun m hm => ?_
  have hconst : ∀ p ∈ (divPairs M).filter (fun p => p.1 * p.2 = m), f (p.1 * p.2) = f m :=
    fun p hp => by rw [(Finset.mem_filter.mp hp).2]
  have key : ∑ i ∈ (divPairs M).filter (fun p => p.1 * p.2 = m), f (i.1 * i.2)
      = (d m : ℝ) * f m := by
    rw [Finset.sum_congr rfl hconst, Finset.sum_const, card_divPairs_fiber M m hm,
      nsmul_eq_mul]
  exact key.symm

/-- `∑_{m ≤ M} d(m) f(m) = 2 ∑_{a ≤ b, ab ≤ M} f(ab) - ∑_{a² ≤ M} f(a²)`. -/
theorem divisor_factorization (M : ℕ) (f : ℕ → ℝ) :
    ∑ m ∈ Icc 1 M, (d m : ℝ) * f m =
      2 * ∑ p ∈ ((Icc 1 M) ×ˢ (Icc 1 M)).filter (fun p => p.1 ≤ p.2 ∧ p.1 * p.2 ≤ M),
          f (p.1 * p.2)
        - ∑ a ∈ (Icc 1 M).filter (fun a => a * a ≤ M), f (a * a) := by
  have hS : ∑ p ∈ divPairs M, f (p.1 * p.2)
      = ∑ a ∈ Icc 1 M, ∑ b ∈ Icc 1 M, gT M f a b := by
    unfold divPairs
    rw [Finset.sum_filter, Finset.sum_product]
    rfl
  have hA : ∑ p ∈ ((Icc 1 M) ×ˢ (Icc 1 M)).filter (fun p => p.1 ≤ p.2 ∧ p.1 * p.2 ≤ M),
        f (p.1 * p.2)
      = ∑ a ∈ Icc 1 M, ∑ b ∈ Icc 1 M, (if a ≤ b then gT M f a b else 0) := by
    rw [Finset.sum_filter, Finset.sum_product]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
    by_cases h1 : a ≤ b <;> by_cases h2 : a * b ≤ M <;> simp [gT, h1, h2]
  have hD : ∑ a ∈ (Icc 1 M).filter (fun a => a * a ≤ M), f (a * a)
      = ∑ a ∈ Icc 1 M, ∑ b ∈ Icc 1 M, (if a = b then gT M f a b else 0) := by
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun a ha => ?_
    rw [Finset.sum_ite_eq, if_pos ha]
    rfl
  have hsym : ∑ a ∈ Icc 1 M, ∑ b ∈ Icc 1 M, (if a ≤ b then gT M f a b else 0)
      = ∑ a ∈ Icc 1 M, ∑ b ∈ Icc 1 M, (if b ≤ a then gT M f a b else 0) := by
    refine Eq.trans Finset.sum_comm
      (Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_)
    rw [gT_comm M f y x]
  have hsplit : ∑ a ∈ Icc 1 M, ∑ b ∈ Icc 1 M, (if a ≤ b then gT M f a b else 0)
      + ∑ a ∈ Icc 1 M, ∑ b ∈ Icc 1 M, (if b ≤ a then gT M f a b else 0)
      = ∑ a ∈ Icc 1 M, ∑ b ∈ Icc 1 M, gT M f a b
      + ∑ a ∈ Icc 1 M, ∑ b ∈ Icc 1 M, (if a = b then gT M f a b else 0) := by
    simp only [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
    rcases lt_trichotomy a b with h | h | h
    · simp [h, h.le, h.ne, not_le.mpr h]
    · subst h
      simp
    · simp [h.le, not_le.mpr h, h.ne']
  rw [sum_d_eq_divPairs, hS, hA, hD]
  linarith [hsym, hsplit]

/-! ## Stage inventory: what each cost field must count

| field        | content (per note)                                   | target exponent |
|--------------|------------------------------------------------------|-----------------|
| blockCost    | `∑_X X/K_X` full blocks × polylog                    | 9/28            |
| tableCost    | `∑_X K_X^? · min(K_X^4, 1+A_X)` Bluestein tables     | 9/28            |
| rowCost      | terminal incomplete rows, `K_X · √X`                  | 6/28            |
| diagCost     | diagonal `a² ≤ M`, `√M` evaluations                   | 5/28            |
| smallCost    | direct shells `X ≤ N^{9/28}`                          | 9/28            |
| localCost    | `H` correction integers × `factorCost`                | 9/28 + o(1)     |

`smallCost` is 9/28 (fixed in `CostLedger.lean`; it was 5/28, contradicting the note).
-/

/-! ## Shell schedule -/

/-- Dyadic shells `[X, 2X)` covering `(N^{9/28}, M]`, as the list of lower endpoints. -/
noncomputable def shellStarts (N M : ℝ) : List ℝ :=
  (List.range (Nat.clog 2 ⌈M⌉₊)).map (fun j => (2 : ℝ) ^ j)
    |>.filter (fun X => N ^ (9 / 28 : ℝ) < 2 * X ∧ X ≤ M)

end DirichletDivisor
