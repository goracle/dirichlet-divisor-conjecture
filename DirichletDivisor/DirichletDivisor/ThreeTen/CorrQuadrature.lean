import DirichletDivisor.ThreeTen.CorrWindow
import DirichletDivisor.ThreeTen.Ledger

set_option linter.style.whitespace false

/-!
# Discharging the ledger's `hCorr` from per-value defect accuracy

`corrSum_eq_window` writes the local correction as `Σ_{m ∈ W} d_{Y,X}(m) E(N − m)` over the
window `W` (`#W ≤ 2L + 1`).  If each defect value `E(N − m)` is computed to within `η`, then

  `|Σ_{m ∈ W} d_{Y,X}(m) Ê(m) − Corr| ≤ Y (2L + 1) η`      (`corr_quadrature`),

because `d_{Y,X}(m) ≤ Y` (`dYX_le`: `a` determines `b`).  `hCorr_of_quadrature` packages
this as the ledger field `hCorr`, with `eQuad = Y (2L+1) η`.

Budget: the ledger wants `eQuad ≤ 1/N`, i.e. `η ≤ 1/(N Y (2L+1)) ≈ N^{-5/3}` at the balance
point — `O(log N)` bits of precision per defect value, one value per window integer.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset MeasureTheory

/-- `d_{Y,X}(m) ≤ Y`: the first coordinate determines the pair. -/
theorem dYX_le (Y X m : ℕ) : dYX Y X m ≤ Y := by
  unfold dYX
  have h := Finset.card_le_card_of_injOn (s := (Icc 1 Y ×ˢ Icc 1 X).filter
      (fun p => p.1 * p.2 = m)) (t := Icc 1 Y) Prod.fst
    (by
      intro p hp
      simp only [Finset.mem_coe, mem_filter, mem_product, mem_Icc] at hp ⊢
      tauto)
    (by
      intro p hp q hq hpq
      simp only [Finset.mem_coe, mem_filter, mem_product, mem_Icc] at hp hq
      have hpos : 0 < p.1 := hp.1.1.1
      have hmul : p.1 * p.2 = p.1 * q.2 := by
        rw [hp.2]
        have hq2 := hq.2
        have hpq' : p.1 = q.1 := hpq
        rw [hpq']
        exact hq2.symm
      exact Prod.ext hpq (Nat.eq_of_mul_eq_mul_left hpos hmul))
  simpa using h

/-- **Correction quadrature.**  Per-value accuracy `η` gives total accuracy `Y (2L+1) η`. -/
theorem corr_quadrature (ψ : Measure ℝ) (L N : ℝ) (Y X : ℕ) (Ehat : ℕ → ℝ) (η : ℝ)
    (hN : 0 ≤ N) (hL : 0 ≤ L) (hη : 0 ≤ η)
    (hE : ∀ m ∈ window N L, |Ehat m - defect ψ (N - (m : ℝ))| ≤ η) :
    |(∑ m ∈ window N L, (dYX Y X m : ℝ) * Ehat m) - corrSum ψ L N Y X|
      ≤ (Y : ℝ) * (2 * L + 1) * η := by
  rw [corrSum_eq_window, ← Finset.sum_sub_distrib]
  have hYη : 0 ≤ (Y : ℝ) * η := mul_nonneg (Nat.cast_nonneg _) hη
  calc |∑ m ∈ window N L, ((dYX Y X m : ℝ) * Ehat m
          - (dYX Y X m : ℝ) * defect ψ (N - (m : ℝ)))|
      ≤ ∑ m ∈ window N L, |(dYX Y X m : ℝ) * Ehat m
          - (dYX Y X m : ℝ) * defect ψ (N - (m : ℝ))| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _m ∈ window N L, (Y : ℝ) * η := by
        refine Finset.sum_le_sum (fun m hm => ?_)
        rw [← mul_sub, abs_mul, abs_of_nonneg (Nat.cast_nonneg _)]
        exact mul_le_mul (by exact_mod_cast dYX_le Y X m) (hE m hm) (abs_nonneg _)
          (Nat.cast_nonneg _)
    _ = ((window N L).card : ℝ) * ((Y : ℝ) * η) := by
        rw [Finset.sum_const, nsmul_eq_mul]
    _ ≤ (2 * L + 1) * ((Y : ℝ) * η) :=
        mul_le_mul_of_nonneg_right (card_window_le N L hN hL) hYη
    _ = (Y : ℝ) * (2 * L + 1) * η := by ring

/-- **The ledger field `hCorr`** from a per-value defect evaluator with accuracy `η n`,
provided `Y (2L + 1) η ≤ eQuad`. -/
theorem hCorr_of_quadrature (N0 : ℝ) (Y X : ℕ → ℕ) (ψ : ℕ → Measure ℝ) (L : ℕ → ℝ)
    (cCorr eQuad η : ℕ → ℝ) (Ehat : ℕ → ℕ → ℝ)
    (hL : ∀ n : ℕ, 0 ≤ L n) (hη : ∀ n : ℕ, 0 ≤ η n)
    (hcomp : ∀ n : ℕ, cCorr n
      = ∑ m ∈ window ((n : ℝ) + 1) (L n), (dYX (Y n) (X n) m : ℝ) * Ehat n m)
    (hacc : ∀ n : ℕ, ∀ m ∈ window ((n : ℝ) + 1) (L n),
      |Ehat n m - defect (ψ n) ((n : ℝ) + 1 - (m : ℝ))| ≤ η n)
    (hbud : ∀ n : ℕ, (Y n : ℝ) * (2 * L n + 1) * η n ≤ eQuad n) :
    ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
      |cCorr n - corrSum (ψ n) (L n) ((n : ℝ) + 1) (Y n) (X n)| ≤ eQuad n := by
  intro n _
  rw [hcomp n]
  exact (corr_quadrature (ψ n) (L n) ((n : ℝ) + 1) (Y n) (X n) (Ehat n) (η n)
    (by positivity) (hL n) (hη n) (hacc n)).trans (hbud n)

end ThreeTen
end DirichletDivisor
