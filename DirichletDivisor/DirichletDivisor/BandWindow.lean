module
public import DirichletDivisor.BandColumn
public import DirichletDivisor.ThreeTen.CorrWindow

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-! # Near and far columns

Column `a ≤ Y` has argument `y = N/a`.  A column is *near* if `y` is within `z0` of an integer `b`;
then the integer `ab` lies in the window `|N − m| < Y z0`.  Near columns are counted through the
existing window machinery (`CorrWindow`); far columns are negligible by `far_column_band_small`. -/

/-- Threshold: `T z0 = (A ln N / dilC)^2`, so far columns have `dilC √(T z) ≥ A ln N`. -/
noncomputable def nearThreshold (T N A : ℝ) : ℝ := (A * Real.log N / dilC) ^ 2 / T

theorem band_far_of_not_near (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (y N A : ℝ) (hN : 1 ≤ N) (hA : 0 ≤ A)
    (hb : A * Real.log N ≤ (dilC / 2) * Real.sqrt (T / 2))
    (hfar : nearThreshold T N A ≤ |y - (round y : ℝ)|) :
    |∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * y)|
      ≤ T⁻¹ * (3 * dilK * (1 + (1 + 768 / dilC ^ 4)) * Real.exp (-(A * Real.log N)) * (1 / 2)) := by
  have hTpos : 0 < T := by linarith
  have hdc := dilC_pos
  have hlog : 0 ≤ Real.log N := Real.log_nonneg hN
  have hq : 0 ≤ A * Real.log N / dilC := by positivity
  refine far_column_band_small T hT m M hm1 hmT hMT y N A (by linarith) ?_ hb
  have h1 : (A * Real.log N / dilC) ^ 2 ≤ T * |y - (round y : ℝ)| := by
    unfold nearThreshold at hfar
    rw [div_le_iff₀ hTpos] at hfar
    linarith
  have h2 : A * Real.log N / dilC ≤ Real.sqrt (T * |y - (round y : ℝ)|) :=
    Real.le_sqrt_of_sq_le h1
  have h3 : A * Real.log N ≤ dilC * Real.sqrt (T * |y - (round y : ℝ)|) := by
    have := mul_le_mul_of_nonneg_left h2 hdc.le
    rwa [mul_div_cancel₀ _ hdc.ne'] at this
  exact h3

/-- The near columns: `a ∈ [1,Y]` with `N/a` within `z0` of an integer. -/
noncomputable def nearCols (N : ℝ) (Y : ℕ) (z0 : ℝ) : Finset ℕ :=
  (Icc 1 Y).filter (fun a => |N / (a : ℝ) - (round (N / (a : ℝ)) : ℝ)| < z0)

theorem nearCols_card_le (N z0 : ℝ) (Y : ℕ) (hY : (Y : ℝ) ≤ N) (hz : 0 ≤ z0) :
    ((nearCols N Y z0).card : ℝ)
      ≤ ∑ m ∈ window N ((Y : ℝ) * z0), (dYX Y (⌊N⌋₊ + 1) m : ℝ) := by
  set X : ℕ := ⌊N⌋₊ + 1 with hX
  set P := ((Icc 1 Y ×ˢ Icc 1 X).filter
    (fun p : ℕ × ℕ => |N - ((p.1 * p.2 : ℕ) : ℝ)| < (Y : ℝ) * z0)) with hP
  have hmap : ∀ a ∈ nearCols N Y z0, (a, (round (N / (a : ℝ))).toNat) ∈ P := by
    intro a ha
    unfold nearCols at ha
    rw [mem_filter, mem_Icc] at ha
    obtain ⟨⟨ha1, haY⟩, hnear⟩ := ha
    have hapos : (0 : ℝ) < a := by exact_mod_cast ha1
    have haYr : (a : ℝ) ≤ Y := by exact_mod_cast haY
    have hr1 : 1 ≤ N / (a : ℝ) := by
      rw [le_div_iff₀ hapos]; linarith
    have hrN : N / (a : ℝ) ≤ N := by
      rw [div_le_iff₀ hapos]
      have : (1 : ℝ) ≤ a := by exact_mod_cast ha1
      nlinarith [show (0:ℝ) ≤ N by linarith]
    set k : ℤ := round (N / (a : ℝ)) with hk
    have hd := abs_sub_round (N / (a : ℝ))
    rw [← hk] at hd
    have hd' := abs_le.mp hd
    have hk_lo : (1 : ℝ) / 2 ≤ (k : ℝ) := by linarith [hd'.2]
    have hk_hi : (k : ℝ) ≤ N + 1 / 2 := by linarith [hd'.1]
    have hk0 : 0 ≤ k := by
      have : (0 : ℝ) < (k : ℝ) := by linarith
      exact_mod_cast this.le
    have hkc : ((k.toNat : ℕ) : ℝ) = (k : ℝ) := by
      have := Int.toNat_of_nonneg hk0
      exact_mod_cast congrArg (fun z : ℤ => (z : ℝ)) this
    have hk1 : 1 ≤ k.toNat := by
      have : (0 : ℝ) < ((k.toNat : ℕ) : ℝ) := by rw [hkc]; linarith
      exact_mod_cast this
    have hkX : k.toNat ≤ X := by
      have h1 : N < (⌊N⌋₊ : ℝ) + 1 := Nat.lt_floor_add_one N
      have : ((k.toNat : ℕ) : ℝ) < ((⌊N⌋₊ + 2 : ℕ) : ℝ) := by
        rw [hkc]; push_cast; linarith
      have := Nat.cast_lt.mp this
      omega
    rw [hP, mem_filter, mem_product, mem_Icc, mem_Icc]
    refine ⟨⟨⟨ha1, haY⟩, ⟨hk1, hkX⟩⟩, ?_⟩
    have hprod : N - ((a * k.toNat : ℕ) : ℝ) = (a : ℝ) * (N / (a : ℝ) - (k : ℝ)) := by
      push_cast
      rw [hkc]
      field_simp
    show |N - ((a * k.toNat : ℕ) : ℝ)| < (Y : ℝ) * z0
    rw [hprod, abs_mul, abs_of_pos hapos]
    calc (a : ℝ) * |N / (a : ℝ) - (k : ℝ)| < (a : ℝ) * z0 :=
          mul_lt_mul_of_pos_left hnear hapos
      _ ≤ (Y : ℝ) * z0 := mul_le_mul_of_nonneg_right haYr hz
  have hinj : Set.InjOn (fun a : ℕ => (a, (round (N / (a : ℝ))).toNat)) (nearCols N Y z0) := by
    intro a _ b _ hab
    exact (Prod.mk.inj hab).1
  have h1 : (nearCols N Y z0).card ≤ P.card :=
    Finset.card_le_card_of_injOn (fun a : ℕ => (a, (round (N / (a : ℝ))).toNat)) hmap hinj
  have h2 : P.card = ∑ m ∈ window N ((Y : ℝ) * z0), dYX Y X m := by
    rw [Finset.card_eq_sum_card_fiberwise (f := fun p : ℕ × ℕ => p.1 * p.2)
      (t := window N ((Y : ℝ) * z0)) (prod_mem_window N ((Y : ℝ) * z0) Y X)]
    refine Finset.sum_congr rfl (fun m hm => ?_)
    exact card_fiber N ((Y : ℝ) * z0) Y X m hm
  have h3 : (nearCols N Y z0).card ≤ ∑ m ∈ window N ((Y : ℝ) * z0), dYX Y X m := by
    rw [← h2]; exact h1
  exact_mod_cast h3

end ThreeTen
end DirichletDivisor
