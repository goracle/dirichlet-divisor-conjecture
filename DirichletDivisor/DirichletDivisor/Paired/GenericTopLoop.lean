import DirichletDivisor.Paired.GenericTopNode
import DirichletDivisor.Sladkey.WeightedTop

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# Generic-weight local S3 telescope

Copies of the weight-specific `WeightedTop.lean` lemmas
(`weightedTopFirstStrip_add_newS3_eq_oldS3Prefix`,
`weightedTopSecondStrip_add_nodeBand_eq_oldS3Suffix`,
`weightedTopLocalS3Telescope`, `..._of_sqrt`,
`weightedTopNodeHyperbolaBand_sum_eq_nat`) with the summand `n + 1 - x*y`
replaced by `F (x*y)` for an arbitrary `F : ℤ → R`, `R` an additive
commutative group.  Statements and proofs are the originals; the weight is
opaque throughout.  `S3G` is the nested-sum form of `weightedS3`.

The helper lemmas the originals use that were `private` and independent of the
weight are made public in `WeightedTop.lean`.
-/

variable {R : Type*} [AddCommGroup R] (F : ℤ → R)

/-- Generic residual region `S3`, as a nested sum. -/
def S3G (n xMin x2 a2 y2 : ℕ) : R :=
  ∑ x ∈ Finset.Icc xMin (x2 - 1),
    ∑ y ∈ Finset.Icc (a2 * (x2 - x) + y2 + 1) (n / x),
      F ((x : ℤ) * (y : ℤ))

theorem weightedTop_sum_Icc_concatG
    (a b m : ℕ) (hab : a ≤ b) (f : ℕ → R) :
    (∑ x ∈ Finset.Icc a b, f x) +
        (∑ x ∈ Finset.Icc (b + 1) (b + m), f x) =
      ∑ x ∈ Finset.Icc a (b + m), f x := by
  induction m with
  | zero =>
      simp
  | succ m ih =>
      by_cases hm : m = 0
      · subst m
        calc
          (∑ x ∈ Finset.Icc a b, f x) +
              (∑ x ∈ Finset.Icc (b + 1) (b + 1), f x) =
            (∑ x ∈ Finset.Icc a b, f x) + f (b + 1) := by simp
          _ = ∑ x ∈ Finset.Icc a (b + 1), f x := by
            rw [Finset.sum_Icc_succ_top (by omega : a ≤ b + 1)]
      · have hsecond :
            (∑ x ∈ Finset.Icc (b + 1) (b + (m + 1)), f x) =
              (∑ x ∈ Finset.Icc (b + 1) (b + m), f x) + f (b + m + 1) := by
          change
            (∑ x ∈ Finset.Icc (b + 1) ((b + m) + 1), f x) =
              (∑ x ∈ Finset.Icc (b + 1) (b + m), f x) + f ((b + m) + 1)
          exact Finset.sum_Icc_succ_top (by omega : b + 1 ≤ b + m + 1) f
        have hlast :
            (∑ x ∈ Finset.Icc a (b + (m + 1)), f x) =
              (∑ x ∈ Finset.Icc a (b + m), f x) + f (b + m + 1) := by
          change
            (∑ x ∈ Finset.Icc a ((b + m) + 1), f x) =
              (∑ x ∈ Finset.Icc a (b + m), f x) + f ((b + m) + 1)
          exact Finset.sum_Icc_succ_top (by omega : a ≤ b + m + 1) f
        calc
          (∑ x ∈ Finset.Icc a b, f x) +
              (∑ x ∈ Finset.Icc (b + 1) (b + (m + 1)), f x) =
            (∑ x ∈ Finset.Icc a b, f x) +
              ((∑ x ∈ Finset.Icc (b + 1) (b + m), f x) + f (b + m + 1)) := by
                rw [hsecond]
          _ = (∑ x ∈ Finset.Icc a b, f x) +
                (∑ x ∈ Finset.Icc (b + 1) (b + m), f x) +
                f (b + m + 1) := by first | abel | ring
          _ = (∑ x ∈ Finset.Icc a (b + m), f x) +
                f (b + m + 1) := by rw [ih]
          _ = ∑ x ∈ Finset.Icc a (b + (m + 1)), f x := by
                rw [hlast]

theorem weightedTop_sum_Icc_add_lastG
    (a b : ℕ) (hab : a ≤ b) (hb : 0 < b)
    (f : ℕ → R) (hfb : f b = 0) :
    (∑ x ∈ Finset.Icc a (b - 1), f x) =
      ∑ x ∈ Finset.Icc a b, f x := by
  by_cases heq : a = b
  · subst b
    have he : Finset.Icc a (a - 1) = ∅ := by
      ext x
      simp [Finset.mem_Icc]
      omega
    simp [he, hfb]
  · have hpre : a ≤ b - 1 := by omega
    have hsucc : b - 1 + 1 = b := Nat.sub_add_cancel (by omega)
    have hsum :
        (∑ x ∈ Finset.Icc a b, f x) =
          (∑ x ∈ Finset.Icc a (b - 1), f x) + f b := by
      have hsum' := Finset.sum_Icc_succ_top
        (show a ≤ (b - 1) + 1 by omega) (f := f)
      simpa [hsucc] using hsum'
    rw [hsum, hfb, add_zero]

theorem weightedTopNodeHyperbolaBandNat_column_sumG
    (n a2 x c2 c5 : ℕ)
    (hx : 0 < x) (hOldBound : a2 * x ≤ c2) :
    Finset.sum (Finset.Icc (1 : ℕ) n) (fun y : ℕ =>
      if c2 - a2 * x + 1 ≤ y ∧
          (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) + 1 ≤ (y : ℤ) ∧
          x * y ≤ n then
        F ((x : ℤ) * (y : ℤ))
      else 0) =
    Finset.sum
      (Finset.Icc
        (weightedTopNodeHyperbolaLower a2 c2 c5 x + 1) (n / x) : Finset ℕ)
      (fun y : ℕ => F ((x : ℤ) * (y : ℤ))) := by
  classical
  have hset :
      (Finset.Icc (1 : ℕ) n).filter
          (fun y =>
            c2 - a2 * x + 1 ≤ y ∧
              (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) + 1 ≤ (y : ℤ) ∧
              x * y ≤ n) =
        (Finset.Icc (weightedTopNodeHyperbolaLower a2 c2 c5 x + 1)
          (n / x) : Finset ℕ) := by
    ext y
    simp only [Finset.mem_filter, Finset.mem_Icc]
    constructor
    · rintro ⟨⟨hylo, hyhi⟩, hOld, hNew, hxy⟩
      have hLower :=
        (weightedTopNodeHyperbolaLower_spec a2 c2 c5 x y hOldBound).2
          ⟨hOld, hNew⟩
      have hUpper : y ≤ n / x := by
        apply (Nat.le_div_iff_mul_le hx).2
        simpa [Nat.mul_comm] using hxy
      exact ⟨hLower, hUpper⟩
    · rintro ⟨hLower, hUpper⟩
      have hylo : 1 ≤ y := by omega
      have hyhi : y ≤ n := by
        exact le_trans hUpper (Nat.div_le_self n x)
      have hxy : x * y ≤ n := by
        have h := (Nat.le_div_iff_mul_le hx).1 hUpper
        simpa [Nat.mul_comm] using h
      rcases (weightedTopNodeHyperbolaLower_spec a2 c2 c5 x y
        hOldBound).1 hLower with ⟨hOld, hNew⟩
      exact ⟨⟨hylo, hyhi⟩, hOld, hNew, hxy⟩
  rw [← Finset.sum_filter, hset]

theorem weightedTopNodeHyperbolaBandNat_sum_eq_boxColumnsG
    (n a2 x2 x5 c2 c5 : ℕ) :
    Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => F ((p.1 : ℤ) * (p.2 : ℤ))) =
      ∑ x ∈ Finset.Icc (x5 + 1) (x2 - 1),
        ∑ y ∈ Finset.Icc (1 : ℕ) n,
          if c2 - a2 * x + 1 ≤ y ∧
              (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) + 1 ≤
                (y : ℤ) ∧
              x * y ≤ n then
            F ((x : ℤ) * (y : ℤ))
          else 0 := by
  classical
  unfold weightedTopNodeHyperbolaBandNat
  rw [Finset.sum_filter, Finset.sum_product]
/--
The complete natural tangent band is a nested sum of quotient intervals.
Its lower endpoint is the larger of the old and new tangent lines.
-/

theorem weightedTopNodeHyperbolaBandNat_sum_eq_nestedIntervalsG
    (n a2 x2 x5 c2 c5 y2 : ℕ)
    (hC2form : c2 = a2 * x2 + y2) :
    Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => F ((p.1 : ℤ) * (p.2 : ℤ))) =
      Finset.sum (Finset.Icc (x5 + 1) (x2 - 1) : Finset ℕ)
        (fun x : ℕ =>
          Finset.sum
            (Finset.Icc
              (weightedTopNodeHyperbolaLower a2 c2 c5 x + 1) (n / x) : Finset ℕ)
            (fun y : ℕ => F ((x : ℤ) * (y : ℤ)))) := by
  classical
  rw [weightedTopNodeHyperbolaBandNat_sum_eq_boxColumnsG F]
  refine Finset.sum_congr rfl ?_
  intro x hx
  have hxlo : x5 + 1 ≤ x := (Finset.mem_Icc.mp hx).1
  have hxhi : x ≤ x2 - 1 := (Finset.mem_Icc.mp hx).2
  have hxle : x ≤ x2 := by omega
  have hOldBound : a2 * x ≤ c2 := by
    calc
      a2 * x ≤ a2 * x2 := Nat.mul_le_mul_left a2 (by omega)
      _ ≤ c2 := by rw [hC2form]; omega
  exact weightedTopNodeHyperbolaBandNat_column_sumG F n a2 x c2 c5
    (by omega) hOldBound

theorem weightedTopNodeHyperbolaBandNat_sum_eq_piecewiseLowerG
    (n a2 x2 x5 c2 c5 y2 : ℕ)
    (hC2form : c2 = a2 * x2 + y2) :
    Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => F ((p.1 : ℤ) * (p.2 : ℤ))) =
      Finset.sum (Finset.Icc (x5 + 1) (x2 - 1) : Finset ℕ)
        (fun x : ℕ =>
          Finset.sum
            (Finset.Icc
              ((if x < c5 - c2 then c5 - (a2 + 1) * x
                else c2 - a2 * x) + 1) (n / x) : Finset ℕ)
            (fun y : ℕ => F ((x : ℤ) * (y : ℤ)))) := by
  classical
  rw [weightedTopNodeHyperbolaBandNat_sum_eq_nestedIntervalsG F
    n a2 x2 x5 c2 c5 y2 hC2form]
  refine Finset.sum_congr rfl ?_
  intro x hx
  have hxlo : x5 + 1 ≤ x := (Finset.mem_Icc.mp hx).1
  have hxhi : x ≤ x2 - 1 := (Finset.mem_Icc.mp hx).2
  have hxle : x ≤ x2 := by omega
  have hOldBound : a2 * x ≤ c2 := by
    calc
      a2 * x ≤ a2 * x2 := Nat.mul_le_mul_left a2 (by omega)
      _ ≤ c2 := by rw [hC2form]; omega
  by_cases hNew : x < c5 - c2
  · have hcx : c2 + x ≤ c5 := by omega
    have hNewBound : (a2 + 1) * x ≤ c5 := by
      calc
        (a2 + 1) * x = a2 * x + x := by first | abel | ring
        _ ≤ c2 + x := Nat.add_le_add_right hOldBound x
        _ ≤ c5 := hcx
    have hLowerCast :
        (weightedTopNodeHyperbolaLower a2 c2 c5 x : ℤ) =
          ((c5 - (a2 + 1) * x : ℕ) : ℤ) := by
      calc
        (weightedTopNodeHyperbolaLower a2 c2 c5 x : ℤ) =
            (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) :=
          weightedTopNodeHyperbolaLower_cast_eq_new
            a2 c2 c5 x hOldBound hNew
        _ = ((c5 - (a2 + 1) * x : ℕ) : ℤ) := by
          rw [Nat.cast_sub hNewBound]
          push_cast
          first | abel | ring
    have hLower :
        weightedTopNodeHyperbolaLower a2 c2 c5 x =
          c5 - (a2 + 1) * x := by
      exact_mod_cast hLowerCast
    rw [hLower]
    simp [hNew]
  · have hOld : c5 - c2 ≤ x := by omega
    have hLowerCast :
        (weightedTopNodeHyperbolaLower a2 c2 c5 x : ℤ) =
          ((c2 - a2 * x : ℕ) : ℤ) := by
      calc
        (weightedTopNodeHyperbolaLower a2 c2 c5 x : ℤ) =
            (c2 : ℤ) - (a2 : ℤ) * (x : ℤ) :=
          weightedTopNodeHyperbolaLower_cast_eq_old
            a2 c2 c5 x hOldBound hOld
        _ = ((c2 - a2 * x : ℕ) : ℤ) := by
          rw [Nat.cast_sub hOldBound]
          push_cast
          first | abel | ring
    have hLower :
        weightedTopNodeHyperbolaLower a2 c2 c5 x =
          c2 - a2 * x := by
      exact_mod_cast hLowerCast
    rw [hLower]
    simp [hNew]

theorem weightedTopSecondStripColumn_add_newBand_eq_oldG
    (n a2 x2 y2 c2 c5 x : ℕ)
    (hC2form : c2 = a2 * x2 + y2)
    (hxle : x ≤ x2)
    (hxCross : x < c5 - c2)
    (hline : c5 - (a2 + 1) * x ≤ n / x) :
    (∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
        (c2 - a2 * x + (c5 - c2 - x)),
      (F ((x : ℤ) * (y : ℤ)))) +
      (∑ y ∈ Finset.Icc (c5 - (a2 + 1) * x + 1) (n / x),
        (F ((x : ℤ) * (y : ℤ)))) =
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
      (F ((x : ℤ) * (y : ℤ))) := by
  classical
  have hOldBound : a2 * x ≤ c2 := by
    rw [hC2form]
    calc
      a2 * x ≤ a2 * x2 := Nat.mul_le_mul_left a2 hxle
      _ ≤ a2 * x2 + y2 := Nat.le_add_right _ _
  have hc2 : c2 ≤ c5 := by omega
  have hxCross' : x ≤ c5 - c2 := by omega
  have hUpper := weightedTopSecondStrip_upper_eq_newTangent
    a2 c2 c5 x hOldBound hc2 hxCross'
  have hGap : 1 ≤ c5 - c2 - x := by omega
  have hLower : c2 - a2 * x + 1 ≤ c5 - (a2 + 1) * x := by
    rw [← hUpper]
    omega
  have hConcat := weightedTop_sum_Icc_concatG
    (c2 - a2 * x + 1)
    (c5 - (a2 + 1) * x)
    (n / x - (c5 - (a2 + 1) * x))
    hLower
    (fun y => F ((x : ℤ) * (y : ℤ)))
  have hEnd :
      c5 - (a2 + 1) * x +
        (n / x - (c5 - (a2 + 1) * x)) = n / x :=
    Nat.add_sub_of_le hline
  rw [hEnd] at hConcat
  simpa [hUpper] using hConcat

theorem weightedTopNodePiecewiseBandColumn_eq_oldG
    (n a2 c2 c5 x : ℕ)
    (hxCross : c5 - c2 ≤ x) :
    (∑ y ∈ Finset.Icc
        ((if x < c5 - c2 then c5 - (a2 + 1) * x
          else c2 - a2 * x) + 1) (n / x),
      (F ((x : ℤ) * (y : ℤ)))) =
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
      (F ((x : ℤ) * (y : ℤ))) := by
  have hnot : ¬ x < c5 - c2 := by omega
  simp [hnot]

theorem weightedTopSecondStripColumn_x5_eq_oldG
    (n a2 x2 y2 x5 y5 c2 c5 : ℕ)
    (hx5pos : 0 < x5)
    (hx5x2 : x5 ≤ x2)
    (hCross : x5 ≤ c5 - c2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hy5 : y5 = n / x5) :
    (∑ y ∈ Finset.Icc (c2 - a2 * x5 + 1)
        (c2 - a2 * x5 + (c5 - c2 - x5)),
      (F ((x5 : ℤ) * (y : ℤ)))) =
    ∑ y ∈ Finset.Icc (c2 - a2 * x5 + 1) (n / x5),
      (F ((x5 : ℤ) * (y : ℤ))) := by
  have hOldBound : a2 * x5 ≤ c2 := by
    rw [hC2form]
    calc
      a2 * x5 ≤ a2 * x2 := Nat.mul_le_mul_left a2 hx5x2
      _ ≤ a2 * x2 + y2 := Nat.le_add_right _ _
  have hc2 : c2 ≤ c5 := by omega
  have hUpper := weightedTopSecondStrip_upper_eq_newTangent
    a2 c2 c5 x5 hOldBound hc2 hCross
  have hNew : c5 - (a2 + 1) * x5 = y5 := by
    rw [hC5form]
    omega
  rw [hUpper, hNew, hy5]

/-
The second M-strip and the node hyperbola band recover the old S3 columns
from x₅ through x₂-1.  The column decomposition is split at the crossing
d = c₅-c₂: the x₅ column is entirely in the second strip, before d the
strip and band are adjacent, and from d onward the band is already the
whole old column.  The pre-crossing interval is allowed to be empty.
-/
/--
If the new top-loop node has zero height, its right polygon strip, its
hyperbola band, and every old S3 column to the right of x₅ are empty.  This is
the exact boundary case where Python's SR call receives h=0.
-/

theorem weightedTopSecondStrip_add_nodeBand_eq_oldS3SuffixG
    (n a2 x2 y2 x5 y5 c2 c5 : ℕ)
    (hx5pos : 0 < x5)
    (hx5cross : x5 < c5 - c2)
    (hcrossx2 : c5 - c2 ≤ x2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hy5 : y5 = n / x5)
    (hline : ∀ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1),
      c5 - (a2 + 1) * x ≤ n / x) :
    (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
          (c2 - a2 * x + (c5 - c2 - x)),
        (F ((x : ℤ) * (y : ℤ)))) +
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => F ((p.1 : ℤ) * (p.2 : ℤ))) =
    ∑ x ∈ Finset.Icc x5 (x2 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
        (F ((x : ℤ) * (y : ℤ))) := by
  classical
  let wt : ℕ → ℕ → ℤ := fun x y =>
    F ((x : ℤ) * (y : ℤ))
  let stripCol : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
      (c2 - a2 * x + (c5 - c2 - x)), wt x y
  let bandCol : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc
      ((if x < c5 - c2 then c5 - (a2 + 1) * x
        else c2 - a2 * x) + 1) (n / x), wt x y
  let oldCol : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x), wt x y

  have hdpos : 0 < c5 - c2 := by omega
  have hx5x2 : x5 ≤ x2 := by omega

  have hStripSplit :
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1), stripCol x) =
        stripCol x5 +
          (∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), stripCol x) := by
    have hconcat := weightedTop_sum_Icc_concatG
      x5 x5 (c5 - c2 - 1 - x5) (by omega) stripCol
    have hend : x5 + (c5 - c2 - 1 - x5) = c5 - c2 - 1 := by omega
    rw [hend] at hconcat
    simpa using hconcat.symm

  have hSplit (f : ℕ → R) :
      (∑ x ∈ Finset.Icc (x5 + 1) (x2 - 1), f x) =
        (∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), f x) +
        (∑ x ∈ Finset.Icc (c5 - c2) (x2 - 1), f x) := by
    by_cases hpre : x5 + 1 ≤ c5 - c2 - 1
    · have hconcat := weightedTop_sum_Icc_concatG
        (x5 + 1) (c5 - c2 - 1) (x2 - (c5 - c2)) hpre f
      have hend :
          c5 - c2 - 1 + (x2 - (c5 - c2)) = x2 - 1 := by omega
      have hstart : c5 - c2 - 1 + 1 = c5 - c2 := by omega
      rw [hend, hstart] at hconcat
      exact hconcat.symm
    · have hcrossEq : c5 - c2 = x5 + 1 := by omega
      have hlast : c5 - c2 - 1 = x5 := by omega
      have hempty : Finset.Icc (x5 + 1) x5 = ∅ := by
        ext x
        simp
      simp [hcrossEq, hlast, hempty]

  have hBand :
      Finset.sum
          (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
          (fun p : ℕ × ℕ => wt p.1 p.2) =
        ∑ x ∈ Finset.Icc (x5 + 1) (x2 - 1), bandCol x := by
    simpa [wt, bandCol] using
      (weightedTopNodeHyperbolaBandNat_sum_eq_piecewiseLowerG F
        n a2 x2 x5 c2 c5 y2 hC2form)

  have hPre :
      (∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), stripCol x) +
        (∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), bandCol x) =
      ∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), oldCol x := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro x hx
    have hxlo := (Finset.mem_Icc.mp hx).1
    have hxhi := (Finset.mem_Icc.mp hx).2
    have hxCross : x < c5 - c2 := by omega
    have hxle : x ≤ x2 := by omega
    have hcol := weightedTopSecondStripColumn_add_newBand_eq_oldG F
      n a2 x2 y2 c2 c5 x hC2form hxle hxCross (hline x hx)
    simpa [stripCol, bandCol, oldCol, wt, if_pos hxCross] using hcol

  have hPost :
      (∑ x ∈ Finset.Icc (c5 - c2) (x2 - 1), bandCol x) =
        ∑ x ∈ Finset.Icc (c5 - c2) (x2 - 1), oldCol x := by
    apply Finset.sum_congr rfl
    intro x hx
    have hxCross : c5 - c2 ≤ x := (Finset.mem_Icc.mp hx).1
    have hcol := weightedTopNodePiecewiseBandColumn_eq_oldG F
      n a2 c2 c5 x hxCross
    simp [bandCol, oldCol, wt, if_neg (by omega : ¬ x < c5 - c2)]

  have hX5 :
      stripCol x5 = oldCol x5 := by
    have hcol := weightedTopSecondStripColumn_x5_eq_oldG F
      n a2 x2 y2 x5 y5 c2 c5 hx5pos hx5x2
      (by omega) hC2form hC5form hy5
    simpa [stripCol, oldCol, wt] using hcol

  have hOldSplit :
      oldCol x5 +
          (∑ x ∈ Finset.Icc (x5 + 1) (x2 - 1), oldCol x) =
        ∑ x ∈ Finset.Icc x5 (x2 - 1), oldCol x := by
    have hconcat := weightedTop_sum_Icc_concatG
      x5 x5 (x2 - 1 - x5) (by omega) oldCol
    have hend : x5 + (x2 - 1 - x5) = x2 - 1 := by omega
    rw [hend] at hconcat
    simpa using hconcat

  calc
    (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1), stripCol x) +
        Finset.sum
          (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
          (fun p : ℕ × ℕ => wt p.1 p.2) =
      (stripCol x5 +
          (∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), stripCol x)) +
        ((∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), bandCol x) +
          (∑ x ∈ Finset.Icc (c5 - c2) (x2 - 1), bandCol x)) := by
            rw [hStripSplit, hBand, hSplit]
    _ =
      (stripCol x5 +
          ((∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), stripCol x) +
            (∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), bandCol x))) +
        (∑ x ∈ Finset.Icc (c5 - c2) (x2 - 1), bandCol x) := by first | abel | ring
    _ =
      (oldCol x5 +
          (∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), oldCol x)) +
        (∑ x ∈ Finset.Icc (c5 - c2) (x2 - 1), oldCol x) := by
          rw [hX5, hPre, hPost]
    _ =
      oldCol x5 +
        (∑ x ∈ Finset.Icc (x5 + 1) (x2 - 1), oldCol x) := by
          rw [hSplit oldCol]
          first | abel | ring
    _ = ∑ x ∈ Finset.Icc x5 (x2 - 1), oldCol x := hOldSplit

theorem weightedTopFirstStrip_add_newS3_eq_oldS3PrefixG
    (n xMin x2 x4 a2 y2 y4 c2 c4 : ℕ)
    (hxMin : 0 < xMin)
    (hxMin4 : xMin ≤ x4)
    (hx4x2 : x4 ≤ x2)
    (hx4c4 : x4 ≤ c4 - c2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hy4 : y4 = n / x4)
    (hline : ∀ x ∈ Finset.Icc xMin x4,
      c4 - (a2 + 1) * x ≤ n / x) :
    (∑ x ∈ Finset.Icc xMin x4,
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
          (c2 - a2 * x + (c4 - c2 - x)),
        (F ((x : ℤ) * (y : ℤ)))) +
      S3G F n xMin x4 (a2 + 1) y4 =
    ∑ x ∈ Finset.Icc xMin x4,
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
        (F ((x : ℤ) * (y : ℤ))) := by
  classical
  let wt : ℕ → ℕ → ℤ := fun x y =>
    F ((x : ℤ) * (y : ℤ))
  let oldCol : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x), wt x y
  let stripCol : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
      (c2 - a2 * x + (c4 - c2 - x)), wt x y
  let newCol : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc ((a2 + 1) * (x4 - x) + y4 + 1)
      (n / x), wt x y

  have hx4pos : 0 < x4 := lt_of_lt_of_le hxMin hxMin4

  have hOldForm (x : ℕ) (hx : x ∈ Finset.Icc xMin x4) :
      a2 * (x2 - x) + y2 = c2 - a2 * x := by
    have hxle : x ≤ x2 := by
      have hxhi := (Finset.mem_Icc.mp hx).2
      exact le_trans hxhi hx4x2
    have hmul : a2 * x2 = a2 * x + a2 * (x2 - x) := by
      calc
        a2 * x2 = a2 * (x + (x2 - x)) := by
          rw [Nat.add_sub_of_le hxle]
        _ = a2 * x + a2 * (x2 - x) := Nat.mul_add _ _ _
    rw [hC2form, hmul]
    omega

  have hNewForm (x : ℕ) (hx : x ∈ Finset.Icc xMin x4) :
      c4 - (a2 + 1) * x = (a2 + 1) * (x4 - x) + y4 := by
    have hxle : x ≤ x4 := (Finset.mem_Icc.mp hx).2
    have hmul : (a2 + 1) * x4 =
        (a2 + 1) * x + (a2 + 1) * (x4 - x) := by
      calc
        (a2 + 1) * x4 = (a2 + 1) * (x + (x4 - x)) := by
          rw [Nat.add_sub_of_le hxle]
        _ = (a2 + 1) * x + (a2 + 1) * (x4 - x) :=
          Nat.mul_add _ _ _
    rw [hC4form, hmul]
    omega

  have hOldBound (x : ℕ) (hx : x ∈ Finset.Icc xMin x4) :
      a2 * x ≤ c2 := by
    have hxle : x ≤ x2 := by
      have hxhi := (Finset.mem_Icc.mp hx).2
      exact le_trans hxhi hx4x2
    calc
      a2 * x ≤ a2 * x2 := Nat.mul_le_mul_left a2 hxle
      _ ≤ c2 := by rw [hC2form]; omega

  have hMUpper (x : ℕ) (hx : x ∈ Finset.Icc xMin x4) :
      c2 - a2 * x + (c4 - c2 - x) =
        c4 - (a2 + 1) * x := by
    have hxhi : x ≤ x4 := (Finset.mem_Icc.mp hx).2
    have hax : a2 * x ≤ c2 := hOldBound x hx
    have hxGap : c2 + x ≤ c4 := by omega
    have hmul : (a2 + 1) * x = a2 * x + x := by first | abel | ring
    rw [hmul]
    omega

  have hColumns :
      ∀ x ∈ Finset.Icc xMin x4,
        stripCol x + newCol x = oldCol x := by
    intro x hx
    by_cases hGap : 1 ≤ c4 - c2 - x
    · have hOld := hOldForm x hx
      have hNew := hNewForm x hx
      have hOldBound' := hOldBound x hx
      have hMUpper' := hMUpper x hx
      have hxhi : x ≤ x4 := (Finset.mem_Icc.mp hx).2
      have hLowerUpper :
          c2 - a2 * x + 1 ≤ c4 - (a2 + 1) * x := by
        rw [← hMUpper']
        exact Nat.add_le_add_left hGap _
      have hTop :
          c2 - a2 * x + (c4 - c2 - x) =
            (a2 + 1) * (x4 - x) + y4 := by
        calc
          c2 - a2 * x + (c4 - c2 - x) = c4 - (a2 + 1) * x := hMUpper'
          _ = (a2 + 1) * (x4 - x) + y4 := hNew
      have hTopLength :
          ((a2 + 1) * (x4 - x) + y4) - (c2 - a2 * x) =
            c4 - c2 - x := by
        have h := hTop
        omega
      have hUpper : c4 - (a2 + 1) * x ≤ n / x := hline x hx
      have hConcat :=
        weightedTop_sum_Icc_concatG
          (c2 - a2 * x + 1)
          (c4 - (a2 + 1) * x)
          (n / x - (c4 - (a2 + 1) * x))
          hLowerUpper
          (wt x)
      have hEnd :
          c4 - (a2 + 1) * x +
            (n / x - (c4 - (a2 + 1) * x)) = n / x :=
        Nat.add_sub_of_le hUpper
      rw [hEnd] at hConcat
      simpa [stripCol, newCol, oldCol, wt, hOld, hNew,
        hMUpper x hx, hTopLength] using hConcat
    · have hGapZero : c4 - c2 - x = 0 := by omega
      have hdx : c4 - c2 ≤ x :=
        (Nat.sub_eq_zero_iff_le.mp hGapZero)
      have hxEq : x = x4 := by
        apply le_antisymm (Finset.mem_Icc.mp hx).2
        exact le_trans hx4c4 hdx
      have hdEq : c4 - c2 = x4 := by omega
      have hc2add : c2 + x4 = c4 := by omega
      have hc2add' : c2 + x4 = (a2 + 1) * x4 + y4 := by
        rw [hC4form] at hc2add
        exact hc2add
      have hmul : (a2 + 1) * x4 = a2 * x4 + x4 := by first | abel | ring
      rw [hmul] at hc2add'
      have hc2 : c2 - a2 * x4 = y4 := by omega
      have hstrip : stripCol x = 0 := by
        simp [stripCol, wt, hxEq, hdEq, hc2]
      have hnew : newCol x = 0 := by
        simp [newCol, wt, hxEq, hy4]
      have hold : oldCol x = 0 := by
        simp [oldCol, wt, hxEq, hc2, hy4]
      rw [hstrip, hnew, hold, add_zero]

  have hS3 :
      S3G F n xMin x4 (a2 + 1) y4 =
        ∑ x ∈ Finset.Icc xMin (x4 - 1), newCol x := by
    rfl

  have hNewEnd : newCol x4 = 0 := by
    simp [newCol, wt, hy4]

  have hS3full :
      S3G F n xMin x4 (a2 + 1) y4 =
        ∑ x ∈ Finset.Icc xMin x4, newCol x := by
    calc
      S3G F n xMin x4 (a2 + 1) y4 =
          ∑ x ∈ Finset.Icc xMin (x4 - 1), newCol x := hS3
      _ = ∑ x ∈ Finset.Icc xMin x4, newCol x :=
        weightedTop_sum_Icc_add_lastG xMin x4 hxMin4
          (by omega) newCol hNewEnd

  change
    (∑ x ∈ Finset.Icc xMin x4, stripCol x) +
      S3G F n xMin x4 (a2 + 1) y4 =
    ∑ x ∈ Finset.Icc xMin x4, oldCol x
  rw [hS3full, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro x hx
  exact hColumns x hx

theorem weightedTopLocalS3TelescopeG
    (n xMin x2 x4 x5 a2 y2 y4 y5 c2 c4 c5 : ℕ)
    (hxMin : 0 < xMin)
    (hxMin4 : xMin ≤ x4)
    (hx4x2 : x4 ≤ x2)
    (hx5eq : x5 = x4 + 1)
    (hx4c4 : x4 + 1 ≤ c4 - c2)
    (hx5pos : 0 < x5)
    (hx5cross : x5 < c5 - c2)
    (hcrossx2 : c5 - c2 ≤ x2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hy4 : y4 = n / x4)
    (hy5 : y5 = n / x5)
    (hline4 : ∀ x ∈ Finset.Icc xMin x4,
      c4 - (a2 + 1) * x ≤ n / x)
    (hline5 : ∀ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1),
      c5 - (a2 + 1) * x ≤ n / x) :
    ((∑ x ∈ Finset.Icc xMin x4,
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)),
          (F ((x : ℤ) * (y : ℤ)))) +
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)),
          (F ((x : ℤ) * (y : ℤ))))) +
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => F ((p.1 : ℤ) * (p.2 : ℤ))) +
      S3G F n xMin x4 (a2 + 1) y4 =
    ∑ x ∈ Finset.Icc xMin (x2 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
        (F ((x : ℤ) * (y : ℤ))) := by
  classical
  let wt : ℕ → ℕ → ℤ := fun x y =>
    F ((x : ℤ) * (y : ℤ))
  let oldCol : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x), wt x y
  have hFirst := weightedTopFirstStrip_add_newS3_eq_oldS3PrefixG F
    n xMin x2 x4 a2 y2 y4 c2 c4
    hxMin hxMin4 hx4x2 (by omega) hC2form hC4form hy4 hline4
  have hSuffix := weightedTopSecondStrip_add_nodeBand_eq_oldS3SuffixG F
    n a2 x2 y2 x5 y5 c2 c5
    hx5pos hx5cross hcrossx2 hC2form hC5form hy5 hline5
  have hConcat :=
    weightedTop_sum_Icc_concatG xMin x4 (x2 - x5)
      hxMin4 oldCol
  have hEnd : x4 + (x2 - x5) = x2 - 1 := by omega
  rw [hEnd] at hConcat
  change
    ((∑ x ∈ Finset.Icc xMin x4,
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)), wt x y) +
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)), wt x y)) +
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => wt p.1 p.2) +
      S3G F n xMin x4 (a2 + 1) y4 =
    ∑ x ∈ Finset.Icc xMin (x2 - 1), oldCol x
  have hFirst' :
      (∑ x ∈ Finset.Icc xMin x4,
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)), wt x y) +
        S3G F n xMin x4 (a2 + 1) y4 =
      ∑ x ∈ Finset.Icc xMin x4, oldCol x := by
    simpa [oldCol, wt] using hFirst
  have hSuffix' :
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)), wt x y) +
        Finset.sum
          (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
          (fun p : ℕ × ℕ => wt p.1 p.2) =
      ∑ x ∈ Finset.Icc x5 (x2 - 1), oldCol x := by
    simpa [oldCol, wt] using hSuffix
  calc
    ((∑ x ∈ Finset.Icc xMin x4,
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)), wt x y) +
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)), wt x y)) +
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => wt p.1 p.2) +
      S3G F n xMin x4 (a2 + 1) y4 =
      ((∑ x ∈ Finset.Icc xMin x4,
          ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
              (c2 - a2 * x + (c4 - c2 - x)), wt x y) +
        S3G F n xMin x4 (a2 + 1) y4) +
      ((∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
          ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
              (c2 - a2 * x + (c5 - c2 - x)), wt x y) +
        Finset.sum
          (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
          (fun p : ℕ × ℕ => wt p.1 p.2)) := by first | abel | ring
    _ = (∑ x ∈ Finset.Icc xMin x4, oldCol x) +
        (∑ x ∈ Finset.Icc x5 (x2 - 1), oldCol x) := by
          rw [hFirst', hSuffix']
    _ = ∑ x ∈ Finset.Icc xMin (x2 - 1), oldCol x := by
          simpa [hx5eq] using hConcat



/-
The local S3 telescope with its two tangent-vs-hyperbola inequalities
discharged from the square-root endpoints.  The only remaining geometric
inputs are the strip/crossing interval conditions and the top-node ordering.
-/
/--
The complete S3 telescope when the top-loop SR node has zero height.
The second polygon strip and Farey band vanish, while the first strip
telescopes with the new S3 tail.  This includes the d₄=x₄ boundary column.
-/

theorem weightedTopLocalS3Telescope_of_sqrtG
    (n xMin x2 x4 x5 a2 y2 y4 y5 c2 c4 c5 : ℕ)
    (hxMin : 0 < xMin)
    (hxMin4 : xMin ≤ x4)
    (hx4x2 : x4 ≤ x2)
    (hx5eq : x5 = x4 + 1)
    (hx4root : x4 = Nat.sqrt (n / (a2 + 1)))
    (hx4c4 : x4 + 1 ≤ c4 - c2)
    (hx5cross : x5 < c5 - c2)
    (hcrossx2 : c5 - c2 ≤ x2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hy4 : y4 = n / x4)
    (hy5 : y5 = n / x5) :
    ((∑ x ∈ Finset.Icc xMin x4,
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)),
          (F ((x : ℤ) * (y : ℤ)))) +
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)),
          (F ((x : ℤ) * (y : ℤ))))) +
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => F ((p.1 : ℤ) * (p.2 : ℤ))) +
      S3G F n xMin x4 (a2 + 1) y4 =
    ∑ x ∈ Finset.Icc xMin (x2 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
        (F ((x : ℤ) * (y : ℤ))) := by
  have hx4pos : 0 < x4 := lt_of_lt_of_le hxMin hxMin4
  have hx5pos : 0 < x5 := by rw [hx5eq]; omega
  have ha1 : 0 < a2 + 1 := by omega
  have hx5root : x5 = Nat.sqrt (n / (a2 + 1)) + 1 := by
    rw [hx5eq, hx4root]
  have hEndpoint4 :=
    weightedTop_left_sqrt_endpoint_bound n (a2 + 1) x4 y4
      hx4pos hx4root hy4
  have hEndpoint5 :=
    weightedTop_right_sqrt_endpoint_bound n (a2 + 1) x5 y5
      ha1 hx5pos hx5root hy5
  have hline4 :
      ∀ x ∈ Finset.Icc xMin x4,
        c4 - (a2 + 1) * x ≤ n / x := by
    intro x hx
    have hxpos : 0 < x :=
      lt_of_lt_of_le hxMin (Finset.mem_Icc.mp hx).1
    exact weightedTop_c4_line_le_quotient n (a2 + 1) x4 y4 c4 x
      hx4pos hxpos (Finset.mem_Icc.mp hx).2 hy4 hC4form hEndpoint4
  have hline5 :
      ∀ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1),
        c5 - (a2 + 1) * x ≤ n / x := by
    intro x hx
    have hx5le : x5 ≤ x := by
      have hxlo := (Finset.mem_Icc.mp hx).1
      omega
    have hxpos : 0 < x := lt_of_lt_of_le hx5pos hx5le
    exact weightedTop_c5_line_le_quotient n (a2 + 1) x5 y5 c5 x
      hx5pos hxpos hx5le hy5 hC5form hEndpoint5
  exact weightedTopLocalS3TelescopeG F
    n xMin x2 x4 x5 a2 y2 y4 y5 c2 c4 c5
    hxMin hxMin4 hx4x2 hx5eq hx4c4 hx5pos hx5cross hcrossx2
    hC2form hC4form hC5form hy4 hy5 hline4 hline5

theorem weightedTopNodeHyperbolaBand_sum_eq_natG
    (n a2 x2 x5 c2 c5 y2 : ℕ)
    (hC2form : c2 = a2 * x2 + y2) :
    Finset.sum
        (weightedTopNodeHyperbolaBand n a2 x2 x5 c2 c5)
        (fun p : ℤ × ℤ => F (p.1 * p.2)) =
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => F ((p.1 : ℤ) * (p.2 : ℤ))) := by
  classical
  have hmap :
      ∀ p : ℤ × ℤ, p ∈ weightedTopNodeHyperbolaBand n a2 x2 x5 c2 c5 →
        (p.1.toNat, p.2.toNat) ∈
          weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5 := by
    intro p hp
    rcases Finset.mem_filter.mp hp with ⟨hbox, hcond⟩
    rcases Finset.mem_product.mp hbox with ⟨hxbox, hybox⟩
    rcases hcond with ⟨hOldLo, hNewLo, hxy⟩
    have hx0 : 0 ≤ p.1 := by
      have hxlo : (x5 : ℤ) + 1 ≤ p.1 :=
        (Finset.mem_Icc.mp hxbox).1
      omega
    have hy0 : 0 ≤ p.2 := by
      have hylo : (1 : ℤ) ≤ p.2 := (Finset.mem_Icc.mp hybox).1
      omega
    let x : ℕ := p.1.toNat
    let y : ℕ := p.2.toNat
    have hxCast : (x : ℤ) = p.1 := Int.toNat_of_nonneg hx0
    have hyCast : (y : ℤ) = p.2 := Int.toNat_of_nonneg hy0
    have hxloZ : (x5 : ℤ) < (x : ℤ) := by
      simpa [hxCast] using (Finset.mem_Icc.mp hxbox).1
    have hxlo : x5 + 1 ≤ x := by
      exact_mod_cast (show (x5 : ℤ) + 1 ≤ (x : ℤ) by omega)
    have hx2pos : 1 ≤ x2 := by
      have hxloZ := (Finset.mem_Icc.mp hxbox).1
      have hxhiZ := (Finset.mem_Icc.mp hxbox).2
      omega
    have hx2cast : ((x2 - 1 : ℕ) : ℤ) = (x2 : ℤ) - 1 := by
      rw [Nat.cast_sub (by omega)]
      norm_num
    have hxhiZ : (x : ℤ) ≤ (x2 : ℤ) - 1 := by
      simpa [hxCast] using (Finset.mem_Icc.mp hxbox).2
    have hxhiNatZ : (x : ℤ) ≤ ((x2 - 1 : ℕ) : ℤ) := by
      simpa [hx2cast] using hxhiZ
    have hxhi : x ≤ x2 - 1 := by exact_mod_cast hxhiNatZ
    have hxle : x ≤ x2 := by omega
    have hOldBound : a2 * x ≤ c2 := by
      have hmul : a2 * x ≤ a2 * x2 :=
        Nat.mul_le_mul_left a2 hxle
      rw [hC2form]
      omega
    have hOldCast :
        ((c2 - a2 * x + 1 : ℕ) : ℤ) =
          (c2 : ℤ) - (a2 : ℤ) * (x : ℤ) + 1 := by
      rw [Nat.cast_add, Nat.cast_sub hOldBound]
      push_cast
      first | abel | ring
    have hOldNat : c2 - a2 * x + 1 ≤ y := by
      have h : ((c2 - a2 * x + 1 : ℕ) : ℤ) ≤ (y : ℤ) := by
        simpa [hxCast, hyCast, hOldCast] using hOldLo
      exact_mod_cast h
    have hNewNat :
        (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) + 1 ≤ (y : ℤ) := by
      simpa [hxCast, hyCast] using hNewLo
    have hxyNat : x * y ≤ n := by
      have h : (x : ℤ) * (y : ℤ) ≤ (n : ℤ) := by
        simpa [hxCast, hyCast] using hxy
      exact_mod_cast h
    have hyloZ : (1 : ℤ) ≤ (y : ℤ) := by
      simpa [hyCast] using (Finset.mem_Icc.mp hybox).1
    have hyhiZ : (y : ℤ) ≤ (n : ℤ) := by
      simpa [hyCast] using (Finset.mem_Icc.mp hybox).2
    have hylo : 1 ≤ y := by exact_mod_cast hyloZ
    have hyhi : y ≤ n := by exact_mod_cast hyhiZ
    exact Finset.mem_filter.mpr
      ⟨Finset.mem_product.mpr
        ⟨Finset.mem_Icc.mpr ⟨hxlo, hxhi⟩,
          Finset.mem_Icc.mpr ⟨hylo, hyhi⟩⟩,
        ⟨hOldNat, hNewNat, hxyNat⟩⟩
  have hinj :
      ∀ (p₁ : ℤ × ℤ) (_hp₁ : p₁ ∈
          weightedTopNodeHyperbolaBand n a2 x2 x5 c2 c5)
        (p₂ : ℤ × ℤ) (_hp₂ : p₂ ∈
          weightedTopNodeHyperbolaBand n a2 x2 x5 c2 c5),
        (p₁.1.toNat, p₁.2.toNat) = (p₂.1.toNat, p₂.2.toNat) →
          p₁ = p₂ := by
    intro p₁ hp₁ p₂ hp₂ h
    have hp₁box := (Finset.mem_filter.mp hp₁).1
    have hp₂box := (Finset.mem_filter.mp hp₂).1
    rcases Finset.mem_product.mp hp₁box with ⟨hx₁, hy₁⟩
    rcases Finset.mem_product.mp hp₂box with ⟨hx₂, hy₂⟩
    have hx₁nonneg : 0 ≤ p₁.1 := by
      have := (Finset.mem_Icc.mp hx₁).1
      omega
    have hy₁nonneg : 0 ≤ p₁.2 := by
      have := (Finset.mem_Icc.mp hy₁).1
      omega
    have hx₂nonneg : 0 ≤ p₂.1 := by
      have := (Finset.mem_Icc.mp hx₂).1
      omega
    have hy₂nonneg : 0 ≤ p₂.2 := by
      have := (Finset.mem_Icc.mp hy₂).1
      omega
    apply Prod.ext
    · calc
        p₁.1 = (p₁.1.toNat : ℤ) :=
          (Int.toNat_of_nonneg hx₁nonneg).symm
        _ = (p₂.1.toNat : ℤ) := by
          exact_mod_cast (congrArg Prod.fst h)
        _ = p₂.1 := Int.toNat_of_nonneg hx₂nonneg
    · calc
        p₁.2 = (p₁.2.toNat : ℤ) :=
          (Int.toNat_of_nonneg hy₁nonneg).symm
        _ = (p₂.2.toNat : ℤ) := by
          exact_mod_cast (congrArg Prod.snd h)
        _ = p₂.2 := Int.toNat_of_nonneg hy₂nonneg
  have hsurj :
      ∀ q : ℕ × ℕ,
        q ∈ weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5 →
        ∃ p : ℤ × ℤ,
          ∃ (_hp : p ∈ weightedTopNodeHyperbolaBand n a2 x2 x5 c2 c5),
            (p.1.toNat, p.2.toNat) = q := by
    intro q hq
    rcases Finset.mem_filter.mp hq with ⟨hbox, hcond⟩
    rcases Finset.mem_product.mp hbox with ⟨hxbox, hybox⟩
    rcases hcond with ⟨hOldLo, hNewLo, hxy⟩
    let p : ℤ × ℤ := ((q.1 : ℤ), (q.2 : ℤ))
    refine ⟨p, ?_⟩
    refine ⟨?_, ?_⟩
    · apply Finset.mem_filter.mpr
      refine ⟨Finset.mem_product.mpr ?_, ?_⟩
      · have hxloZ : (x5 : ℤ) + 1 ≤ (q.1 : ℤ) := by
          exact_mod_cast (Finset.mem_Icc.mp hxbox).1
        have hxhiNat : q.1 ≤ x2 - 1 := (Finset.mem_Icc.mp hxbox).2
        have hx2pos : 1 ≤ x2 := by omega
        have hx2cast : ((x2 - 1 : ℕ) : ℤ) = (x2 : ℤ) - 1 := by
          rw [Nat.cast_sub (by omega)]
          norm_num
        have hxhiZ : (q.1 : ℤ) ≤ (x2 : ℤ) - 1 := by
          have hcast : (q.1 : ℤ) ≤ ((x2 - 1 : ℕ) : ℤ) := by
            exact_mod_cast hxhiNat
          simpa [hx2cast] using hcast
        have hyloZ : (1 : ℤ) ≤ (q.2 : ℤ) := by
          exact_mod_cast (Finset.mem_Icc.mp hybox).1
        have hyhiZ : (q.2 : ℤ) ≤ (n : ℤ) := by
          exact_mod_cast (Finset.mem_Icc.mp hybox).2
        exact ⟨Finset.mem_Icc.mpr ⟨hxloZ, hxhiZ⟩,
          Finset.mem_Icc.mpr ⟨hyloZ, hyhiZ⟩⟩
      · refine ⟨?_, ?_, ?_⟩
        · have hxle : q.1 ≤ x2 := by
            have hxhi := (Finset.mem_Icc.mp hxbox).2
            omega
          have hOldBound : a2 * q.1 ≤ c2 := by
            have hmul : a2 * q.1 ≤ a2 * x2 :=
              Nat.mul_le_mul_left a2 hxle
            rw [hC2form]
            omega
          have hOldCast :
              ((c2 - a2 * q.1 + 1 : ℕ) : ℤ) =
                (c2 : ℤ) - (a2 : ℤ) * (q.1 : ℤ) + 1 := by
            rw [Nat.cast_add, Nat.cast_sub hOldBound]
            push_cast
            first | abel | ring
          have hz : ((c2 - a2 * q.1 + 1 : ℕ) : ℤ) ≤
              (q.2 : ℤ) := by
            exact_mod_cast hOldLo
          rw [hOldCast] at hz
          exact hz
        · exact hNewLo
        · have hxyZ : (q.1 : ℤ) * (q.2 : ℤ) ≤ (n : ℤ) := by
            exact_mod_cast hxy
          simpa [p] using hxyZ
    · simp [p]
  refine Finset.sum_bij
    (fun p (_hp : p ∈ weightedTopNodeHyperbolaBand n a2 x2 x5 c2 c5) =>
      (p.1.toNat, p.2.toNat))
    hmap hinj hsurj ?_
  intro p hp
  rcases Finset.mem_filter.mp hp with ⟨hbox, _⟩
  rcases Finset.mem_product.mp hbox with ⟨hxbox, hybox⟩
  have hx0 : 0 ≤ p.1 := by
    have := (Finset.mem_Icc.mp hxbox).1
    omega
  have hy0 : 0 ≤ p.2 := by
    have := (Finset.mem_Icc.mp hybox).1
    omega
  simp [Int.toNat_of_nonneg hx0, Int.toNat_of_nonneg hy0]

end Paired
end DirichletDivisor
