import DirichletDivisor.Sladkey.WeightedTop
import DirichletDivisor.Paired.GenericTopLoop
import DirichletDivisor.HigherSpline
import DirichletDivisor.HigherSplineAux

set_option linter.style.whitespace false

namespace DirichletDivisor

/-! ## Part V. Partial first-Riesz primitive and its link to `weightedS1` -/

/-- `𝓡_A(T-1) = ∑_{x=1}^A ∑_{1≤y≤T/x} (T - x y)`, in `ℤ` (boundary `xy = T` included). -/
def partialRiesz (T A : ℕ) : ℤ :=
  ∑ x ∈ Finset.Icc 1 A, ∑ y ∈ Finset.Icc 1 (T / x), ((T : ℤ) - (x : ℤ) * (y : ℤ))

theorem partialRiesz_eq_weightedS1 (T A : ℕ) (hT : 1 ≤ T) :
    partialRiesz T A = Sladkey.weightedS1 (T - 1) (A + 1) := by
  rw [Sladkey.weightedS1_eq_nestedSum, Nat.add_sub_cancel]
  unfold partialRiesz
  refine Finset.sum_congr rfl (fun x hx => ?_)
  have hx0 : 0 < x := by
    have := (Finset.mem_Icc.mp hx).1
    omega
  have hT1 : ((T - 1 : ℕ) : ℤ) + 1 = (T : ℤ) := by omega
  simp_rw [hT1]
  symm
  apply Finset.sum_subset
  · intro y hy
    simp only [Finset.mem_Icc] at hy ⊢
    exact ⟨hy.1, le_trans hy.2 (Nat.div_le_div_right (by omega))⟩
  · intro y hy hn
    simp only [Finset.mem_Icc, not_and, not_le] at hy hn
    have hlt : (T - 1) / x < y := hn hy.1
    have h1 : T - 1 < y * x := (Nat.div_lt_iff_lt_mul hx0).mp hlt
    have h2 : y * x ≤ T := (Nat.le_div_iff_mul_le hx0).mp hy.2
    have h3 : x * y = T := by
      rw [Nat.mul_comm]
      omega
    have h4 : (x : ℤ) * (y : ℤ) = (T : ℤ) := by exact_mod_cast h3
    show (T : ℤ) - (x : ℤ) * (y : ℤ) = 0
    rw [h4, sub_self]

theorem column_sum_two (T x q : ℕ) :
    2 * ∑ y ∈ Finset.Icc 1 q, ((T : ℤ) - (x : ℤ) * (y : ℤ))
      = 2 * (q : ℤ) * (T : ℤ) - (x : ℤ) * (q : ℤ) * ((q : ℤ) + 1) := by
  induction q with
  | zero => simp
  | succ q ih =>
    rw [Finset.sum_Icc_succ_top (by omega), mul_add, ih]
    push_cast
    ring

theorem partialRiesz_succ_two (T A : ℕ) :
    2 * partialRiesz T (A + 1)
      = 2 * partialRiesz T A
        + (2 * ((T / (A + 1) : ℕ) : ℤ) * (T : ℤ)
          - ((A + 1 : ℕ) : ℤ) * ((T / (A + 1) : ℕ) : ℤ) * (((T / (A + 1) : ℕ) : ℤ) + 1)) := by
  unfold partialRiesz
  rw [Finset.sum_Icc_succ_top (by omega), mul_add, column_sum_two]

/-- Exact finite formula: `∑ x B₂({T/x}) = T² H_A - T A + A(A+1)/12 - 2 𝓡_A(T-1)`. -/
theorem sum_x_bernoulli2_frac (T A : ℕ) :
    ∑ x ∈ Finset.Icc 1 A, (x : ℚ) * bernoulli2 (((T % x : ℕ) : ℚ) / (x : ℚ))
      = (T : ℚ) ^ 2 * (∑ x ∈ Finset.Icc 1 A, 1 / (x : ℚ)) - (T : ℚ) * (A : ℚ)
        + (A : ℚ) * ((A : ℚ) + 1) / 12 - 2 * (partialRiesz T A : ℚ) := by
  induction A with
  | zero => simp [partialRiesz]
  | succ A ih =>
    have hr : 2 * (partialRiesz T (A + 1) : ℚ)
        = 2 * (partialRiesz T A : ℚ)
          + (2 * ((T / (A + 1) : ℕ) : ℚ) * (T : ℚ)
            - ((A : ℚ) + 1) * ((T / (A + 1) : ℕ) : ℚ) * (((T / (A + 1) : ℕ) : ℚ) + 1)) := by
      have := partialRiesz_succ_two T A
      have h2 := congrArg (Int.cast : ℤ → ℚ) this
      push_cast at h2
      first | exact h2 | linarith [h2]
    rw [Finset.sum_Icc_succ_top (by omega), ih, Finset.sum_Icc_succ_top (by omega),
      x_mul_bernoulli2_frac T (A + 1) (by omega)]
    push_cast
    linear_combination hr

/-! ## Part IV. The generic paired top loop applied to the spline weight -/

/-- Spline weight `F_{s,h,T}(z) = Φ_{s,h}(T - z)`, as a map `ℤ → ℚ`. -/
def splineWeight (s h T : ℕ) : ℤ → ℚ := fun z => higherSpline s h ((T : ℚ) - (z : ℚ))

theorem splineWeight_apply (s h T : ℕ) (z : ℤ) :
    splineWeight s h T z = higherSpline s h ((T : ℚ) - (z : ℚ)) := rfl

open Sladkey in
theorem splineWeight_nestedIntervals (s h T : ℕ)
    (n a2 x2 x5 c2 c5 y2 : ℕ) (hC2form : c2 = a2 * x2 + y2) :
    Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => splineWeight s h T ((p.1 : ℤ) * (p.2 : ℤ))) =
      Finset.sum (Finset.Icc (x5 + 1) (x2 - 1) : Finset ℕ)
        (fun x : ℕ =>
          Finset.sum
            (Finset.Icc
              (weightedTopNodeHyperbolaLower a2 c2 c5 x + 1) (n / x) : Finset ℕ)
            (fun y : ℕ => splineWeight s h T ((x : ℤ) * (y : ℤ)))) :=
  Paired.weightedTopNodeHyperbolaBandNat_sum_eq_nestedIntervalsG
    (splineWeight s h T) n a2 x2 x5 c2 c5 y2 hC2form

open Sladkey in
theorem splineWeight_piecewiseLower (s h T : ℕ)
    (n a2 x2 x5 c2 c5 y2 : ℕ) (hC2form : c2 = a2 * x2 + y2) :
    Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => splineWeight s h T ((p.1 : ℤ) * (p.2 : ℤ))) =
      Finset.sum (Finset.Icc (x5 + 1) (x2 - 1) : Finset ℕ)
        (fun x : ℕ =>
          Finset.sum
            (Finset.Icc
              ((if x < c5 - c2 then c5 - (a2 + 1) * x
                else c2 - a2 * x) + 1) (n / x) : Finset ℕ)
            (fun y : ℕ => splineWeight s h T ((x : ℤ) * (y : ℤ)))) :=
  Paired.weightedTopNodeHyperbolaBandNat_sum_eq_piecewiseLowerG
    (splineWeight s h T) n a2 x2 x5 c2 c5 y2 hC2form

open Sladkey in
theorem splineWeight_localS3Telescope (s h T : ℕ)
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
          (splineWeight s h T ((x : ℤ) * (y : ℤ)))) +
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)),
          (splineWeight s h T ((x : ℤ) * (y : ℤ))))) +
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => splineWeight s h T ((p.1 : ℤ) * (p.2 : ℤ))) +
      Paired.S3G (splineWeight s h T) n xMin x4 (a2 + 1) y4 =
    ∑ x ∈ Finset.Icc xMin (x2 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
        (splineWeight s h T ((x : ℤ) * (y : ℤ))) :=
  Paired.weightedTopLocalS3TelescopeG (splineWeight s h T)
    n xMin x2 x4 x5 a2 y2 y4 y5 c2 c4 c5
    hxMin hxMin4 hx4x2 hx5eq hx4c4 hx5pos hx5cross hcrossx2
    hC2form hC4form hC5form hy4 hy5 hline4 hline5

/-! ### Column specialization: on the quotient interval the weight is the band polynomial -/

theorem splineWeight_eq_band_of_mem (s h T x y j : ℕ) (hs : 1 ≤ s) (hx : 0 < x)
    (hy1 : (T + j * h) / x + 1 ≤ y) (hy2 : y ≤ (T + (j + 1) * h) / x) :
    splineWeight s h T ((x : ℤ) * (y : ℤ))
      = higherSplineBand s h j (((x : ℚ) * (y : ℚ)) - (T : ℚ)) := by
  have h1 : T + j * h < y * x := (Nat.div_lt_iff_lt_mul hx).mp (Nat.lt_of_succ_le hy1)
  have h2 : y * x ≤ T + (j + 1) * h := (Nat.le_div_iff_mul_le hx).mp hy2
  have c1 : ((T + j * h : ℕ) : ℚ) < ((y * x : ℕ) : ℚ) := by exact_mod_cast h1
  have c2 : ((y * x : ℕ) : ℚ) ≤ ((T + (j + 1) * h : ℕ) : ℚ) := by exact_mod_cast h2
  push_cast at c1 c2
  have hv1 : (j : ℚ) * (h : ℚ) < (x : ℚ) * (y : ℚ) - (T : ℚ) := by nlinarith
  have hv2 : (x : ℚ) * (y : ℚ) - (T : ℚ) ≤ ((j : ℚ) + 1) * (h : ℚ) := by nlinarith
  rw [splineWeight_apply]
  have e : (T : ℚ) - (((x : ℤ) * (y : ℤ) : ℤ) : ℚ) = -((x : ℚ) * (y : ℚ) - (T : ℚ)) := by
    push_cast
    ring
  rw [e]
  exact higherSpline_neg_eq_band s h j hs _ hv1 hv2

/-- Column sum over the exact quotient interval reduces to pure power sums
`∑_y (ℓh + T - x y)^s` (to be summed by Faulhaber moments). -/
theorem splineWeight_column_band_sum (s h T x j : ℕ) (hs : 1 ≤ s) (hx : 0 < x) :
    ∑ y ∈ Finset.Icc ((T + j * h) / x + 1) ((T + (j + 1) * h) / x),
        splineWeight s h T ((x : ℤ) * (y : ℤ))
      = (∑ l ∈ Finset.Ico (j + 1) (s + 1), higherSplineCoeff s l *
          ∑ y ∈ Finset.Icc ((T + j * h) / x + 1) ((T + (j + 1) * h) / x),
            (((l : ℚ) * (h : ℚ) + (T : ℚ)) - (x : ℚ) * (y : ℚ)) ^ s)
        / higherSplineNorm s h := by
  have hcong : ∑ y ∈ Finset.Icc ((T + j * h) / x + 1) ((T + (j + 1) * h) / x),
        splineWeight s h T ((x : ℤ) * (y : ℤ))
      = ∑ y ∈ Finset.Icc ((T + j * h) / x + 1) ((T + (j + 1) * h) / x),
          higherSplineBand s h j (((x : ℚ) * (y : ℚ)) - (T : ℚ)) := by
    refine Finset.sum_congr rfl (fun y hy => ?_)
    have hy' := Finset.mem_Icc.mp hy
    exact splineWeight_eq_band_of_mem s h T x y j hs hx hy'.1 hy'.2
  rw [hcong]
  unfold higherSplineBand
  rw [← Finset.sum_div, Finset.sum_comm]
  congr 1
  refine Finset.sum_congr rfl (fun l _ => ?_)
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun y _ => ?_)
  have e : (l : ℚ) * (h : ℚ) - ((x : ℚ) * (y : ℚ) - (T : ℚ))
      = ((l : ℚ) * (h : ℚ) + (T : ℚ)) - (x : ℚ) * (y : ℚ) := by ring
  rw [e]

end DirichletDivisor
