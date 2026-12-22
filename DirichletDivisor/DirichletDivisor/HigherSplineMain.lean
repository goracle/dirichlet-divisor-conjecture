module

public import DirichletDivisor.HigherSplineBernoulli

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor

/-! ## Part VI (stage 2): column totals, `R_A + Q_A = ∑ Φ`, and the exact partial matching -/

/-- Positive-part power sum over a long range equals the plain power sum up to `⌊a/x⌋`. -/
theorem pospart_sum (s a x M : ℕ) (hs : 1 ≤ s) (hx : 0 < x) (hM : a / x ≤ M) :
    ∑ y ∈ Finset.Icc 1 M, (max ((a : ℚ) - (x : ℚ) * (y : ℚ)) 0) ^ s
      = ∑ y ∈ Finset.Icc 1 (a / x), ((a : ℚ) - (x : ℚ) * (y : ℚ)) ^ s := by
  have hsub : Finset.Icc 1 (a / x) ⊆ Finset.Icc 1 M := Finset.Icc_subset_Icc le_rfl hM
  have hzero : ∀ y ∈ Finset.Icc 1 M, y ∉ Finset.Icc 1 (a / x) →
      (max ((a : ℚ) - (x : ℚ) * (y : ℚ)) 0) ^ s = 0 := by
    intro y hy hny
    have hy1 := (Finset.mem_Icc.mp hy).1
    have hlt : a / x < y := by
      by_contra hc
      exact hny (Finset.mem_Icc.mpr ⟨hy1, not_lt.mp hc⟩)
    have h2 : a < y * x := (Nat.div_lt_iff_lt_mul hx).mp hlt
    have h3 : (a : ℚ) < (y : ℚ) * (x : ℚ) := by exact_mod_cast h2
    have h4 : (a : ℚ) - (x : ℚ) * (y : ℚ) < 0 := by nlinarith
    rw [max_eq_right h4.le]
    exact zero_pow (by omega)
  rw [← Finset.sum_subset hsub hzero]
  refine Finset.sum_congr rfl (fun y hy => ?_)
  have hy2 := (Finset.mem_Icc.mp hy).2
  have h2 : y * x ≤ a := (Nat.le_div_iff_mul_le hx).mp hy2
  have h3 : (y : ℚ) * (x : ℚ) ≤ (a : ℚ) := by exact_mod_cast h2
  rw [max_eq_left (by nlinarith)]

theorem nat_div_sub_floor (a x : ℕ) (hx : 0 < x) :
    (a : ℚ) / (x : ℚ) - ((a / x : ℕ) : ℚ) = ((a % x : ℕ) : ℚ) / (x : ℚ) := by
  have hxq : (x : ℚ) ≠ 0 := by exact_mod_cast hx.ne'
  have hd : (a : ℚ) = (x : ℚ) * ((a / x : ℕ) : ℚ) + ((a % x : ℕ) : ℚ) := by
    exact_mod_cast (Nat.div_add_mod a x).symm
  rw [hd]
  first
    | (field_simp; done)
    | (field_simp; ring)

/-- The exact column total of the spline weight over `1 ≤ y ≤ ⌊(T+sh)/x⌋`, in Bernoulli form. -/
theorem spline_column_total (s h T x : ℕ) (hs : 1 ≤ s) (hh : 0 < h) (hx : 0 < x) :
    ∑ y ∈ Finset.Icc 1 ((T + s * h) / x), higherSpline s h ((T : ℚ) - (x : ℚ) * (y : ℚ))
      = (x : ℚ) ^ s / (((s : ℚ) + 1) * higherSplineNorm s h) *
        ∑ j ∈ Finset.range (s + 1), higherSplineCoeff s j *
          ((Polynomial.bernoulli (s + 1)).eval
              (((T : ℚ) + (j : ℚ) * (h : ℚ)) / (x : ℚ))
            - (Polynomial.bernoulli (s + 1)).eval
              ((((T + j * h) % x : ℕ) : ℚ) / (x : ℚ))) := by
  have hs1 : ((s : ℚ) + 1) ≠ 0 := by positivity
  have hcol : ∀ j ∈ Finset.range (s + 1),
      higherSplineCoeff s j * ∑ y ∈ Finset.Icc 1 ((T + j * h) / x),
          (((T + j * h : ℕ) : ℚ) - (x : ℚ) * (y : ℚ)) ^ s
        = (x : ℚ) ^ s / ((s : ℚ) + 1) *
          (higherSplineCoeff s j *
            ((Polynomial.bernoulli (s + 1)).eval
                (((T : ℚ) + (j : ℚ) * (h : ℚ)) / (x : ℚ))
              - (Polynomial.bernoulli (s + 1)).eval
                ((((T + j * h) % x : ℕ) : ℚ) / (x : ℚ)))) := by
    intro j _
    have key := bernoulli_column_sum_Icc_of_le s x 0 ((T + j * h) / x) hx (Nat.zero_le _)
      ((T + j * h : ℕ) : ℚ)
    rw [zero_add, Nat.cast_zero, sub_zero, nat_div_sub_floor (T + j * h) x hx] at key
    have hsum : ∑ y ∈ Finset.Icc 1 ((T + j * h) / x),
          (((T + j * h : ℕ) : ℚ) - (x : ℚ) * (y : ℚ)) ^ s
        = (x : ℚ) ^ s / ((s : ℚ) + 1) *
          ((Polynomial.bernoulli (s + 1)).eval (((T + j * h : ℕ) : ℚ) / (x : ℚ))
            - (Polynomial.bernoulli (s + 1)).eval
              ((((T + j * h) % x : ℕ) : ℚ) / (x : ℚ))) := by
      rw [div_mul_eq_mul_div, eq_div_iff hs1, mul_comm]
      exact key
    have ecast : ((T + j * h : ℕ) : ℚ) = (T : ℚ) + (j : ℚ) * (h : ℚ) := by
      push_cast
      ring
    rw [hsum, ecast]
    ring
  have hpos : ∀ j ∈ Finset.range (s + 1),
      ∑ y ∈ Finset.Icc 1 ((T + s * h) / x),
          (max ((T : ℚ) - (x : ℚ) * (y : ℚ) + (j : ℚ) * (h : ℚ)) 0) ^ s
        = ∑ y ∈ Finset.Icc 1 ((T + j * h) / x),
            (((T + j * h : ℕ) : ℚ) - (x : ℚ) * (y : ℚ)) ^ s := by
    intro j hj
    have hj' : j ≤ s := Nat.lt_succ_iff.mp (Finset.mem_range.mp hj)
    have hM : (T + j * h) / x ≤ (T + s * h) / x :=
      Nat.div_le_div_right (by have := Nat.mul_le_mul_right h hj'; omega)
    rw [← pospart_sum s (T + j * h) x ((T + s * h) / x) hs hx hM]
    refine Finset.sum_congr rfl (fun y _ => ?_)
    have e : (T : ℚ) - (x : ℚ) * (y : ℚ) + (j : ℚ) * (h : ℚ)
        = ((T + j * h : ℕ) : ℚ) - (x : ℚ) * (y : ℚ) := by
      push_cast
      ring
    rw [e]
  have step1 : ∑ y ∈ Finset.Icc 1 ((T + s * h) / x), higherSpline s h ((T : ℚ) - (x : ℚ) * (y : ℚ))
      = (∑ j ∈ Finset.range (s + 1), higherSplineCoeff s j *
          ∑ y ∈ Finset.Icc 1 ((T + j * h) / x),
            (((T + j * h : ℕ) : ℚ) - (x : ℚ) * (y : ℚ)) ^ s) / higherSplineNorm s h := by
    unfold higherSpline
    rw [← Finset.sum_div, Finset.sum_comm]
    congr 1
    refine Finset.sum_congr rfl (fun j hj => ?_)
    rw [← Finset.mul_sum, hpos j hj]
  have hn := higherSplineNorm_ne_zero s h hh
  have hfin : ∀ X S : ℚ, X / ((s : ℚ) + 1) * S / higherSplineNorm s h
      = X / (((s : ℚ) + 1) * higherSplineNorm s h) * S := by
    intro X S
    first
      | (field_simp; done)
      | (field_simp; ring)
  rw [step1, Finset.sum_congr rfl hcol, ← Finset.mul_sum]
  exact hfin _ _

/-! ### The finite-cutoff correction sum -/

/-- `𝒬_A(T) = ∑_{x ≤ A} ∑_{y ≥ 1} q_{s,h}(T - xy)`, with the exact finite cutoff
`xy ≤ T + sh` (beyond it `q = 0`, see `splineQ_column_cutoff`). -/
def splineQ (s h T A : ℕ) : ℚ :=
  ∑ x ∈ Finset.Icc 1 A, ∑ y ∈ Finset.Icc 1 ((T + s * h) / x),
    higherSplineCorrection s h ((T : ℚ) - (x : ℚ) * (y : ℚ))

/-- Any larger cutoff gives the same column sum, since `q` vanishes for `xy > T + sh`. -/
theorem splineQ_column_cutoff (s h T x M : ℕ) (hs : 1 ≤ s) (hh : 0 < h) (hx : 0 < x)
    (hM : (T + s * h) / x ≤ M) :
    ∑ y ∈ Finset.Icc 1 M, higherSplineCorrection s h ((T : ℚ) - (x : ℚ) * (y : ℚ))
      = ∑ y ∈ Finset.Icc 1 ((T + s * h) / x),
          higherSplineCorrection s h ((T : ℚ) - (x : ℚ) * (y : ℚ)) := by
  symm
  apply Finset.sum_subset (Finset.Icc_subset_Icc le_rfl hM)
  intro y hy hny
  have hy1 := (Finset.mem_Icc.mp hy).1
  have hlt : (T + s * h) / x < y := by
    by_contra hc
    exact hny (Finset.mem_Icc.mpr ⟨hy1, not_lt.mp hc⟩)
  have h2 : T + s * h < y * x := (Nat.div_lt_iff_lt_mul hx).mp hlt
  have h3 : ((T + s * h : ℕ) : ℚ) < ((y * x : ℕ) : ℚ) := by exact_mod_cast h2
  push_cast at h3
  apply higherSplineCorrection_of_le_neg s h hs hh
  nlinarith

/-- `R_A(T-1) + Q_A(T) = ∑_{x ≤ A} ∑_{y ≤ (T+sh)/x} Φ_{s,h}(T - xy)`. -/
theorem partialRiesz_add_splineQ (s h T A : ℕ) (hs : 1 ≤ s) (hh : 0 < h) :
    (partialRiesz T A : ℚ) + splineQ s h T A
      = ∑ x ∈ Finset.Icc 1 A, ∑ y ∈ Finset.Icc 1 ((T + s * h) / x),
          higherSpline s h ((T : ℚ) - (x : ℚ) * (y : ℚ)) := by
  unfold partialRiesz splineQ
  push_cast
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun x hx => ?_)
  have hx0 : 0 < x := by
    have := (Finset.mem_Icc.mp hx).1
    omega
  have hr := pospart_sum 1 T x ((T + s * h) / x) le_rfl hx0
    (Nat.div_le_div_right (by omega))
  simp only [pow_one] at hr
  rw [← hr, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun y _ => ?_)
  unfold higherSplineCorrection
  ring

/-! ### Closed forms for the symmetric-sum bookkeeping -/

theorem sum_Icc_poly (P Q R : ℚ) (A : ℕ) :
    ∑ x ∈ Finset.Icc 1 A, (P / (x : ℚ) - Q + R * (x : ℚ))
      = P * (∑ x ∈ Finset.Icc 1 A, 1 / (x : ℚ)) - Q * (A : ℚ)
        + R * ((A : ℚ) * ((A : ℚ) + 1) / 2) := by
  induction A with
  | zero => simp
  | succ A ih =>
    rw [Finset.sum_Icc_succ_top (by omega), ih, Finset.sum_Icc_succ_top (by omega)]
    push_cast
    ring

theorem fact_cast_succ (n : ℕ) :
    ((Nat.factorial (n + 1) : ℕ) : ℚ) = ((n : ℚ) + 1) * (Nat.factorial n : ℚ) := by
  rw [Nat.factorial_succ]
  push_cast
  ring

theorem fact_cast_succ2 (n : ℕ) :
    ((Nat.factorial (n + 2) : ℕ) : ℚ)
      = ((n : ℚ) + 2) * (((n : ℚ) + 1) * (Nat.factorial n : ℚ)) := by
  have f2 : Nat.factorial (n + 2) = (n + 2) * ((n + 1) * Nat.factorial n) := by
    rw [show n + 2 = (n + 1) + 1 from rfl, Nat.factorial_succ, Nat.factorial_succ]
  rw [f2]
  push_cast
  ring

theorem choose_two_cast (n : ℕ) :
    (((n + 2).choose 2 : ℕ) : ℚ) = ((n : ℚ) + 2) * ((n : ℚ) + 1) / 2 := by
  rw [Nat.cast_choose_two]
  push_cast
  ring

/-! ### Named pieces of the partial matching -/

def splineDen (n h : ℕ) : ℚ := (Nat.factorial (n + 2) : ℚ) * (h : ℚ) ^ n

def splinePolyP (n h T : ℕ) : ℚ :=
  ((n + 2).choose 2 : ℚ) * (Nat.factorial n : ℚ) * (h : ℚ) ^ n * (T : ℚ) ^ 2
    + (h : ℚ) ^ (n + 2) * splineMoment (n + 1) (n + 2)

def splinePolyQ (n h T : ℕ) : ℚ :=
  ((n : ℚ) + 2) / 2 * ((Nat.factorial (n + 1) : ℚ) * (h : ℚ) ^ n * (T : ℚ))

def splinePolyR (n h : ℕ) : ℚ :=
  ((n + 2).choose 2 : ℚ) / 6 * ((Nat.factorial n : ℚ) * (h : ℚ) ^ n)

/-- Zero mode `h² M_{s+1} / (s+1)!` (`s = n + 1`); its closed form is
`-(s-1)(3s+2) h²/24 = -n(3n+5) h²/24`, proved as `splineZeroMode_eq` in `HigherSplineMatch`. -/
def splineZeroMode (n h : ℕ) : ℚ :=
  (h : ℚ) ^ 2 * splineMoment (n + 1) (n + 2) / (Nat.factorial (n + 2) : ℚ)

/-- `𝒮_{Φ,A}(T) = -(h^(1-s)/(s+1)!) ∑_x x^s ∑_j c_j B_{s+1}({(T+jh)/x})`, `s = n + 1`. -/
noncomputable def splineBernS (n h T A : ℕ) : ℚ :=
  -(1 / splineDen n h) *
    ∑ x ∈ Finset.Icc 1 A, (x : ℚ) ^ (n + 1) *
      ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j *
        (Polynomial.bernoulli (n + 2)).eval ((((T + j * h) % x : ℕ) : ℚ) / (x : ℚ))

theorem splineD_eq (n h : ℕ) :
    (((n + 1 : ℕ) : ℚ) + 1) * higherSplineNorm (n + 1) h = splineDen n h := by
  unfold higherSplineNorm splineDen
  rw [Nat.add_sub_cancel, fact_cast_succ n, fact_cast_succ2 n]
  push_cast
  ring

theorem spline_bernoulli_poly_part_defs (n h T x : ℕ) (hx : 0 < x) :
    (x : ℚ) ^ (n + 1) * ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j *
        (Polynomial.bernoulli (n + 2)).eval (((T : ℚ) + (j : ℚ) * (h : ℚ)) / (x : ℚ))
      = splinePolyP n h T / (x : ℚ) - splinePolyQ n h T + splinePolyR n h * (x : ℚ) := by
  unfold splinePolyP splinePolyQ splinePolyR
  exact spline_bernoulli_poly_part_closed n h T x hx

/-! ### The exact same-cutoff identity (Part VI) -/

theorem spline_partial_riesz_identity (n h T A : ℕ) (hh : 0 < h) :
    (partialRiesz T A : ℚ) + splineQ (n + 1) h T A
      = ((T : ℚ) ^ 2 / 2 + splineZeroMode n h) * (∑ x ∈ Finset.Icc 1 A, 1 / (x : ℚ))
        - (T : ℚ) * (A : ℚ) / 2 + (A : ℚ) * ((A : ℚ) + 1) / 24 + splineBernS n h T A := by
  have hD := splineD_eq n h
  have hcolx : ∀ x ∈ Finset.Icc 1 A,
      ∑ y ∈ Finset.Icc 1 ((T + (n + 1) * h) / x),
          higherSpline (n + 1) h ((T : ℚ) - (x : ℚ) * (y : ℚ))
        = (x : ℚ) ^ (n + 1) / splineDen n h *
          ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j *
            ((Polynomial.bernoulli (n + 2)).eval
                (((T : ℚ) + (j : ℚ) * (h : ℚ)) / (x : ℚ))
              - (Polynomial.bernoulli (n + 2)).eval
                ((((T + j * h) % x : ℕ) : ℚ) / (x : ℚ))) := by
    intro x hx
    have hx0 : 0 < x := by
      have := (Finset.mem_Icc.mp hx).1
      omega
    rw [← hD]
    exact spline_column_total (n + 1) h T x (by omega) hh hx0
  have hterm : ∀ x ∈ Finset.Icc 1 A,
      (x : ℚ) ^ (n + 1) / splineDen n h *
          ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j *
            ((Polynomial.bernoulli (n + 2)).eval
                (((T : ℚ) + (j : ℚ) * (h : ℚ)) / (x : ℚ))
              - (Polynomial.bernoulli (n + 2)).eval
                ((((T + j * h) % x : ℕ) : ℚ) / (x : ℚ)))
        = 1 / splineDen n h *
            (splinePolyP n h T / (x : ℚ) - splinePolyQ n h T + splinePolyR n h * (x : ℚ))
          - 1 / splineDen n h * ((x : ℚ) ^ (n + 1) *
            ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j *
              (Polynomial.bernoulli (n + 2)).eval
                ((((T + j * h) % x : ℕ) : ℚ) / (x : ℚ))) := by
    intro x hx
    have hx0 : 0 < x := by
      have := (Finset.mem_Icc.mp hx).1
      omega
    have hp := spline_bernoulli_poly_part_defs n h T x hx0
    have hsub : ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j *
            ((Polynomial.bernoulli (n + 2)).eval
                (((T : ℚ) + (j : ℚ) * (h : ℚ)) / (x : ℚ))
              - (Polynomial.bernoulli (n + 2)).eval
                ((((T + j * h) % x : ℕ) : ℚ) / (x : ℚ)))
        = ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j *
              (Polynomial.bernoulli (n + 2)).eval
                (((T : ℚ) + (j : ℚ) * (h : ℚ)) / (x : ℚ))
          - ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j *
              (Polynomial.bernoulli (n + 2)).eval
                ((((T + j * h) % x : ℕ) : ℚ) / (x : ℚ)) := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl (fun j _ => by ring)
    rw [hsub]
    linear_combination (1 / splineDen n h) * hp
  have hF : (Nat.factorial n : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero n)
  have hhq : (h : ℚ) ≠ 0 := by exact_mod_cast hh.ne'
  have hn1 : (n : ℚ) + 1 ≠ 0 := by positivity
  have hn2 : (n : ℚ) + 2 ≠ 0 := by positivity
  have hP : splinePolyP n h T / splineDen n h = (T : ℚ) ^ 2 / 2 + splineZeroMode n h := by
    unfold splinePolyP splineDen splineZeroMode
    rw [choose_two_cast, fact_cast_succ2]
    field_simp
    ring
  have hQ : splinePolyQ n h T / splineDen n h = (T : ℚ) / 2 := by
    unfold splinePolyQ splineDen
    rw [fact_cast_succ, fact_cast_succ2]
    field_simp
  have hR : splinePolyR n h / splineDen n h = 1 / 12 := by
    unfold splinePolyR splineDen
    rw [choose_two_cast, fact_cast_succ2]
    field_simp
    ring
  rw [partialRiesz_add_splineQ (n + 1) h T A (by omega) hh, Finset.sum_congr rfl hcolx,
    Finset.sum_congr rfl hterm, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
    sum_Icc_poly]
  unfold splineBernS
  linear_combination (∑ x ∈ Finset.Icc 1 A, 1 / (x : ℚ)) * hP - (A : ℚ) * hQ
    + ((A : ℚ) * ((A : ℚ) + 1) / 2) * hR

end DirichletDivisor
