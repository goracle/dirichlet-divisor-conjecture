module

public import DirichletDivisor.FrequencyLocalized.MordellKernelEval
public import DirichletDivisor.FrequencyLocalized.FixedPointWatsonInputs

@[expose] public section

set_option linter.style.whitespace false

/-!
# Conservative integer-only selector for the Mordell Watson regime

The analytic regime condition is
  v > 0 and 4N + 2 ≤ π v²/σ.

For rational inputs σ=sn/sd and v=vn/vd, piFx P satisfies
  |piFx P / 2^P - π| ≤ 20(P+1)/2^P.

Consequently
  (piFx P - 20(P+1)) / 2^P ≤ π.

The Boolean selector below tests the corresponding cross-multiplied
integer inequality. A true result therefore certifies the analytic Watson
condition. A false result is deliberately inconclusive and must select the
entire-series branch. The predicate involves only integer arithmetic.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Integer predicate sufficient for the analytic Watson regime. The
subtracted term is a rigorous lower-error allowance for the Machin π word. -/
def mordellUseWatsonRatPredicate
    (P N sn sd vn vd : ℕ) : Prop :=
  0 < vn ∧
    (4 * (N : ℤ) + 2) * (2 : ℤ) ^ P * (vd : ℤ) ^ 2 * (sn : ℤ) ≤
      (piFx P - ((20 * (P + 1) : ℕ) : ℤ)) *
        (vn : ℤ) ^ 2 * (sd : ℤ)

instance (P N sn sd vn vd : ℕ) : Decidable (mordellUseWatsonRatPredicate P N sn sd vn vd) := by
  unfold mordellUseWatsonRatPredicate
  infer_instance

/-- Executable selector. It uses only the integer predicate above. -/
def mordellUseWatsonRat
    (P N sn sd vn vd : ℕ) : Bool :=
  decide (mordellUseWatsonRatPredicate P N sn sd vn vd)

/-- Unfolding the Boolean selector recovers its decidable integer test. -/
theorem mordellUseWatsonRat_eq_true
    (P N sn sd vn vd : ℕ) :
    mordellUseWatsonRat P N sn sd vn vd = true ↔
      mordellUseWatsonRatPredicate P N sn sd vn vd := by
  simp [mordellUseWatsonRat]

/-- If the integer selector chooses Watson, the analytic regime condition
used by Eapprox is guaranteed. No floating-point or real-valued branch
test is used by the selector itself. -/
theorem mordellUseWatsonRat_sound
    (P N sn sd vn vd : ℕ)
    (hsn : 0 < sn) (hsd : 0 < sd) (hvd : 0 < vd)
    (hselect : mordellUseWatsonRat P N sn sd vn vd = true) :
    useWatson ((sn : ℝ) / sd) ((vn : ℝ) / vd) N := by
  obtain ⟨hvn, hInt⟩ :=
    (mordellUseWatsonRat_eq_true P N sn sd vn vd).1 hselect
  have hsnR : (0 : ℝ) < sn := by exact_mod_cast hsn
  have hsdR : (0 : ℝ) < sd := by exact_mod_cast hsd
  have hvdR : (0 : ℝ) < vd := by exact_mod_cast hvd
  have hvnR : (0 : ℝ) < vn := by exact_mod_cast hvn
  have hpow : (0 : ℝ) < (2 : ℝ) ^ P := by positivity
  have hIntR :
      (4 * (N : ℝ) + 2) * (2 : ℝ) ^ P * (vd : ℝ) ^ 2 * (sn : ℝ) ≤
        ((piFx P : ℝ) - 20 * ((P : ℝ) + 1)) *
          (vn : ℝ) ^ 2 * (sd : ℝ) := by
    exact_mod_cast hInt
  let L : ℝ := (piFx P : ℝ) - 20 * ((P : ℝ) + 1)
  have hscale :
      (piFx P : ℝ) / (2 : ℝ) ^ P -
          20 * ((P : ℝ) + 1) / (2 : ℝ) ^ P ≤ Real.pi := by
    have hErr := (abs_le.mp (piFx_error P)).2
    linarith
  have hpiLower : L / (2 : ℝ) ^ P ≤ Real.pi := by
    dsimp [L]
    rw [sub_div]
    exact hscale
  have hden : 0 < (2 : ℝ) ^ P * (vd : ℝ) ^ 2 * (sn : ℝ) := by
    positivity
  have hfactor : 0 < (vn : ℝ) ^ 2 * (sd : ℝ) := by
    positivity
  have hL : 0 < L := by
    by_contra hnot
    have hL' : L ≤ 0 := le_of_not_gt hnot
    have hnonpos :
        L * ((vn : ℝ) ^ 2 * (sd : ℝ)) ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg hL' hfactor.le
    have hlhs : 0 < (4 * (N : ℝ) + 2) * (2 : ℝ) ^ P * (vd : ℝ) ^ 2 * (sn : ℝ) := by
      positivity
    have hI2 : (4 * (N : ℝ) + 2) * (2 : ℝ) ^ P * (vd : ℝ) ^ 2 * (sn : ℝ) ≤
        L * ((vn : ℝ) ^ 2 * (sd : ℝ)) := by
      simp only [L]
      linarith [hIntR]
    linarith
  have hIntProduct :
      (4 * (N : ℝ) + 2) *
          ((2 : ℝ) ^ P * (vd : ℝ) ^ 2 * (sn : ℝ)) ≤
        L * ((vn : ℝ) ^ 2 * (sd : ℝ)) := by
    dsimp [L]
    nlinarith [hIntR]
  have hratio :
      (4 * (N : ℝ) + 2) ≤
        L * ((vn : ℝ) ^ 2 * (sd : ℝ)) /
          ((2 : ℝ) ^ P * (vd : ℝ) ^ 2 * (sn : ℝ)) :=
    (le_div_iff₀ hden).2 hIntProduct
  let r : ℝ :=
    ((vn : ℝ) ^ 2 * (sd : ℝ)) /
      ((vd : ℝ) ^ 2 * (sn : ℝ))
  have hr : 0 < r := by
    dsimp [r]
    positivity
  have hratioEq :
      L * ((vn : ℝ) ^ 2 * (sd : ℝ)) /
          ((2 : ℝ) ^ P * (vd : ℝ) ^ 2 * (sn : ℝ)) =
        (L / (2 : ℝ) ^ P) * r := by
    dsimp [r]
    field_simp
    <;> ring
  rw [hratioEq] at hratio
  have hW :
      4 * (N : ℝ) + 2 ≤
        mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd) := by
    calc
      4 * (N : ℝ) + 2 ≤ (L / (2 : ℝ) ^ P) * r := hratio
      _ ≤ Real.pi * r :=
        mul_le_mul_of_nonneg_right hpiLower hr.le
      _ = mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd) := by
        dsimp [r]
        unfold mordellW
        field_simp [ne_of_gt hsnR, ne_of_gt hvdR]
        <;> ring
  change
    0 < ((vn : ℝ) / (vd : ℝ)) ∧
      4 * (N : ℝ) + 2 ≤
        mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)
  exact ⟨div_pos hvnR hvdR, hW⟩

/-- If the rational selector is false, its sufficient integer criterion
failed. This says nothing about the analytic test, so the entire series is
the safe fallback. -/
theorem mordellUseWatsonRat_false_not_certified
    (P N sn sd vn vd : ℕ)
    (hselect : mordellUseWatsonRat P N sn sd vn vd = false) :
    ¬ mordellUseWatsonRatPredicate P N sn sd vn vd := by
  intro h
  have htrue := (mordellUseWatsonRat_eq_true P N sn sd vn vd).2 h
  rw [hselect] at htrue
  cases htrue


/-- A natural quotient enlarged by one is a safe integer upper bound for
the real quotient. -/
def mordellNatDivUpper (a b : ℕ) : ℕ := a / b + 1

theorem mordellNatDivUpper_mul_ge (a b : ℕ) (hb : 0 < b) :
    a ≤ mordellNatDivUpper a b * b := by
  have hdiv := Nat.div_add_mod a b
  have hmod := Nat.mod_lt a hb
  unfold mordellNatDivUpper
  nlinarith

/-- Integer upper bound for 2w = 2πv²/σ. The π numerator uses the certified
upper bound piFx P + 20(P+1), and the final division is natural-number
division followed by one extra unit. -/
def mordellWIntegerCeilUpper
    (P vn vd sn sd : ℕ) : ℕ :=
  mordellNatDivUpper
    (2 * (Int.toNat (piFx P) + 20 * (P + 1)) * vn ^ 2 * sd)
    (2 ^ P * vd ^ 2 * sn)

/-- The rational integer upper bound dominates the analytic value 2w.
This supplies the truncation-length input for a computable entire-series
branch without evaluating a real ceiling. -/
theorem mordellWIntegerCeilUpper_spec
    (P vn vd sn sd : ℕ) (hP : 10 ≤ P)
    (hsn : 0 < sn) (hsd : 0 < sd) (hvd : 0 < vd) :
    2 * mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd) ≤
      (mordellWIntegerCeilUpper P vn vd sn sd : ℝ) := by
  have hsnR : (0 : ℝ) < sn := by exact_mod_cast hsn
  have hsdR : (0 : ℝ) < sd := by exact_mod_cast hsd
  have hvdR : (0 : ℝ) < vd := by exact_mod_cast hvd
  have hpow : (0 : ℝ) < (2 : ℝ) ^ P := by positivity
  have hpiHat := piHat_ge_two P hP
  have hpiFxR : 0 < (piFx P : ℝ) := by
    have hmul : 2 * (2 : ℝ) ^ P ≤ (piFx P : ℝ) :=
      (le_div_iff₀ hpow).1 hpiHat
    linarith
  have hpiFx : 0 < piFx P := by exact_mod_cast hpiFxR
  have hnat :
      ((Int.toNat (piFx P) : ℕ) : ℝ) = (piFx P : ℝ) := by
    have hz := Int.toNat_of_nonneg (le_of_lt hpiFx)
    exact_mod_cast hz
  have hpiUpper : Real.pi ≤
      ((Int.toNat (piFx P) + 20 * (P + 1) : ℕ) : ℝ) /
        (2 : ℝ) ^ P := by
    have hErr := (abs_le.mp (piFx_error P)).1
    have hbase :
        Real.pi ≤ (piFx P : ℝ) / (2 : ℝ) ^ P +
          20 * ((P : ℝ) + 1) / (2 : ℝ) ^ P := by
      linarith
    have hU :
        ((Int.toNat (piFx P) + 20 * (P + 1) : ℕ) : ℝ) =
          (piFx P : ℝ) + 20 * ((P : ℝ) + 1) := by
      rw [Nat.cast_add, hnat]
      push_cast
      ring
    rw [hU, add_div]
    exact hbase
  let R : ℝ :=
    ((vn : ℝ) ^ 2 * (sd : ℝ)) /
      ((vd : ℝ) ^ 2 * (sn : ℝ))
  have hR : 0 ≤ R := by
    dsimp [R]
    positivity
  have hW :
      mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd) = Real.pi * R := by
    dsimp [R]
    unfold mordellW
    field_simp [ne_of_gt hsnR, ne_of_gt hvdR]
    <;> ring
  let a : ℕ := 2 * (Int.toNat (piFx P) + 20 * (P + 1)) * vn ^ 2 * sd
  let b : ℕ := 2 ^ P * vd ^ 2 * sn
  have hb : 0 < b := by
    dsimp [b]
    exact Nat.mul_pos (Nat.mul_pos (by positivity) (Nat.pow_pos hvd))
      hsn
  have hdivNat := mordellNatDivUpper_mul_ge a b hb
  have haCast :
      (a : ℝ) =
        2 * ((Int.toNat (piFx P) + 20 * (P + 1) : ℕ) : ℝ) *
          (vn : ℝ) ^ 2 * (sd : ℝ) := by
    dsimp [a]
    push_cast
    ring
  have hbCast :
      (b : ℝ) =
        (2 : ℝ) ^ P * (vd : ℝ) ^ 2 * (sn : ℝ) := by
    dsimp [b]
    push_cast
    ring
  have hbR : 0 < (b : ℝ) := by exact_mod_cast hb
  have hdivReal :
      (a : ℝ) / (b : ℝ) ≤
        (mordellNatDivUpper a b : ℝ) :=
    (div_le_iff₀ hbR).2 (by exact_mod_cast hdivNat)
  have habRatio :
      (a : ℝ) / (b : ℝ) =
        ((Int.toNat (piFx P) + 20 * (P + 1) : ℕ) : ℝ) /
          (2 : ℝ) ^ P * (2 * R) := by
    rw [haCast, hbCast]
    dsimp [R]
    field_simp [ne_of_gt hsnR, ne_of_gt hvdR]
    <;> ring
  calc
    2 * mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)
        = 2 * (Real.pi * R) := by rw [hW]
    _ ≤ 2 *
        ((((Int.toNat (piFx P) + 20 * (P + 1) : ℕ) : ℝ) /
          (2 : ℝ) ^ P) * R) :=
      mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_right hpiUpper hR) (by norm_num)
    _ = (a : ℝ) / (b : ℝ) := by rw [habRatio]; ring
    _ ≤ (mordellNatDivUpper a b : ℝ) := hdivReal
    _ = (mordellWIntegerCeilUpper P vn vd sn sd : ℝ) := by
      simp [mordellWIntegerCeilUpper, mordellNatDivUpper, a, b]

end ThreeTen
end DirichletDivisor
