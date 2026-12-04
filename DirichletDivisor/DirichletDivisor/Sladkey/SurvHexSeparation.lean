import DirichletDivisor.Sladkey.SurvHexFloorGap
import DirichletDivisor.Sladkey.RootEntry

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
For a small root index, the two adjacent square-root floors are separated by
much more than the unit floor error.  The deliberately coarse constant
`10^6` is far weaker than the available `10^7/9` scale separation.

This proves the dominance hypothesis needed by `rootGap_of_floor_dominance`
from the actual definitions of `x2` and `x5`; it is not an additional
assumption about the roots.
-/
theorem rootFloorDominance_of_scale
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hs : 1 ≤ s)
    (hscale : 16 * (s : ℝ) < t) :
    Nat.sqrt (n / (s + 1)) + 1 < Nat.sqrt (n / s) ∧
      Nat.sqrt (n / s) <
        s * (Nat.sqrt (n / s) - (Nat.sqrt (n / (s + 1)) + 1)) *
          (Nat.sqrt (n / s) - (Nat.sqrt (n / (s + 1)) + 1)) := by
  let x2 : ℕ := Nat.sqrt (n / s)
  let x5 : ℕ := Nat.sqrt (n / (s + 1)) + 1
  let d : ℕ := x2 - x5

  have hsR : (0 : ℝ) < (s : ℝ) := by exact_mod_cast (Nat.zero_lt_of_lt hs)
  have hs1R : (1 : ℝ) ≤ (s : ℝ) := by exact_mod_cast hs
  have hsp1 : (0 : ℝ) < (s : ℝ) + 1 := by positivity
  have hnpos : (0 : ℝ) < (n : ℝ) := by rw [hn]; positivity
  let A : ℝ := Real.sqrt ((n : ℝ) / (s : ℝ))
  let B : ℝ := Real.sqrt ((n : ℝ) / ((s : ℝ) + 1))
  have hApos : 0 < A := by dsimp [A]; exact Real.sqrt_pos.2 (by positivity)
  have hBpos : 0 < B := by dsimp [B]; exact Real.sqrt_pos.2 (by positivity)
  have hA2 : A ^ 2 = (n : ℝ) / (s : ℝ) := by
    dsimp [A]
    exact Real.sq_sqrt (by positivity)
  have hB2 : B ^ 2 = (n : ℝ) / ((s : ℝ) + 1) := by
    dsimp [B]
    exact Real.sq_sqrt (by positivity)
  have hfracBA : (n : ℝ) / ((s : ℝ) + 1) ≤ (n : ℝ) / (s : ℝ) := by
    apply (div_le_div_iff₀ hsp1 hsR).2
    nlinarith [hnpos]
  have hBA : B ≤ A := by
    dsimp [A, B]
    exact Real.sqrt_le_sqrt hfracBA
  have hDelta : (A - B) * (A + B) =
      (n : ℝ) / ((s : ℝ) * ((s : ℝ) + 1)) := by
    have hfrac : (n : ℝ) / (s : ℝ) - (n : ℝ) / ((s : ℝ) + 1) =
        (n : ℝ) / ((s : ℝ) * ((s : ℝ) + 1)) := by
      field_simp [ne_of_gt hsR, ne_of_gt hsp1]
      ring
    calc
      (A - B) * (A + B) = A ^ 2 - B ^ 2 := by ring
      _ = (n : ℝ) / (s : ℝ) - (n : ℝ) / ((s : ℝ) + 1) := by rw [hA2, hB2]
      _ = (n : ℝ) / ((s : ℝ) * ((s : ℝ) + 1)) := hfrac

  have hA4t : 4 * t ≤ A := by
    by_contra hnot
    have hlt : A < 4 * t := lt_of_not_ge hnot
    have hmul : A * A < (4 * t) * (4 * t) :=
      mul_self_lt_mul_self (le_of_lt hApos) hlt
    have hsq : (n : ℝ) / (s : ℝ) < 16 * t ^ 2 := by
      calc
        (n : ℝ) / (s : ℝ) = A ^ 2 := hA2.symm
        _ = A * A := by ring
        _ < (4 * t) * (4 * t) := hmul
        _ = 16 * t ^ 2 := by ring
    have hdiv : t ^ 3 < 16 * t ^ 2 * (s : ℝ) := by
      rw [hn] at hsq
      exact (div_lt_iff₀ hsR).mp hsq
    have hdiff : 0 < t - 16 * (s : ℝ) := by linarith [hscale]
    have hprod : 0 < t ^ 2 * (t - 16 * (s : ℝ)) :=
      mul_pos (sq_pos_of_ne_zero ht.ne') hdiff
    nlinarith [hdiv, hprod]

  have hmulA : 4 * t * A ≤ A ^ 2 := by
    have h := mul_le_mul_of_nonneg_right hA4t (le_of_lt hApos)
    simpa [pow_two] using h
  have hsumAB : A + B ≤ 2 * A := by linarith [hBA]
  have hbase : (2 * t / ((s : ℝ) + 1)) * (A + B) ≤
      (n : ℝ) / ((s : ℝ) * ((s : ℝ) + 1)) := by
    calc
      (2 * t / ((s : ℝ) + 1)) * (A + B) ≤
          (2 * t / ((s : ℝ) + 1)) * (2 * A) :=
        mul_le_mul_of_nonneg_left hsumAB (by positivity)
      _ = (4 * t * A) / ((s : ℝ) + 1) := by ring
      _ ≤ (A ^ 2) / ((s : ℝ) + 1) :=
        div_le_div_of_nonneg_right hmulA (le_of_lt hsp1)
      _ = (n : ℝ) / ((s : ℝ) * ((s : ℝ) + 1)) := by
        rw [hA2]
        field_simp [ne_of_gt hsR, ne_of_gt hsp1]
  have hgap : 2 * t / ((s : ℝ) + 1) ≤ A - B := by
    have hmul : (2 * t / ((s : ℝ) + 1)) * (A + B) ≤ (A - B) * (A + B) := by
      rw [hDelta]
      exact hbase
    exact le_of_mul_le_mul_right hmul (add_pos hApos hBpos)
  have hqBig : 2 < t / ((s : ℝ) + 1) := by
    apply (lt_div_iff₀ hsp1).2
    nlinarith [hscale, hs1R]

  have hfloor2 := sqrt_div_bounds n s (by omega)
  have hfloor5 := sqrt_div_bounds n (s + 1) (by omega)
  have hx2leA : (x2 : ℝ) ≤ A := by
    dsimp [x2, A]
    exact hfloor2.1
  have hx2lower : A - 1 < (x2 : ℝ) := by
    dsimp [x2, A]
    linarith [hfloor2.2]
  have hf5 : (Nat.sqrt (n / (s + 1)) : ℝ) ≤
      Real.sqrt ((n : ℝ) / ((s : ℝ) + 1)) := by
    simpa [Nat.cast_add] using hfloor5.1
  have hx5upper : (x5 : ℝ) ≤ B + 1 := by
    simpa [x5, B, Nat.cast_add] using add_le_add_right hf5 1

  have hgapQ : 2 * (t / ((s : ℝ) + 1)) ≤ A - B := by
    convert hgap using 1 <;> ring
  have hDreal : t / ((s : ℝ) + 1) < (x2 : ℝ) - (x5 : ℝ) := by
    have hDlower :
        2 * (t / ((s : ℝ) + 1)) - 2 < (x2 : ℝ) - (x5 : ℝ) := by
      linarith [hgapQ, hx2lower, hx5upper]
    linarith [hDlower, hqBig]
  have hx5x2 : x5 < x2 := by
    exact_mod_cast (show (x5 : ℝ) < (x2 : ℝ) by linarith [hDreal, hqBig])
  have hdpos : 0 < d := by
    dsimp [d]
    omega
  have hdCast : (d : ℝ) = (x2 : ℝ) - (x5 : ℝ) := by
    dsimp [d]
    exact_mod_cast (Nat.cast_sub (Nat.le_of_lt hx5x2))
  have hqd : t / ((s : ℝ) + 1) < (d : ℝ) := by
    rw [hdCast]
    exact hDreal
  have hhalf : t / (2 * (s : ℝ)) ≤ t / ((s : ℝ) + 1) := by
    apply (div_le_div_iff₀ (by positivity) hsp1).2
    nlinarith [ht.le, hs1R]
  have hdgt : t / (2 * (s : ℝ)) < (d : ℝ) := hhalf.trans_lt hqd
  have hsqD : (t / (2 * (s : ℝ))) ^ 2 < (d : ℝ) ^ 2 := by
    have h := mul_self_lt_mul_self (by positivity : (0 : ℝ) ≤ t / (2 * (s : ℝ))) hdgt
    simpa [pow_two] using h
  have hsd : t ^ 2 / (4 * (s : ℝ)) < (s : ℝ) * (d : ℝ) ^ 2 := by
    have hmul := mul_lt_mul_of_pos_left hsqD hsR
    have heq : (s : ℝ) * (t / (2 * (s : ℝ))) ^ 2 =
        t ^ 2 / (4 * (s : ℝ)) := by
      field_simp [ne_of_gt hsR]
      ring
    calc
      t ^ 2 / (4 * (s : ℝ)) = (s : ℝ) * (t / (2 * (s : ℝ))) ^ 2 := heq.symm
      _ < (s : ℝ) * (d : ℝ) ^ 2 := hmul

  have hprod : 0 < (s : ℝ) * t ^ 3 * (t - 16 * (s : ℝ)) := by
    have hdiff : 0 < t - 16 * (s : ℝ) := by linarith [hscale]
    exact mul_pos (mul_pos hsR (pow_pos ht 3)) hdiff
  have hqSq : (t ^ 2 / (4 * (s : ℝ))) ^ 2 = t ^ 4 / (16 * (s : ℝ) ^ 2) := by
    field_simp [ne_of_gt hsR]
    ring
  have hAqSq : A ^ 2 < (t ^ 2 / (4 * (s : ℝ))) ^ 2 := by
    rw [hA2, hn, hqSq]
    apply (div_lt_div_iff₀ hsR (by positivity)).2
    nlinarith [hprod]
  have hqpos : 0 < t ^ 2 / (4 * (s : ℝ)) := by positivity
  have hA_lt : A < t ^ 2 / (4 * (s : ℝ)) := by
    by_contra hnot
    have hle : t ^ 2 / (4 * (s : ℝ)) ≤ A := le_of_not_gt hnot
    have hsqle : (t ^ 2 / (4 * (s : ℝ))) ^ 2 ≤ A ^ 2 := by
      have h := mul_self_le_mul_self (le_of_lt hqpos) hle
      simpa [pow_two] using h
    nlinarith [hAqSq, hsqle]

  have hDomR : (x2 : ℝ) < (s : ℝ) * (d : ℝ) * (d : ℝ) := by
    calc
      (x2 : ℝ) ≤ A := hx2leA
      _ < t ^ 2 / (4 * (s : ℝ)) := hA_lt
      _ < (s : ℝ) * (d : ℝ) ^ 2 := hsd
      _ = (s : ℝ) * (d : ℝ) * (d : ℝ) := by ring
  have hDomNat : x2 < s * d * d := by exact_mod_cast hDomR

  change x5 < x2 ∧ x2 < s * (x2 - x5) * (x2 - x5)
  refine ⟨hx5x2, ?_⟩
  simpa [d, Nat.mul_assoc] using hDomNat



/-- The original small-root interface, now discharged through the scale lemma. -/
theorem rootFloorDominance_of_small
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hs : 1 ≤ s)
    (hsSmall : (s : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    Nat.sqrt (n / (s + 1)) + 1 < Nat.sqrt (n / s) ∧
      Nat.sqrt (n / s) <
        s * (Nat.sqrt (n / s) - (Nat.sqrt (n / (s + 1)) + 1)) *
          (Nat.sqrt (n / s) - (Nat.sqrt (n / (s + 1)) + 1)) := by
  have hscale : 16 * (s : ℝ) < t := by
    have hsR : (0 : ℝ) < s := by exact_mod_cast (Nat.zero_lt_of_lt hs)
    nlinarith [hsSmall]
  exact rootFloorDominance_of_scale n s t hn ht hs hscale

/-- Root-floor dominance throughout the wider s ≤ t/4000 interval. -/
theorem rootFloorDominance_of_small_wide
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hs : 1 ≤ s)
    (hsSmall : (s : ℝ) ≤ t / 4000) :
    Nat.sqrt (n / (s + 1)) + 1 < Nat.sqrt (n / s) ∧
      Nat.sqrt (n / s) <
        s * (Nat.sqrt (n / s) - (Nat.sqrt (n / (s + 1)) + 1)) *
          (Nat.sqrt (n / s) - (Nat.sqrt (n / (s + 1)) + 1)) := by
  have hsR : (0 : ℝ) < s := by exact_mod_cast (Nat.zero_lt_of_lt hs)
  have hscale : 16 * (s : ℝ) < t := by
    have hmul : (16 : ℝ) * (s : ℝ) ≤ 16 * (t / 4000) :=
      mul_le_mul_of_nonneg_left hsSmall (by norm_num : (0 : ℝ) ≤ 16)
    linarith [ht, hmul]
  exact rootFloorDominance_of_scale n s t hn ht hs hscale

end Sladkey
end DirichletDivisor
