module

public import Mathlib
public import DirichletDivisor.Gevrey
public import DirichletDivisor.ThreeTen.ReciprocalShellApproximation
public import Mathlib.Data.Nat.Log


@[expose] public section


set_option linter.style.whitespace false

/-!
# Fixed geometric order and logarithmic Taylor order for reciprocal shells

The eighth-order geometric truncation gives an N^-2 envelope error because
the reciprocal block ratio is at most N^-1/4.  The exponential Taylor order
is chosen explicitly as O(log N); the existing Gevrey factorial lower bound
then gives another N^-2 error.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Taylor order M = 513 + 2 log₂ N.  Thus the number of polynomial
moments is logarithmic in N for the fixed geometric order J = 7. -/
def reciprocalShellTaylorOrder (N : ℕ) : ℕ :=
  511 + 2 * (Nat.log 2 N + 1)

theorem reciprocalShellTaylorOrder_eq_log (N : ℕ) :
    reciprocalShellTaylorOrder N = 513 + 2 * Nat.log 2 N := by
  unfold reciprocalShellTaylorOrder
  omega

/-- The chosen Taylor order has enough terms to dominate the fixed
constant in the factorial comparison. -/
theorem reciprocalShellTaylorOrder_large (N : ℕ) :
    512 ≤ reciprocalShellTaylorOrder N + 1 := by
  unfold reciprocalShellTaylorOrder
  omega

/-- The logarithmic order is large enough that 2^(M+1) dominates N². -/
theorem reciprocalShellTaylorOrder_power_bound (N : ℕ) :
    N ^ 2 ≤ 2 ^ (reciprocalShellTaylorOrder N + 1) := by
  let k : ℕ := Nat.log 2 N + 1
  have hlog : N < 2 ^ k := by
    dsimp [k]
    exact Nat.lt_pow_succ_log_self (by norm_num : 1 < 2) N
  have hsquare : N ^ 2 ≤ (2 ^ k) ^ 2 := by
    gcongr
  have hsquareEq : (2 ^ k) ^ 2 = 2 ^ (2 * k) := by
    calc
      (2 ^ k) ^ 2 = (2 ^ k) * (2 ^ k) := by rw [pow_two]
      _ = 2 ^ (k + k) := by rw [← pow_add]
      _ = 2 ^ (2 * k) := by congr 1 <;> omega
  have hexp : 2 * k ≤ reciprocalShellTaylorOrder N + 1 := by
    dsimp [k, reciprocalShellTaylorOrder]
    omega
  have hpow : 2 ^ (2 * k) ≤
      2 ^ (reciprocalShellTaylorOrder N + 1) := by
    gcongr
  calc
    N ^ 2 ≤ (2 ^ k) ^ 2 := hsquare
    _ = 2 ^ (2 * k) := hsquareEq
    _ ≤ 2 ^ (reciprocalShellTaylorOrder N + 1) := hpow

/-- The chosen order makes the exponential Taylor ratio at most 1/2
uniformly for the degree-seven geometric residual. -/
theorem reciprocalShellTaylorRatio_J7 (M : ℕ)
    (hM : 512 ≤ M + 1) :
    2 * Real.pi * ((7 : ℝ) + 2) / ((M : ℝ) + 2) ≤ 1 / 2 := by
  have hMreal : (512 : ℝ) ≤ (M : ℝ) + 1 := by
    exact_mod_cast hM
  have hden : 0 < (M : ℝ) + 2 := by positivity
  apply (div_le_iff₀ hden).2
  have hpi : 18 * Real.pi ≤ 72 := by
    have h4 := Real.pi_lt_four
    linarith
  have hden' : (513 : ℝ) ≤ (M : ℝ) + 2 := by
    exact_mod_cast (show 513 ≤ M + 2 by omega)
  linarith

/-- Fourth-root scale lower bound at the shell threshold. -/
theorem reciprocalQuarterScale_ge_512 (N : ℕ)
    (hN : 2 ^ 36 ≤ N) :
    512 ≤ reciprocalQuarterScale N := by
  have hNreal : (2 : ℝ) ^ 36 ≤ (N : ℝ) := by
    exact_mod_cast hN
  have hpow := Real.rpow_le_rpow
    (by positivity : (0 : ℝ) ≤ (2 : ℝ) ^ 36)
    hNreal
    (by norm_num : (0 : ℝ) ≤ (1 / 4 : ℝ))
  have hpowEq :
      ((2 : ℝ) ^ 36) ^ (1 / 4 : ℝ) = 512 := by
    rw [← Real.rpow_natCast]
    rw [← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
    norm_num
  calc
    (512 : ℝ) = ((2 : ℝ) ^ 36) ^ (1 / 4 : ℝ) := hpowEq.symm
    _ ≤ (N : ℝ) ^ (1 / 4 : ℝ) := hpow
    _ = reciprocalQuarterScale N :=
      (reciprocalQuarterScale_eq_rpow N).symm

/-- At J = 7 the geometric smallness hypothesis is automatic for every
N in the balanced-shell range. -/
theorem reciprocalBalancedShell_phaseScale_J7 (N : ℕ)
    (hN : 2 ^ 36 ≤ N) :
    2 * Real.pi * (1 / reciprocalQuarterScale N) ^ 8 ≤ 1 := by
  have hNpos : 0 < N := by omega
  have hRpos := reciprocalQuarterScale_pos N hNpos
  have hRlarge := reciprocalQuarterScale_ge_512 N hN
  have hInv :
      1 / reciprocalQuarterScale N ≤ (1 : ℝ) / 512 := by
    apply (div_le_iff₀ hRpos).2
    nlinarith
  have hpow :
      (1 / reciprocalQuarterScale N) ^ 8 ≤ (1 / (512 : ℝ)) ^ 8 :=
    pow_le_pow_left₀ (by positivity) hInv 8
  have hpowSmall : (1 / (512 : ℝ)) ^ 8 ≤ 1 / 512 := by
    norm_num
  calc
    2 * Real.pi * (1 / reciprocalQuarterScale N) ^ 8
        ≤ 2 * Real.pi * (1 / (512 : ℝ)) ^ 8 :=
      mul_le_mul_of_nonneg_left hpow (by positivity)
    _ ≤ 2 * Real.pi * (1 / 512) :=
      mul_le_mul_of_nonneg_left hpowSmall (by positivity)
    _ ≤ 1 := by
      have hpi := Real.pi_lt_four
      nlinarith

/-- Factorial Taylor tail for the fixed residual bound 9π·2:
once M is at least 512 and 2^(M+1) ≥ N², the tail is O(N^-2). -/
theorem reciprocalShellFactorialTail_le_inv_sq
    (N M : ℕ) (hN : 0 < N)
    (hMlarge : 512 ≤ M + 1)
    (hNpower : N ^ 2 ≤ 2 ^ (M + 1)) :
    2 * (18 * Real.pi) ^ (M + 1) /
        (Nat.factorial (M + 1) : ℝ) ≤
      2 / (N : ℝ) ^ 2 := by
  let n : ℕ := M + 1
  have hnpos : 0 < n := by
    dsimp [n]
    omega
  have hnlarge : (512 : ℝ) ≤ (n : ℝ) := by
    exact_mod_cast hMlarge
  have hNpos : (0 : ℝ) < N := by
    exact_mod_cast hN
  have hE : Real.exp 1 < 3 := by
    have h := Real.exp_one_lt_d9
    linarith
  have hpi : Real.pi < 4 := Real.pi_lt_four
  have hCnonneg : 0 ≤ 18 * Real.pi := by positivity
  have hCbound : 18 * Real.pi ≤ 72 := by
    linarith
  have hnC : 2 * Real.exp 1 * (18 * Real.pi) ≤ (n : ℝ) := by
    calc
      2 * Real.exp 1 * (18 * Real.pi)
          ≤ 2 * 3 * (18 * Real.pi) :=
        mul_le_mul_of_nonneg_right (by linarith) hCnonneg
      _ ≤ 2 * 3 * 72 := by
        exact mul_le_mul_of_nonneg_left hCbound (by norm_num)
      _ ≤ (n : ℝ) := by
        have hnlarge' : (512 : ℝ) ≤ (n : ℝ) := hnlarge
        linarith
  have hCsmall :
      18 * Real.pi ≤ (n : ℝ) / (2 * Real.exp 1) :=
    (le_div_iff₀ (by positivity : (0 : ℝ) < 2 * Real.exp 1)).2
      (by rw [mul_comm (18 * Real.pi) (2 * Real.exp 1)]; exact hnC)
  have hpow :
      (18 * Real.pi) ^ n ≤
        ((n : ℝ) / (2 * Real.exp 1)) ^ n :=
    pow_le_pow_left₀ hCnonneg hCsmall n
  have hdivBase :
      (n : ℝ) / (2 * Real.exp 1) =
        (1 / 2 : ℝ) * ((n : ℝ) / Real.exp 1) := by
    field_simp [(Real.exp_pos 1).ne']
    <;> ring
  have hdivEq :
      ((n : ℝ) / (2 * Real.exp 1)) ^ n =
        (1 / 2 : ℝ) ^ n * ((n : ℝ) / Real.exp 1) ^ n := by
    rw [hdivBase, mul_pow]
  have hfactorial :
      ((n : ℝ) / Real.exp 1) ^ n ≤
        (Nat.factorial n : ℝ) :=
    DirichletDivisor.div_exp_pow_le_factorial n
  have hfactorial_pos :
      0 < (Nat.factorial n : ℝ) := by
    exact_mod_cast Nat.factorial_pos n
  have hprod :
      (18 * Real.pi) ^ n ≤
        (1 / 2 : ℝ) ^ n * (Nat.factorial n : ℝ) := by
    calc
      (18 * Real.pi) ^ n ≤
          ((n : ℝ) / (2 * Real.exp 1)) ^ n := hpow
      _ = (1 / 2 : ℝ) ^ n * ((n : ℝ) / Real.exp 1) ^ n :=
        hdivEq
      _ ≤ (1 / 2 : ℝ) ^ n * (Nat.factorial n : ℝ) :=
        mul_le_mul_of_nonneg_left hfactorial (by positivity)
  have hquot :
      (18 * Real.pi) ^ n / (Nat.factorial n : ℝ) ≤
        (1 / 2 : ℝ) ^ n :=
    (div_le_iff₀ hfactorial_pos).2 hprod
  have hNpower' : N ^ 2 ≤ 2 ^ n := by
    simpa [n] using hNpower
  have hNpowerR :
      (N : ℝ) ^ 2 ≤ (2 : ℝ) ^ n := by
    exact_mod_cast hNpower'
  have hInvPower :
      (1 / 2 : ℝ) ^ n ≤ 1 / (N : ℝ) ^ 2 := by
    rw [div_pow, one_pow]
    apply (div_le_div_iff₀ (by positivity) (by positivity)).2
    simpa only [one_mul, mul_one] using hNpowerR
  calc
    2 * (18 * Real.pi) ^ n / (Nat.factorial n : ℝ)
        = 2 * ((18 * Real.pi) ^ n / (Nat.factorial n : ℝ)) := by ring
    _ ≤ 2 * (1 / 2 : ℝ) ^ n :=
      mul_le_mul_of_nonneg_left hquot (by norm_num : (0 : ℝ) ≤ 2)
    _ ≤ 2 * (1 / (N : ℝ) ^ 2) :=
      mul_le_mul_of_nonneg_left hInvPower (by norm_num : (0 : ℝ) ≤ 2)
    _ = 2 / (N : ℝ) ^ 2 := by ring

/-- On a balanced shell, the eighth-order geometric truncation and the
logarithmic Taylor order both give an N^-2 pointwise weighted-envelope
error.  The Taylor polynomial has degree 5131 + 20 log₂ N. -/
theorem reciprocalBalancedShell_weightedTaylor_error_J7
    (N X h B : ℕ) (t : ℝ)
    (hN : 2 ^ 36 ≤ N)
    (hXlower :
      (reciprocalHarmonicCutoff N : ℝ) *
        reciprocalQuarterScale N ≤ (X : ℝ))
    (hXB : X ≤ B)
    (hh : h ≤ reciprocalHarmonicCutoff N)
    (ht₀ : 0 ≤ t) (ht₁ : t ≤ 1) :
    ‖(((B : ℝ) +
          (reciprocalBlockLength N X : ℝ) * t : ℝ) : ℂ) *
        unitPhase (reciprocalShellResidualModel h N X B t) -
      (reciprocalShellWeightedTaylorPolynomial
        7 (reciprocalShellTaylorOrder N) N X h B).eval (t : ℂ)‖ ≤
      ((B : ℝ) + (reciprocalBlockLength N X : ℝ) * t) *
        ((4 * Real.pi + 2) / (N : ℝ) ^ 2) := by
  have hNpos : 0 < N := by omega
  have hMlarge : 512 ≤ reciprocalShellTaylorOrder N + 1 :=
    reciprocalShellTaylorOrder_large N
  have hNpower := reciprocalShellTaylorOrder_power_bound N
  have hphase := reciprocalBalancedShell_phaseScale_J7 N hN
  have hTaylor :=
    reciprocalShellTaylorRatio_J7 (reciprocalShellTaylorOrder N) hMlarge
  have htail := reciprocalShellFactorialTail_le_inv_sq
    N (reciprocalShellTaylorOrder N) hNpos hMlarge hNpower
  have hRfour :
      reciprocalQuarterScale N ^ 4 = (N : ℝ) := by
    calc
      reciprocalQuarterScale N ^ 4 =
          (reciprocalQuarterScale N ^ 2) ^ 2 := by ring
      _ = Real.sqrt (N : ℝ) ^ 2 := by
        rw [reciprocalQuarterScale_sq]
      _ = (N : ℝ) := Real.sq_sqrt (Nat.cast_nonneg N)
  have hRpow :
      reciprocalQuarterScale N ^ 8 = (N : ℝ) ^ 2 := by
    calc
      reciprocalQuarterScale N ^ 8 =
          (reciprocalQuarterScale N ^ 4) ^ 2 := by ring
      _ = (N : ℝ) ^ 2 := by rw [hRfour]
  have hgeomScale :
      (1 / reciprocalQuarterScale N) ^ 8 = 1 / (N : ℝ) ^ 2 := by
    calc
      (1 / reciprocalQuarterScale N) ^ 8 =
          1 / reciprocalQuarterScale N ^ 8 := by
            rw [div_pow, one_pow]
      _ = 1 / (N : ℝ) ^ 2 := by rw [hRpow]
  have hinside :
      4 * Real.pi * (1 / reciprocalQuarterScale N) ^ 8 +
          2 * (18 * Real.pi) ^ (reciprocalShellTaylorOrder N + 1) /
            (Nat.factorial (reciprocalShellTaylorOrder N + 1) : ℝ) ≤
        (4 * Real.pi + 2) / (N : ℝ) ^ 2 := by
    rw [hgeomScale]
    calc
      4 * Real.pi * (1 / (N : ℝ) ^ 2) +
          2 * (18 * Real.pi) ^ (reciprocalShellTaylorOrder N + 1) /
            (Nat.factorial (reciprocalShellTaylorOrder N + 1) : ℝ)
        ≤ 4 * Real.pi * (1 / (N : ℝ) ^ 2) + 2 / (N : ℝ) ^ 2 :=
          add_le_add le_rfl htail
      _ = (4 * Real.pi + 2) / (N : ℝ) ^ 2 := by ring
  have hbase :=
    reciprocalBalancedShell_weightedTaylor_error
      7 (reciprocalShellTaylorOrder N) N X h B t
      hN hXlower hXB hh ht₀ ht₁ hphase hTaylor
  have hweight :
      0 ≤ (B : ℝ) + (reciprocalBlockLength N X : ℝ) * t :=
    add_nonneg (by positivity) (mul_nonneg (by positivity) ht₀)
  calc
    ‖(((B : ℝ) +
          (reciprocalBlockLength N X : ℝ) * t : ℝ) : ℂ) *
        unitPhase (reciprocalShellResidualModel h N X B t) -
      (reciprocalShellWeightedTaylorPolynomial
        7 (reciprocalShellTaylorOrder N) N X h B).eval (t : ℂ)‖
      ≤ ((B : ℝ) + (reciprocalBlockLength N X : ℝ) * t) *
          (4 * Real.pi * (1 / reciprocalQuarterScale N) ^ 8 +
            2 * (18 * Real.pi) ^ (reciprocalShellTaylorOrder N + 1) /
              (Nat.factorial (reciprocalShellTaylorOrder N + 1) : ℝ)) := by
        have hconst :
            2 * Real.pi * (((7 : ℕ) : ℝ) + 2) = 18 * Real.pi := by
          push_cast
          ring
        have hbase' := hbase
        rw [hconst] at hbase'
        first
          | exact hbase'
          | simpa using hbase'
    _ ≤ ((B : ℝ) + (reciprocalBlockLength N X : ℝ) * t) *
        ((4 * Real.pi + 2) / (N : ℝ) ^ 2) :=
      mul_le_mul_of_nonneg_left hinside hweight

/-- The degree of the weighted moment polynomial at the selected order
is exactly affine in log₂ N. -/
theorem reciprocalShellTaylorDegree_eq_log (N : ℕ) :
    1 + reciprocalShellTaylorOrder N * (7 + 3) =
      5131 + 20 * Nat.log 2 N := by
  simp [reciprocalShellTaylorOrder]
  omega

end ThreeTen
end DirichletDivisor
