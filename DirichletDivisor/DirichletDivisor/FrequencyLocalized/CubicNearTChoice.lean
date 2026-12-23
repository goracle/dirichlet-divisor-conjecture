module

public import DirichletDivisor.FrequencyLocalized.CubicNearRange
public import DirichletDivisor.FrequencyLocalized.CubicNearExplicitT

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit Taylor degree for the near partition (Lemma 5.3, near part)

In the near range of `CubicNearRange` (`N = 4l+4`, `|t| ≤ 2l+2`, `z - w ≤ 2`) the per-piece Taylor
argument `c = 2π|t|·((z-w)/N)/2` is at most `π`.  Hence `c^T/T! ≤ 2^{-T}` once `T ≥ 18`, and the
Taylor-tail hypothesis `hTay` of `near_partition_explicit_T` holds as soon as
`8(s+1) ≤ η 2^T`, i.e. for `T = max 18 (⌈log₂(8(s+1)/η)⌉)`: **degree `O(log(s/η))`**.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `c^T/T! ≤ 2^{-T}` once `T ≥ 2 e c`. -/
theorem pow_div_factorial_le_half_pow (c : ℝ) (hc : 0 ≤ c) (T : ℕ)
    (h : 2 * Real.exp 1 * c ≤ (T : ℝ)) : c ^ T / (T.factorial : ℝ) ≤ (1 / 2 : ℝ) ^ T := by
  have hfac : (0 : ℝ) < (T.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos T
  have hE : (0 : ℝ) < Real.exp 1 ^ T := by positivity
  have h1 := Real.pow_div_factorial_le_exp (T : ℝ) (Nat.cast_nonneg T) T
  rw [div_le_iff₀ hfac] at h1
  have hexp : Real.exp (T : ℝ) = Real.exp 1 ^ T := by
    rw [← Real.exp_nat_mul, mul_one]
  rw [hexp] at h1
  have hce : c * Real.exp 1 ≤ (T : ℝ) / 2 := by linarith
  have h2 : (c * Real.exp 1) ^ T ≤ ((T : ℝ) / 2) ^ T :=
    pow_le_pow_left₀ (by positivity) hce T
  rw [mul_pow, div_pow] at h2
  have h3 : c ^ T * Real.exp 1 ^ T ≤ (T.factorial : ℝ) / 2 ^ T * Real.exp 1 ^ T := by
    calc c ^ T * Real.exp 1 ^ T ≤ (T : ℝ) ^ T / 2 ^ T := h2
      _ ≤ Real.exp 1 ^ T * (T.factorial : ℝ) / 2 ^ T := by
        gcongr
      _ = (T.factorial : ℝ) / 2 ^ T * Real.exp 1 ^ T := by ring
  have h4 : c ^ T ≤ (T.factorial : ℝ) / 2 ^ T := le_of_mul_le_mul_right h3 hE
  rw [div_le_iff₀ hfac]
  have h5 : (1 / 2 : ℝ) ^ T * (T.factorial : ℝ) = (T.factorial : ℝ) / 2 ^ T := by
    rw [one_div, inv_pow]; ring
  rw [h5]
  exact h4

/-- The Taylor-tail hypothesis `hTay` of `near_partition_explicit_T` in the near range. -/
theorem near_hTay_of_range (s l T : ℕ) (hT : 18 ≤ T) (t w z R η : ℝ) (hwz : w ≤ z)
    (hz : z - w ≤ 2) (ht : |t| ≤ 2 * l + 2) (hR0 : 0 ≤ R) (hR : R ≤ 1) (hη : 0 < η)
    (hTη : 8 * ((s : ℝ) + 1) ≤ η * 2 ^ T) :
    ((s + 1 : ℕ) : ℝ) * R ^ l *
        (2 * (2 * Real.pi * |t| * (((z - w) / ((4 * l + 4 : ℕ) : ℝ)) / 2)) ^ T /
          (T.factorial : ℝ)) * ((z - w) / ((4 * l + 4 : ℕ) : ℝ)) ≤
      η / (2 * ((4 * l + 4 : ℕ) : ℝ)) := by
  have hl : (0 : ℝ) ≤ l := Nat.cast_nonneg l
  have hNval : ((4 * l + 4 : ℕ) : ℝ) = 4 * l + 4 := by push_cast; ring
  have hNpos : (0 : ℝ) < ((4 * l + 4 : ℕ) : ℝ) := by rw [hNval]; positivity
  set N : ℝ := ((4 * l + 4 : ℕ) : ℝ) with hN
  have hh0 : 0 ≤ (z - w) / N := div_nonneg (sub_nonneg.2 hwz) hNpos.le
  have hh2 : (z - w) / N ≤ 2 / N := by gcongr
  have hth : |t| * ((z - w) / N) ≤ 1 := by
    have h1 : |t| * ((z - w) / N) ≤ (2 * l + 2) * (2 / N) :=
      mul_le_mul ht hh2 hh0 (by positivity)
    have h2 : (2 * (l : ℝ) + 2) * (2 / N) = 1 := by
      rw [hNval]; field_simp; ring
    linarith
  have hcdef : 2 * Real.pi * |t| * (((z - w) / N) / 2) = Real.pi * (|t| * ((z - w) / N)) := by
    ring
  rw [hcdef]
  have hc0 : 0 ≤ Real.pi * (|t| * ((z - w) / N)) := by positivity
  have hcle : Real.pi * (|t| * ((z - w) / N)) ≤ 3.15 := by
    have := mul_le_mul_of_nonneg_left hth Real.pi_pos.le
    linarith [Real.pi_lt_d2]
  have hec : Real.exp 1 * (Real.pi * (|t| * ((z - w) / N))) ≤ 2.72 * 3.15 :=
    mul_le_mul (by linarith [Real.exp_one_lt_d9]) hcle hc0 (by norm_num)
  have hT' : (18 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
  have h2ec : 2 * Real.exp 1 * (Real.pi * (|t| * ((z - w) / N))) ≤ (T : ℝ) := by
    nlinarith
  have hpow := pow_div_factorial_le_half_pow _ hc0 T h2ec
  set A : ℝ := (Real.pi * (|t| * ((z - w) / N))) ^ T / (T.factorial : ℝ) with hA
  have hA0 : 0 ≤ A := by positivity
  set P : ℝ := (1 / 2 : ℝ) ^ T with hP
  have h2T : (0 : ℝ) < 2 ^ T := by positivity
  have hPe : P = 1 / 2 ^ T := by rw [hP, one_div_pow]
  have key : 8 * ((s : ℝ) + 1) * P ≤ η := by
    rw [hPe, mul_one_div, div_le_iff₀ h2T]
    linarith
  have hRl : R ^ l ≤ 1 := pow_le_one₀ hR0 hR
  have hRl0 : 0 ≤ R ^ l := by positivity
  have hs : ((s + 1 : ℕ) : ℝ) = (s : ℝ) + 1 := by push_cast; ring
  have hrw : 2 * (Real.pi * (|t| * ((z - w) / N))) ^ T / (T.factorial : ℝ) = 2 * A := by
    rw [hA, mul_div_assoc]
  rw [hrw, hs]
  calc ((s : ℝ) + 1) * R ^ l * (2 * A) * ((z - w) / N)
      ≤ ((s : ℝ) + 1) * 1 * (2 * P) * (2 / N) := by gcongr
    _ = (8 * ((s : ℝ) + 1) * P) / (2 * N) := by field_simp; ring
    _ ≤ η / (2 * N) := by gcongr

end ThreeTen
end DirichletDivisor
