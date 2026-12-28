module

public import DirichletDivisor.FrequencyLocalized.MordellCoefFixedPointTable

@[expose] public section

set_option linter.style.whitespace false

/-!
# Closed form for the persistent-table error budget

For `n ≤ J` the recurrence `E_{n+1} = E_n + δg + (n+1)(2^{-p} + δh Bc + (Bh+δh) E_n)` satisfies
`E_n ≤ (δ₀ + n D) (1 + J (Bh+δh))^n` with `D = δg + J (2^{-p} + δh Bc)`.  The factorial-looking
compounding is thus only `(1+J a)^J`, i.e. `O(J log J)` extra bits for `a = O(1)`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem mordellCoefFxErrorBudget_le_closed
    (p : ℕ) (δ₀ δg δh Bh Bc : ℝ)
    (hδ₀ : 0 ≤ δ₀) (hδg : 0 ≤ δg) (hδh : 0 ≤ δh)
    (hBh : 0 ≤ Bh) (hBc : 0 ≤ Bc) (J : ℕ) :
    ∀ n ≤ J, mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n ≤
      (δ₀ + n * (δg + J * (1 / 2 ^ p + δh * Bc))) *
        (1 + J * (Bh + δh)) ^ n := by
  intro n
  induction n with
  | zero => intro _; simp [mordellCoefFxErrorBudget]
  | succ n ih =>
    intro hn
    have ih := ih (by omega)
    have hJ : ((n : ℝ) + 1) ≤ J := by exact_mod_cast hn
    have hE := mordellCoefFxErrorBudget_nonneg p δ₀ δg δh Bh Bc hδ₀ hδg hδh hBh hBc n
    set E := mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n
    set ε : ℝ := 1 / 2 ^ p + δh * Bc with hε
    have hε0 : 0 ≤ ε := by positivity
    set a := Bh + δh with ha
    have ha0 : 0 ≤ a := by positivity
    set D := δg + J * ε with hD
    have hD0 : 0 ≤ D := by positivity
    set q := 1 + (J : ℝ) * a with hq
    have hq1 : 1 ≤ q := by have : 0 ≤ (J:ℝ) * a := by positivity
                           linarith
    have hqn : 1 ≤ q ^ (n + 1) := one_le_pow₀ hq1
    have hstep : mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc (n + 1) =
        E + δg + (n + 1 : ℝ) * (ε + a * E) := by
      simp only [mordellCoefFxErrorBudget]; rw [hε, ha]
    rw [hstep]
    have h1 : E + δg + (n + 1 : ℝ) * (ε + a * E) ≤ E * q + D := by
      have : (n + 1 : ℝ) * a ≤ J * a := mul_le_mul_of_nonneg_right hJ ha0
      have : (n + 1 : ℝ) * ε ≤ J * ε := mul_le_mul_of_nonneg_right hJ hε0
      nlinarith [mul_nonneg hE ha0, mul_le_mul_of_nonneg_right ‹(n + 1 : ℝ) * a ≤ J * a› hE]
    have hδ : 0 ≤ δ₀ + n * D := by positivity
    calc _ ≤ E * q + D := h1
      _ ≤ (δ₀ + n * D) * q ^ n * q + D := by
          have := mul_le_mul_of_nonneg_right ih (by linarith : 0 ≤ q)
          linarith
      _ ≤ (δ₀ + ((n + 1 : ℕ) : ℝ) * D) * q ^ (n + 1) := by
          push_cast
          have h : D ≤ D * q ^ (n + 1) := by nlinarith
          rw [pow_succ] at h ⊢
          nlinarith [h]

/-- Schedule form: with all input errors `2^{-p}` and coefficient bounds `≤ B`, the table at row `J`
has error `≤ 2^{-p} · 3 (J+1)^2 (B+1) · (1 + J (B+1))^J`.  Choosing `p` that much larger than
`log₂` of the target accuracy reduces the table error to the target. -/
theorem mordellCoefFxErrorBudget_schedule
    (p : ℕ) (B : ℝ) (hB : 0 ≤ B) (J : ℕ) :
    mordellCoefFxErrorBudget p (1 / 2 ^ p) (1 / 2 ^ p) (1 / 2 ^ p) B B J ≤
      (1 / 2 ^ p) * (3 * ((J : ℝ) + 1) ^ 2 * (B + 1)) * (1 + J * (B + 1)) ^ J := by
  have hd : (0 : ℝ) ≤ 1 / 2 ^ p := by positivity
  have hd1 : 1 / (2 : ℝ) ^ p ≤ 1 := by
    rw [div_le_one (by positivity)]; exact one_le_pow₀ (by norm_num)
  have h := mordellCoefFxErrorBudget_le_closed p (1 / 2 ^ p) (1 / 2 ^ p) (1 / 2 ^ p) B B
    hd hd hd hB hB J J le_rfl
  refine h.trans ?_
  set δ : ℝ := 1 / 2 ^ p
  have hJ0 : (0 : ℝ) ≤ J := Nat.cast_nonneg J
  have hq : (1 + J * (B + δ)) ^ J ≤ (1 + J * (B + 1)) ^ J :=
    pow_le_pow_left₀ (by positivity) (by nlinarith) J
  have hfac : δ + J * (δ + J * (δ + δ * B)) ≤ δ * (3 * ((J : ℝ) + 1) ^ 2 * (B + 1)) := by
    nlinarith [mul_nonneg hd hJ0, mul_nonneg hd hB, mul_nonneg (mul_nonneg hd hJ0) hB,
      mul_nonneg (mul_nonneg hd hJ0) hJ0, mul_nonneg (mul_nonneg (mul_nonneg hd hJ0) hJ0) hB]
  calc _ ≤ (δ + J * (δ + J * (δ + δ * B))) * (1 + J * (B + 1)) ^ J :=
        mul_le_mul (by nlinarith) hq (by positivity) (by positivity)
    _ ≤ _ := mul_le_mul_of_nonneg_right hfac (by positivity)

/-- General schedule form: if the three input errors and `2^{-p}` are all `≤ ε ≤ 1` and both coefficient
bounds are `≤ B`, the row-`J` error is `≤ ε · 3 (J+1)² (B+1) · (1 + J (B+1))^J`. -/
theorem mordellCoefFxErrorBudget_schedule_general
    (p : ℕ) (δ₀ δg δh Bh Bc B ε : ℝ)
    (hδ₀ : 0 ≤ δ₀) (hδg : 0 ≤ δg) (hδh : 0 ≤ δh) (hBh : 0 ≤ Bh) (hBc : 0 ≤ Bc)
    (h₀ : δ₀ ≤ ε) (hg : δg ≤ ε) (hh : δh ≤ ε) (hp : 1 / (2 : ℝ) ^ p ≤ ε) (hε : ε ≤ 1)
    (hBh' : Bh ≤ B) (hBc' : Bc ≤ B) (J : ℕ) :
    mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc J ≤
      ε * (3 * ((J : ℝ) + 1) ^ 2 * (B + 1)) * (1 + J * (B + 1)) ^ J := by
  have h := mordellCoefFxErrorBudget_le_closed p δ₀ δg δh Bh Bc hδ₀ hδg hδh hBh hBc J J le_rfl
  refine h.trans ?_
  have hJ0 : (0 : ℝ) ≤ J := Nat.cast_nonneg J
  have hB : 0 ≤ B := le_trans hBh hBh'
  have hε0 : 0 ≤ ε := le_trans hδ₀ h₀
  have hq : (1 + J * (Bh + δh)) ^ J ≤ (1 + J * (B + 1)) ^ J :=
    pow_le_pow_left₀ (by positivity) (by nlinarith) J
  have hD : δg + J * (1 / 2 ^ p + δh * Bc) ≤ ε + J * (ε + ε * B) := by
    have : δh * Bc ≤ ε * B := mul_le_mul hh hBc' hBc hε0
    nlinarith
  have hfac : δ₀ + J * (δg + J * (1 / 2 ^ p + δh * Bc)) ≤
      ε * (3 * ((J : ℝ) + 1) ^ 2 * (B + 1)) := by
    nlinarith [mul_nonneg hε0 hJ0, mul_nonneg hε0 hB, mul_nonneg (mul_nonneg hε0 hJ0) hB,
      mul_nonneg (mul_nonneg hε0 hJ0) hJ0, mul_nonneg (mul_nonneg (mul_nonneg hε0 hJ0) hJ0) hB,
      mul_le_mul_of_nonneg_left hD hJ0]
  exact mul_le_mul hfac hq (by positivity) (by positivity)

end ThreeTen
end DirichletDivisor
