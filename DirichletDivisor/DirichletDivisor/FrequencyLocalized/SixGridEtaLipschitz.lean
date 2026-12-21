module

public import DirichletDivisor.FrequencyLocalized.CubicTableSixGrid

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lipschitz control of the higher phase coefficients `τ·η_s(ρ,γ)` (Hiary §4.4, (4.60)-(4.61))

In Hiary's table the coefficient of `k^{s+3}` in the phase is `β_{s+3} = τ η_s`, where
`η_s = ρ^s Σ_l z_{l,s} γ^l` and `|z_{l,s}| ≤ 1/2` (4.60).  We use the finite truncation
`Σ_{l<L}` (the paper keeps `O(ν)` terms).  To compare a table point `(τ',ρ',γ')` with a query
`(τ,ρ,γ)` we need `|τ η_s(ρ,γ) - τ' η_s(ρ',γ')|` in terms of the offsets; this is the input of
`polyExpSum_grid_interp_error` for the higher-degree part of the phase.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem abs_pow_succ_sub_le (r a b : ℝ) (ha : |a| ≤ r) (hb : |b| ≤ r) (s : ℕ) :
    |a ^ (s + 1) - b ^ (s + 1)| ≤ ((s : ℝ) + 1) * r ^ s * |a - b| := by
  induction s with
  | zero => simp
  | succ n ih =>
    have hr : 0 ≤ r := le_trans (abs_nonneg a) ha
    have e : a ^ (n + 1 + 1) - b ^ (n + 1 + 1) =
        a * (a ^ (n + 1) - b ^ (n + 1)) + b ^ (n + 1) * (a - b) := by ring
    rw [e]
    have h1 : |a * (a ^ (n + 1) - b ^ (n + 1))| ≤ r * (((n : ℝ) + 1) * r ^ n * |a - b|) := by
      rw [abs_mul]
      exact mul_le_mul ha ih (abs_nonneg _) hr
    have hbp : |b ^ (n + 1)| ≤ r ^ (n + 1) := by
      rw [abs_pow]
      exact pow_le_pow_left₀ (abs_nonneg b) hb _
    have h2 : |b ^ (n + 1) * (a - b)| ≤ r ^ (n + 1) * |a - b| := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_right hbp (abs_nonneg _)
    calc |a * (a ^ (n + 1) - b ^ (n + 1)) + b ^ (n + 1) * (a - b)|
        ≤ |a * (a ^ (n + 1) - b ^ (n + 1))| + |b ^ (n + 1) * (a - b)| := abs_add_le _ _
      _ ≤ r * (((n : ℝ) + 1) * r ^ n * |a - b|) + r ^ (n + 1) * |a - b| := add_le_add h1 h2
      _ = (((n + 1 : ℕ) : ℝ) + 1) * r ^ (n + 1) * |a - b| := by push_cast; ring

theorem abs_pow_sub_le_of_le_one (a b : ℝ) (ha : |a| ≤ 1) (hb : |b| ≤ 1) (n : ℕ) :
    |a ^ n - b ^ n| ≤ (n : ℝ) * |a - b| := by
  cases n with
  | zero => simp
  | succ m =>
    have h := abs_pow_succ_sub_le 1 a b ha hb m
    rw [one_pow, mul_one] at h
    push_cast
    exact h

/-- The truncated series `Σ_{l<L} z_l γ^l`. -/
noncomputable def etaPoly (L : ℕ) (z : ℕ → ℝ) (ga : ℝ) : ℝ :=
  ∑ l ∈ Finset.range L, z l * ga ^ l

theorem abs_etaPoly_le (L : ℕ) (z : ℕ → ℝ) (hz : ∀ l, |z l| ≤ 1 / 2) (ga : ℝ)
    (hga : |ga| ≤ 1) : |etaPoly L z ga| ≤ (L : ℝ) / 2 := by
  unfold etaPoly
  calc |∑ l ∈ Finset.range L, z l * ga ^ l|
      ≤ ∑ l ∈ Finset.range L, |z l * ga ^ l| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ l ∈ Finset.range L, (1 / 2 : ℝ) := by
        apply Finset.sum_le_sum
        intro l _
        rw [abs_mul, abs_pow]
        have h1 : |ga| ^ l ≤ 1 := pow_le_one₀ (abs_nonneg _) hga
        have h2 := hz l
        nlinarith [mul_nonneg (abs_nonneg (z l)) (sub_nonneg.2 h1)]
    _ = (L : ℝ) / 2 := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        ring

theorem abs_etaPoly_sub_le (L : ℕ) (z : ℕ → ℝ) (hz : ∀ l, |z l| ≤ 1 / 2) (ga ga' : ℝ)
    (h1 : |ga| ≤ 1) (h2 : |ga'| ≤ 1) :
    |etaPoly L z ga - etaPoly L z ga'| ≤ ((L : ℝ) * L / 2) * |ga - ga'| := by
  unfold etaPoly
  rw [← Finset.sum_sub_distrib]
  calc |∑ l ∈ Finset.range L, (z l * ga ^ l - z l * ga' ^ l)|
      ≤ ∑ l ∈ Finset.range L, |z l * ga ^ l - z l * ga' ^ l| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ l ∈ Finset.range L, ((1 / 2 : ℝ) * ((L : ℝ) * |ga - ga'|)) := by
        apply Finset.sum_le_sum
        intro l hl
        have hlL : (l : ℝ) ≤ L := by exact_mod_cast (Finset.mem_range.1 hl).le
        have hp := abs_pow_sub_le_of_le_one ga ga' h1 h2 l
        have hp2 : |ga ^ l - ga' ^ l| ≤ (L : ℝ) * |ga - ga'| :=
          le_trans hp (mul_le_mul_of_nonneg_right hlL (abs_nonneg _))
        rw [← mul_sub, abs_mul]
        exact mul_le_mul (hz l) hp2 (abs_nonneg _) (by norm_num)
    _ = ((L : ℝ) * L / 2) * |ga - ga'| := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        ring

/-- `η_{s+1}(ρ,γ) = ρ^{s+1} Σ_{l<L} z_l γ^l`. -/
noncomputable def etaS (s L : ℕ) (z : ℕ → ℝ) (rho ga : ℝ) : ℝ :=
  rho ^ (s + 1) * etaPoly L z ga

theorem abs_etaS_le (s L : ℕ) (z : ℕ → ℝ) (hz : ∀ l, |z l| ≤ 1 / 2) (r rho ga : ℝ)
    (hrho : |rho| ≤ r) (hga : |ga| ≤ 1) :
    |etaS s L z rho ga| ≤ r ^ (s + 1) * ((L : ℝ) / 2) := by
  unfold etaS
  rw [abs_mul, abs_pow]
  have hr : 0 ≤ r := le_trans (abs_nonneg _) hrho
  exact mul_le_mul (pow_le_pow_left₀ (abs_nonneg _) hrho _) (abs_etaPoly_le L z hz ga hga)
    (abs_nonneg _) (pow_nonneg hr _)

/-- **Lipschitz bound for `η`.**  For `|ρ|,|ρ'| ≤ r` and `|γ|,|γ'| ≤ 1`. -/
theorem abs_etaS_sub_le (s L : ℕ) (z : ℕ → ℝ) (hz : ∀ l, |z l| ≤ 1 / 2) (r rho rho' ga ga' : ℝ)
    (hrho : |rho| ≤ r) (hrho' : |rho'| ≤ r) (hga : |ga| ≤ 1) (hga' : |ga'| ≤ 1) :
    |etaS s L z rho ga - etaS s L z rho' ga'| ≤
      ((s : ℝ) + 1) * r ^ s * ((L : ℝ) / 2) * |rho - rho'| +
        r ^ (s + 1) * (((L : ℝ) * L / 2) * |ga - ga'|) := by
  unfold etaS
  have e : ∀ x y p q : ℝ, x * p - y * q = (x - y) * p + y * (p - q) := by
    intro x y p q
    ring
  rw [e]
  have hr : 0 ≤ r := le_trans (abs_nonneg _) hrho
  have hA := abs_etaPoly_le L z hz ga hga
  have hP := abs_pow_succ_sub_le r rho rho' hrho hrho' s
  have hD := abs_etaPoly_sub_le L z hz ga ga' hga hga'
  have hb : |rho' ^ (s + 1)| ≤ r ^ (s + 1) := by
    rw [abs_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) hrho' _
  have t1 : |(rho ^ (s + 1) - rho' ^ (s + 1)) * etaPoly L z ga| ≤
      ((s : ℝ) + 1) * r ^ s * |rho - rho'| * ((L : ℝ) / 2) := by
    rw [abs_mul]
    exact mul_le_mul hP hA (abs_nonneg _) (by positivity)
  have t2 : |rho' ^ (s + 1) * (etaPoly L z ga - etaPoly L z ga')| ≤
      r ^ (s + 1) * (((L : ℝ) * L / 2) * |ga - ga'|) := by
    rw [abs_mul]
    exact mul_le_mul hb hD (abs_nonneg _) (pow_nonneg hr _)
  calc |(rho ^ (s + 1) - rho' ^ (s + 1)) * etaPoly L z ga +
        rho' ^ (s + 1) * (etaPoly L z ga - etaPoly L z ga')|
      ≤ |(rho ^ (s + 1) - rho' ^ (s + 1)) * etaPoly L z ga| +
        |rho' ^ (s + 1) * (etaPoly L z ga - etaPoly L z ga')| := abs_add_le _ _
    _ ≤ ((s : ℝ) + 1) * r ^ s * |rho - rho'| * ((L : ℝ) / 2) +
        r ^ (s + 1) * (((L : ℝ) * L / 2) * |ga - ga'|) := add_le_add t1 t2
    _ = ((s : ℝ) + 1) * r ^ s * ((L : ℝ) / 2) * |rho - rho'| +
        r ^ (s + 1) * (((L : ℝ) * L / 2) * |ga - ga'|) := by ring

/-- **Lipschitz bound for the phase coefficient `β = τ η_s(ρ,γ)`.**  A query `(τ,ρ,γ)` and a
table point `(τ',ρ',γ')` with `|τ'| ≤ T`, `|ρ|,|ρ'| ≤ r`, `|γ|,|γ'| ≤ 1` satisfy
`|τ η - τ' η'| ≤ |τ-τ'| r^{s+1} L/2 + T ((s+1) r^s (L/2) |ρ-ρ'| + r^{s+1} (L²/2) |γ-γ'|)`. -/
theorem abs_tau_etaS_sub_le (s L : ℕ) (z : ℕ → ℝ) (hz : ∀ l, |z l| ≤ 1 / 2)
    (r T tau tau' rho rho' ga ga' : ℝ)
    (hrho : |rho| ≤ r) (hrho' : |rho'| ≤ r) (hga : |ga| ≤ 1) (hga' : |ga'| ≤ 1)
    (htau' : |tau'| ≤ T) :
    |tau * etaS s L z rho ga - tau' * etaS s L z rho' ga'| ≤
      |tau - tau'| * (r ^ (s + 1) * ((L : ℝ) / 2)) +
        T * (((s : ℝ) + 1) * r ^ s * ((L : ℝ) / 2) * |rho - rho'| +
          r ^ (s + 1) * (((L : ℝ) * L / 2) * |ga - ga'|)) := by
  have e : ∀ x y p q : ℝ, x * p - y * q = (x - y) * p + y * (p - q) := by
    intro x y p q
    ring
  rw [e]
  have h1 := abs_etaS_le s L z hz r rho ga hrho hga
  have h2 := abs_etaS_sub_le s L z hz r rho rho' ga ga' hrho hrho' hga hga'
  have hT : 0 ≤ T := le_trans (abs_nonneg _) htau'
  have t1 : |(tau - tau') * etaS s L z rho ga| ≤
      |tau - tau'| * (r ^ (s + 1) * ((L : ℝ) / 2)) := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left h1 (abs_nonneg _)
  have t2 : |tau' * (etaS s L z rho ga - etaS s L z rho' ga')| ≤
      T * (((s : ℝ) + 1) * r ^ s * ((L : ℝ) / 2) * |rho - rho'| +
        r ^ (s + 1) * (((L : ℝ) * L / 2) * |ga - ga'|)) := by
    rw [abs_mul]
    exact mul_le_mul htau' h2 (abs_nonneg _) hT
  exact le_trans (abs_add_le _ _) (add_le_add t1 t2)

end ThreeTen
end DirichletDivisor
